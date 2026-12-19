"""
Generate synthetic caches from a trained generator, with full provenance.

Generation:
  python -m spl.gen.sample --ckpt checkpoints/v2/gen/<run>/last.pt --n-per-class 50 --seed 0 \
      --out data/v2/syn/<name>.npz [--classes-json tail.json] [--cfg-w 2.0] [--steps 50]

Partial-noise round trip (WS2c), CFM/diffusion only:
  python -m spl.gen.sample --ckpt ... --roundtrip --t0 0.1 0.3 0.5 0.7 0.9 --rt-chunks 3000 \
      --rt-label true|shuffled --seed 0 --out data/v2/syn/<name>_rt.npz
  CFM: t0 is the path time kept from the real sample (t0=1: real, t0=0: pure generation).
  Diffusion: we use the same meaning by mapping t0 → diffusion noise level 1−t0.

Output: <out>.npz {x: float16 (N,1,128,235) model space, y: int64} + <out>.meta.csv
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from spl.common import device, git_sha, set_seed
from spl.data.dataset import Normaliser, Split, select_rows, species
from spl.gen.families import CFM, Diffusion, build


def load_generator(path: str, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    kw = {"amp": True}
    if ck["family"] == "cvae":
        kw["beta"] = a.get("beta", 1.0)
    fam = build(ck["family"], ck["width"], a["lr"], dev, num_genera=196 if ck["genus"] else 0, **kw)
    for k, m in fam.modules().items():
        m.load_state_dict(ck["modules"][k])
    fam.ema.model.eval()
    return fam, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n-per-class", type=int, default=50)
    ap.add_argument("--classes-json", default=None)
    ap.add_argument("--cfg-w", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--roundtrip", action="store_true")
    ap.add_argument("--t0", type=float, nargs="+", default=[0.1, 0.3, 0.5, 0.7, 0.9])
    ap.add_argument("--rt-chunks", type=int, default=3000)
    ap.add_argument("--rt-label", choices=["true", "shuffled"], default="true")
    args = ap.parse_args()

    set_seed(args.seed)
    dev = device()
    fam, ck = load_generator(args.ckpt, dev)
    g = torch.Generator(device=dev).manual_seed(args.seed)
    kw = {"steps": args.steps} if isinstance(fam, (CFM, Diffusion)) else {}
    w = args.cfg_w if fam.uses_cfg else 1.0
    xs, rows = [], []

    if not args.roundtrip:
        classes = json.load(open(args.classes_json)) if args.classes_json else species().index.tolist()
        ys = np.repeat(np.asarray(classes, dtype=np.int64), args.n_per_class)
        for s in range(0, len(ys), args.batch):
            yb = torch.as_tensor(ys[s:s + args.batch], device=dev)
            xs.append(fam.sample(yb, cfg_w=w, gen=g, **kw).half().cpu())
        y_out = ys
        meta = pd.DataFrame({"class_id": ys, "k": np.tile(np.arange(args.n_per_class), len(classes))})
    else:
        assert isinstance(fam, (CFM, Diffusion)), "round trip needs an ODE-based family"
        norm = Normaliser(ck["norm_mode"])
        rng = np.random.default_rng(args.seed)
        vrows = np.sort(rng.choice(select_rows("validation"), args.rt_chunks, replace=False))   # Split sorts its rows
        vb = Split("validation", vrows).bank()
        true_y = vb.y.numpy()
        y_used = true_y if args.rt_label == "true" else rng.permutation(true_y)
        y_out, metas = [], []
        for t0 in args.t0:
            for s in range(0, len(vrows), args.batch):
                idx = np.arange(s, min(s + args.batch, len(vrows)))
                x1 = norm(vb.x[torch.as_tensor(idx)].to(dev))
                yb = torch.as_tensor(y_used[idx], device=dev)
                if isinstance(fam, CFM):
                    xt = CFM.noise_to(x1, t0, g)
                    out = fam.sample(yb, cfg_w=w, gen=g, x0=xt, t0=t0, **kw)
                else:
                    lvl = 1.0 - t0
                    out = fam.sample(yb, cfg_w=w, gen=g, x0=Diffusion.noise_to(x1, lvl, g), t0=lvl, **kw)
                xs.append(out.half().cpu())
                y_out.append(y_used[idx])
                metas.append(pd.DataFrame({"t0": t0, "val_row": vrows[idx], "true_class": true_y[idx],
                                           "class_id": y_used[idx]}))
        y_out = np.concatenate(y_out)
        meta = pd.concat(metas, ignore_index=True)

    x = torch.cat(xs).numpy()
    meta["norm_mode"] = ck["norm_mode"]
    meta["generator_run"] = ck["run_id"]
    meta["generator_step"] = ck["step"]
    meta["family"] = ck["family"]
    meta["sample_seed"] = args.seed
    meta["cfg_w"] = w
    meta["steps"] = kw.get("steps", 1)
    meta["git_sha"] = git_sha()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, x=x, y=np.asarray(y_out, np.int64))
    meta.to_csv(args.out.replace(".npz", ".meta.csv"), index=False)
    print(f"[sample] {len(x)} samples → {args.out}  ({ck['family']}, run {ck['run_id']}, step {ck['step']})")


if __name__ == "__main__":
    main()
