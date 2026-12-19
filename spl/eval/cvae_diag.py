"""
CVAE conditioning diagnostic (R1.1: "implementation-specific failure or inherent limitation?").

For a CVAE checkpoint and a fixed set of real Validation chunks (20 per tier, 10 chunks each):
  real        judge identity of the real chunks themselves
  recon       identity of reconstructions decode(mu(x, y), y)  → is identity in the latent?
  prior       identity of samples decode(z ~ N(0, I), y)        → what augmentation would use
  swap_recon  reconstructions decoded with a WRONG label        → identity follows latent or label?
  label_effect  mean |decode(z, y) − decode(z, y')| / mean |decode(z, y)|  (same z, other label)
A decoder that ignores its label shows label_effect ≈ 0, recon ≫ prior and swap_recon ≈ recon.

  python -m spl.eval.cvae_diag --ckpt checkpoints/v2/gen/D2__cvae__s0/last.pt --name cvae_s0
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from spl.common import DATA, RESULTS
from spl.data.dataset import Normaliser, Split, species
from spl.gen.sample import load_generator


def judge_acc(judges, x, y, norm_mode):
    out = {}
    for name, m in judges.items():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            p = torch.cat([m(x[i:i + 256]).argmax(1) for i in range(0, len(x), 256)])
        out[name] = float((p == y).float().mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--judges", nargs="+", default=["effv2s_s0", "convnext_t_s0"])
    args = ap.parse_args()
    dev = "cuda"
    fam, ck = load_generator(args.ckpt, dev)
    from spl.models.classifier import load_classifier             # judges as trained in stage B
    judges = {}
    for j in args.judges:
        m, jm = load_classifier(f"checkpoints/v2/judges/{j}.pt", dev)
        assert jm["norm_mode"] == "global", "diagnostic assumes global-normalised judges (decision b1)"
        judges[j] = m.eval()
    sp = species()
    rng = np.random.default_rng(0)
    cls = np.concatenate([rng.choice(sp.index[sp.tier_v1 == t], 20, replace=False) for t in ("T1", "T2", "T3", "T4")])
    vi = pd.read_csv(f"{DATA}/validation_index.csv")
    rows = vi[vi.class_id.isin(cls)].groupby("class_id").head(10).row.to_numpy()
    s = Split("validation", rows)
    norm = Normaliser(ck["args"].get("norm", "global"))
    x = norm(torch.as_tensor(np.stack([s.x[i] for i in range(len(rows))])).float()).to(dev)
    y = torch.as_tensor(vi.set_index("row").loc[rows, "class_id"].to_numpy()).to(dev)
    tier = sp.tier_v1.reindex(y.cpu().numpy()).to_numpy()
    g = torch.Generator(device=dev).manual_seed(0)
    B = 100
    bat = lambda f, *t: torch.cat([f(*(u[i:i + B] for u in t)) for i in range(0, len(t[0]), B)])
    with torch.no_grad():
        mu = bat(lambda a, b: fam.E(a, b)[0].float(), x, y)
        wrong = (y + 1 + torch.randint(0, len(sp) - 1, y.shape, device=dev, generator=g)) % len(sp)
        z = torch.randn(mu.shape, device=dev, generator=g)
        dec = lambda a, b: fam._decode(fam.ema.model, a, b)
        sets = {"real": x, "recon": bat(dec, mu, y), "prior": bat(dec, z, y), "swap_recon": bat(dec, mu, wrong)}
        a, b = sets["prior"], bat(dec, z, wrong)
    res = {"ckpt": args.ckpt, "step": ck.get("step"), "label_effect": float((a - b).abs().mean() / a.abs().mean()),
           "identity": {}}
    for k, v in sets.items():
        res["identity"][k] = {"all": judge_acc(judges, v, y, norm.mode)}
        for t in ("T1", "T4"):
            m = torch.as_tensor(tier == t, device=dev)
            res["identity"][k][t] = judge_acc(judges, v[m], y[m], norm.mode)
    print(json.dumps(res, indent=1))
    os.makedirs(f"{RESULTS}/analysis", exist_ok=True)
    json.dump(res, open(f"{RESULTS}/analysis/cvaediag_{args.name}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
