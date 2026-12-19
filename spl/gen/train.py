"""
Train one generator (any family) on the shared backbone.

  python -m spl.gen.train --family otcfm --width 64 --lr 2e-4 --steps 150000 --seed 0 \
      --norm global --probe-judge checkpoints/v2/judges/effv2s_s2.pt

Restricted training sets (controlled scarcity, WS3):
  --classes-json f.json         list of class ids to train on (others excluded)
  --max-rec-json f.json         {class_id: n_recordings}: nested subsets, see select_rows()

Every --eval-every steps the probe records (EMA model):
  val_loss      fixed-noise loss on a fixed validation subset (CFM/diffusion only)
  probe_sipr    top-1 agreement of a held-out judge on generated samples, per v1 tier
  artifacts     share of near-zero mel rows, per-sample std, |x| max — vs. the same on real data
Checkpoints: checkpoints/v2/gen/<run_id>/{last.pt, step_XXXXXX.pt}

Resume (after a crash or reboot): last.pt also carries optimiser states, the step, the data-order
RNG state at the start of the current epoch plus the batch index within it, and the torch/CUDA
RNG states. If last.pt exists with that state and the same training arguments, the run resumes
from it (the batch stream continues exactly; GPU kernels are not bit-deterministic, so a resumed
run is statistically, not bitwise, identical). The run record lists every resume under "resumed".
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from spl.cls.train import specaugment
from spl.common import CKPT, RESULTS, Run, device, git_sha, set_seed
from spl.data.dataset import Normaliser, Split, match_exposure, select_rows, species, train_classes
from spl.gen.families import CFM, CVAE, GAN, Diffusion, build
from spl.models.classifier import load_classifier
from spl.models.unet import n_params

PROBE_PER_TIER, PROBE_N = 15, 10


def artifact_stats(x: torch.Tensor) -> dict:
    rows = x.abs().mean(-1)[:, 0]                              # (B, 128)
    return {"zero_row_frac": float((rows < 0.05).float().mean()),
            "std_mean": float(x.flatten(1).std(1).mean()), "absmax": float(x.abs().max())}


def probe_species(seed: int = 0) -> np.ndarray:
    sp = species()
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.choice(sp.index[sp.tier_v1 == t], PROBE_PER_TIER, replace=False)
                           for t in ("T1", "T2", "T3", "T4")])


@torch.no_grad()
def probe(fam, judge, judge_norm, real_val, norm, dev, classes, seed=1234) -> dict:
    """real_val: list of (x normalised, y, w) batches on device."""
    out = {}
    g = torch.Generator(device=dev).manual_seed(seed)
    if isinstance(fam, (CFM, Diffusion)):
        losses = []
        with torch.random.fork_rng(devices=[dev]):
            torch.manual_seed(seed)
            for x, y, _ in real_val:                   # already normalised by the bank
                losses.append(fam.loss(fam.ema.model, x, y).item())
        out["val_loss"] = float(np.mean(losses))
    ys = torch.as_tensor(np.repeat(classes, PROBE_N), device=dev)
    xs = []
    for s in range(0, len(ys), 128):
        yb = ys[s:s + 128]
        kw = {"steps": 25} if isinstance(fam, (CFM, Diffusion)) else {}
        if isinstance(fam, CFM):
            kw["method"] = "euler"
        xs.append(fam.sample(yb, cfg_w=2.0 if fam.uses_cfg else 1.0, gen=g, **kw))
    x = torch.cat(xs)
    out.update({f"syn_{k}": v for k, v in artifact_stats(x).items()})
    if judge is not None:
        if judge_norm != norm.mode:
            raise ValueError("probe judge was trained with a different normalisation")
        xj = norm(x) if norm.mode == "chunk" else x      # same idempotent re-z-score as MixedBank.gather
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = torch.cat([judge(xj[s:s + 256]).argmax(1) for s in range(0, len(xj), 256)])
        ok = (pred == ys).float().view(-1, PROBE_N).mean(1).cpu().numpy()
        tiers = species().tier_v1.reindex(np.asarray(classes)).to_numpy()     # true tier of each probed class
        for t in ("T1", "T2", "T3", "T4"):
            out[f"probe_sipr_{t}"] = float(ok[tiers == t].mean()) if (tiers == t).any() else float("nan")
        out["probe_sipr_all"] = float(ok.mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=["otcfm", "icfm", "diffusion", "gan", "cvae"])
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--max-hours", type=float, default=None, help="matched-compute cap")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--norm", choices=["chunk", "global"], required=True)
    ap.add_argument("--genus", action="store_true", help="add genus conditioning (ablation)")
    ap.add_argument("--mask-inputs", action="store_true", help="v1 setting: SpecAugment-masked training inputs (ablation)")
    ap.add_argument("--cfg-p", type=float, default=0.1)
    ap.add_argument("--ema", type=float, default=None)
    ap.add_argument("--beta", type=float, default=1.0, help="CVAE KL weight")
    ap.add_argument("--classes-json", default=None)
    ap.add_argument("--max-rec-json", default=None)
    ap.add_argument("--subset-seed", type=int, default=0)
    ap.add_argument("--match-exposure", action="store_true",
                    help="repeat the chunks of classes reduced by --max-rec-json up to their full count")
    ap.add_argument("--balance-alpha", type=float, default=None,
                    help="draw species with probability ∝ n_chunks^alpha (0 = uniform over species); default: natural")
    ap.add_argument("--eval-every", type=int, default=10_000)
    ap.add_argument("--probe-judge", default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--debug-rows", type=int, default=0, help="smoke test: random N train rows")
    args = ap.parse_args()

    set_seed(args.seed)
    dev = device()
    norm = Normaliser(args.norm)
    classes = json.load(open(args.classes_json)) if args.classes_json else None
    max_rec = {int(k): v for k, v in json.load(open(args.max_rec_json)).items()} if args.max_rec_json else None
    rows = select_rows("train", classes, max_rec, args.subset_seed) if (classes or max_rec) else None
    if args.match_exposure:
        if not max_rec:
            raise SystemExit("--match-exposure needs --max-rec-json")
        full = select_rows("train", classes, None, args.subset_seed) if classes else np.arange(len(train_classes()))
        rows = match_exposure(rows, full, train_classes(), seed=0)
    if args.debug_rows:
        base = rows if rows is not None else np.arange(174_000)
        rows = np.sort(np.random.default_rng(0).choice(base, min(args.debug_rows, len(base)), replace=False))
    train = Split("train", rows).bank()
    sample_p = None
    if args.balance_alpha is not None:          # class-balanced generator training (DEVIATIONS 2026-12-12)
        yt = train.y.numpy()
        cnt = np.bincount(yt).astype(float)
        sample_p = cnt[yt] ** (args.balance_alpha - 1.0)
    sp = species()

    kw = {"amp": True}
    if args.ema is not None:
        kw["ema_decay"] = args.ema
    if args.family in ("otcfm", "icfm", "diffusion"):
        kw["cfg_p"] = args.cfg_p
    if args.family == "cvae":
        kw["beta"] = args.beta
    fam = build(args.family, args.width, args.lr, dev, num_genera=196 if args.genus else 0, **kw)

    ckdir0 = os.path.join(CKPT, "gen", args.run_name) if args.run_name else None
    state = None
    if ckdir0 and os.path.exists(os.path.join(ckdir0, "last.pt")):
        prev = torch.load(os.path.join(ckdir0, "last.pt"), map_location="cpu", weights_only=False)
        same = {k: v for k, v in prev["args"].items() if k != "max_hours"} == \
               {k: v for k, v in vars(args).items() if k != "max_hours" and not (k == "balance_alpha" and v is None
                                                                                  and k not in prev["args"])}
        if "resume" in prev and same and prev["step"] >= args.steps:
            raise SystemExit(f"[gen] {args.run_name} already reached step {prev['step']}: nothing to resume")
        if "resume" in prev and same:
            state = prev
        else:
            print(f"[gen] last.pt in {ckdir0} has no resume state or other arguments: starting from scratch", flush=True)
    old_rec = None
    if state is not None and args.run_name:
        rp = os.path.join(RESULTS, "runs", f"{args.run_name}.json")
        old_rec = json.load(open(rp)) if os.path.exists(rp) else None
    run = Run(f"gen_{args.family}", {**vars(args), "n_train_chunks": len(train),
                                     "n_params_unet": n_params(fam.net),
                                     "n_params_total": sum(n_params(m) for k, m in fam.modules().items() if k != "ema")},
              run_id=args.run_name)
    ckdir = os.path.join(CKPT, "gen", run.id)
    os.makedirs(ckdir, exist_ok=True)
    if old_rec is not None:                       # keep the history recorded before the interruption
        run.rec["history"] = old_rec.get("history", [])
        run.rec["started_utc"] = old_rec.get("started_utc", run.rec["started_utc"])
        run.rec["resumed"] = old_rec.get("resumed", [])

    judge, judge_norm = None, None
    if args.probe_judge:
        judge, jmeta = load_classifier(args.probe_judge, dev)
        judge_norm = jmeta["norm_mode"]
    probe_classes = probe_species()
    if classes is not None:
        probe_classes = np.array([c for c in probe_classes if c in set(classes)])
        if len(probe_classes) < 8:                   # tiny class subsets (D5): probe a fixed draw of them
            probe_classes = np.sort(np.random.default_rng(0).choice(classes, min(16, len(classes)), replace=False))
    vrows = select_rows("validation", list(map(int, probe_classes)))
    vrng = np.random.default_rng(0)
    vrows = vrng.choice(vrows, size=min(2048, len(vrows)), replace=False)
    vb = Split("validation", vrows).bank()
    real_val = [(x, y, w) for x, y, w in vb.batches(128, None, dev, norm, drop_last=False)]
    real_art = artifact_stats(torch.cat([x for x, _, _ in real_val]))

    opts = [o for o in (getattr(fam, n, None) for n in ("opt", "opt_g", "opt_d")) if o is not None]
    base_lrs = [[g["lr"] for g in o.param_groups] for o in opts]

    def set_lr(step):
        f = min(1.0, step / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps)))
        for o, lrs in zip(opts, base_lrs):
            for g, lr in zip(o.param_groups, lrs):
                g["lr"] = lr * max(f, 0.02)

    def save(tag, resume=None):
        torch.save({**({"resume": resume} if resume else {}),"family": args.family, "width": args.width, "genus": args.genus, "norm_mode": args.norm,
                    "run_id": run.id, "git_sha": git_sha(), "step": step, "args": vars(args),
                    "modules": {k: m.state_dict() for k, m in fam.modules().items()}},
                   os.path.join(ckdir, f"{tag}.pt"))

    rng = np.random.default_rng(args.seed)
    step, t0, acc, h0, skip = 0, time.time(), {}, 0.0, 0
    if state is not None:
        for k, m in fam.modules().items():
            m.load_state_dict(state["modules"][k])
        r = state["resume"]
        for o, sd in zip(opts, r["opts"]):
            o.load_state_dict(sd)
        step, h0, skip = state["step"], r["hours"], r["epoch_batch"]
        fam.ema.n = r["ema_n"]
        rng.bit_generator.state = r["np_rng_epoch"]
        torch.set_rng_state(r["torch_rng"])
        torch.cuda.set_rng_state(r["cuda_rng"])
        run.rec.setdefault("resumed", []).append({"step": step, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        run._save()
        print(f"[gen] resumed at step {step} (epoch batch {skip}, {h0:.2f}h before)", flush=True)
    stop = False
    while not stop:
        ep_rng = rng.bit_generator.state                 # data order of this epoch is drawn from here
        for bi, (x, y, _) in enumerate(train.batches(args.batch, rng, dev, norm, sample_p=sample_p)):
            if skip:                                     # resuming mid-epoch: replay the order, skip done batches
                skip -= 1
                continue
            set_lr(step)
            fam.net.train()
            if args.mask_inputs:
                x = specaugment(x, p=0.5)
            for k, v in fam.train_step(x, y, step).items():
                acc.setdefault(k, []).append(v)
            step += 1
            if not all(math.isfinite(v[-1]) for v in acc.values()):
                run.finish("diverged", step=step, last={k: v[-1] for k, v in acc.items()})
                save("diverged")
                raise SystemExit(f"non-finite loss at step {step}")
            hours = h0 + (time.time() - t0) / 3600
            done = step >= args.steps or (args.max_hours and hours >= args.max_hours)
            if step % args.eval_every == 0 or done:
                fam.net.eval()
                pr = probe(fam, judge, judge_norm, real_val, norm, dev, probe_classes)
                run.epoch(step=step, hours=round(hours, 3), **{k: float(np.mean(v)) for k, v in acc.items()},
                          **pr, **{f"real_{k}": v for k, v in real_art.items()})
                print(f"[gen] step {step} {hours:.2f}h " + " ".join(f"{k}={np.mean(v):.4f}" for k, v in acc.items())
                      + " | " + " ".join(f"{k}={v:.3f}" for k, v in pr.items()), flush=True)
                acc = {}
                save("last", resume={"opts": [o.state_dict() for o in opts], "hours": hours, "ema_n": fam.ema.n,
                                      "np_rng_epoch": ep_rng, "epoch_batch": bi + 1,
                                      "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()})
                if step % (5 * args.eval_every) == 0:
                    save(f"step_{step:06d}")
            if done:
                stop = True
                break
    run.finish("completed", step=step, hours=h0 + (time.time() - t0) / 3600, checkpoint=os.path.join(ckdir, "last.pt"))


if __name__ == "__main__":
    main()
