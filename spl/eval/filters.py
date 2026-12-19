"""
Synthetic-sample selection strategies (WS5) → per-sample weights for spl.cls.train --syn-weights.

  python -m spl.eval.filters --syn syn_otcfm_s0_bank500 --cache data/v2/syn/otcfm_s0_bank500.npz \
      --judge effv2s_s1 --strategy class_adaptive --dose 1.0 --tiers T4 --seed 0 --name <name>

Dose: species c ∈ --tiers receives up to round(dose × n_train_chunks(c)) synthetic samples
(other species get none). Strategies, using the FILTER judge (never the SIPR judge):
  random          no filtering, random selection up to the dose
  hard_top1       keep argmax = c (v1's filter), then random up to the dose
  top5            keep c ∈ top-5
  class_adaptive  rank the species' samples by p(c|x), take the top `dose` count (every species
                  gets its full dose if the bank is large enough, so the tail isn't starved)
  calibrated      temperature-scale the judge on real Validation (min NLL), keep p_T(c|x) ≥ τ
  soft            random selection up to the dose, loss weight = calibrated p_T(c|x)
"Oversample-then-filter" = any strategy applied to a large bank (e.g. 500/species).
Writes data/v2/filters/<name>.npy (weights; 0 = unused) and data/v2/filters/<name>.json (report:
retained = passed the filter; used = retained and within the dose).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from spl.data.dataset import species
from spl.common import DATA, RESULTS

PS = f"{RESULTS}/per_sample"
OUT = f"{DATA}/filters"


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    z = torch.as_tensor(logits, dtype=torch.float32)
    t = torch.as_tensor(y)
    logT = torch.zeros((), requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / logT.exp(), t)
        loss.backward()
        return loss
    opt.step(closure)
    return float(logT.exp())


def select(meta, logits, strategy, dose, tiers_on, sp, rng, T=1.0, tau=0.5):
    y = meta["class_id"].to_numpy()
    p = torch.softmax(torch.as_tensor(logits, dtype=torch.float32) / T, 1).numpy()
    p_c = p[np.arange(len(y)), y]
    top1 = logits.argmax(1) == y
    top5 = (np.argsort(-logits, 1)[:, :5] == y[:, None]).any(1)
    passed = {"random": np.ones(len(y), bool), "hard_top1": top1, "top5": top5,
              "class_adaptive": np.ones(len(y), bool), "calibrated": p_c >= tau,
              "soft": np.ones(len(y), bool)}[strategy]
    w = np.zeros(len(y), np.float32)
    report = []
    for c in np.unique(y):
        tier = sp.loc[c, "tier_v1"]
        idx = np.nonzero(y == c)[0]
        quota = int(round(dose * sp.loc[c, "n_train_chunks"])) if tier in tiers_on else 0
        ok = idx[passed[idx]]
        if strategy == "class_adaptive":
            chosen = ok[np.argsort(-p_c[ok])][:quota]
        else:
            chosen = rng.permutation(ok)[:quota]
        w[chosen] = p_c[chosen] if strategy == "soft" else 1.0
        report.append({"class_id": int(c), "tier": tier, "bank": len(idx), "retained": int(len(ok)),
                       "quota": quota, "used": int(len(chosen))})
    return w, pd.DataFrame(report)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--syn", required=True, help="source tag (per-sample files)")
    ap.add_argument("--judge", required=True, help="FILTER judge tag")
    ap.add_argument("--strategy", required=True,
                    choices=["random", "hard_top1", "top5", "class_adaptive", "calibrated", "soft"])
    ap.add_argument("--dose", type=float, required=True)
    ap.add_argument("--tiers", nargs="+", default=["T4"])
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    sp = species()
    meta = pd.read_csv(f"{PS}/{args.syn}.meta.csv")
    lg = np.load(f"{PS}/{args.syn}__{args.judge}.logits.npy").astype(np.float32)
    T = 1.0
    if args.strategy in ("calibrated", "soft"):
        rv = pd.read_csv(f"{PS}/real_validation.meta.csv", usecols=["class_id"])
        T = fit_temperature(np.load(f"{PS}/real_validation__{args.judge}.logits.npy").astype(np.float32),
                            rv.class_id.to_numpy())
    w, rep = select(meta, lg, args.strategy, args.dose, set(args.tiers), sp, rng, T, args.tau)
    os.makedirs(OUT, exist_ok=True)
    np.save(f"{OUT}/{args.name}.npy", w)
    on = rep[rep.quota > 0]
    summary = {"strategy": args.strategy, "dose": args.dose, "tiers": args.tiers, "judge": args.judge,
               "temperature": T, "tau": args.tau, "syn": args.syn,
               "n_species_targeted": int(len(on)), "n_used": int((w > 0).sum()),
               "species_zero_used": int((on.used == 0).sum()),
               "species_below_quota": int((on.used < on.quota).sum()),
               "mean_used_per_species": float(on.used.mean()) if len(on) else 0.0,
               "mean_retained_per_species": float(on.retained.mean()) if len(on) else 0.0,
               "per_species": rep.to_dict("records")}
    json.dump(summary, open(f"{OUT}/{args.name}.json", "w"), indent=1)
    print(f"[filters] {args.name}: used {summary['n_used']} | species with 0 used: {summary['species_zero_used']}"
          f"/{len(on)} | below quota: {summary['species_below_quota']} | T={T:.3f}")


if __name__ == "__main__":
    main()
