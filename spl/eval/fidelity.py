"""
Fidelity metrics for a synthetic set vs real Validation data, in a fixed embedding space.

  python -m spl.eval.fidelity --embed-tag ssl_j3 --syn syn_otcfm_s0_k0 --name otcfm_s0

Embeddings come from spl.eval.judge --embed (or spl.ssl.embed), files
results/v2/per_sample/<source>__<embed_tag>.emb.npy. Reported per tier (and pooled):
  MMD²   unbiased, RBF, median-heuristic bandwidth fixed from REAL data, with a real-vs-real
         reference (two disjoint halves of real, split by recording) as the noise floor
  FD     Fréchet distance (FAD-style; no L2-normalisation)
  PRDC   precision, recall, density, coverage (Naeem et al. 2020), k = 5
Per species (species with ≥ --min-real real chunks): MMD² vs real, so fidelity can be
correlated with per-species rSIPR (the "fidelity doesn't predict identity" claim).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from spl.data.dataset import species
from spl.eval.fidelity_core import frechet_distance, median_bandwidth, mmd2_unbiased
from spl.common import DATA, RESULTS

PS = f"{RESULTS}/per_sample"
OUT = f"{RESULTS}/analysis"


def prdc(real: np.ndarray, fake: np.ndarray, k: int = 5) -> dict:
    """Naeem et al. 2020. Computed on GPU when available."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    R, Fk = torch.as_tensor(real, device=dev).float(), torch.as_tensor(fake, device=dev).float()
    d_rr = torch.cdist(R, R)
    radii = d_rr.kthvalue(k + 1, dim=1).values            # k-NN radius of each real point (self = 0)
    d_rf = torch.cdist(R, Fk)                              # (nR, nF)
    inside = d_rf <= radii[:, None]
    precision = inside.any(0).float().mean()
    density = inside.float().sum(0).mean() / k
    d_ff = torch.cdist(Fk, Fk)
    radii_f = d_ff.kthvalue(k + 1, dim=1).values
    recall = (torch.cdist(Fk, R) <= radii_f[:, None]).any(0).float().mean()
    coverage = (d_rf.min(1).values <= radii).float().mean()
    return {"precision": float(precision), "recall": float(recall), "density": float(density),
            "coverage": float(coverage)}


def _sub(x, n, rng):
    return x if len(x) <= n else x[rng.choice(len(x), n, replace=False)]


def block(real, fake, real_rec, rng, n_max=2000, bw=None):
    r = _sub(real, n_max, rng)
    f = _sub(fake, n_max, rng)
    bw = bw or median_bandwidth(r, r)
    # real-vs-real floor: split real by recording into two halves
    recs = np.unique(real_rec)
    half = set(rng.permutation(recs)[: len(recs) // 2])
    m = np.array([q in half for q in real_rec])
    floor = mmd2_unbiased(_sub(real[m], n_max // 2, rng), _sub(real[~m], n_max // 2, rng), bandwidth=bw) \
        if m.sum() > 10 and (~m).sum() > 10 else float("nan")
    return {"mmd2": mmd2_unbiased(r, f, bandwidth=bw), "mmd2_real_floor": floor,
            "fd": frechet_distance(r.astype(np.float64), f.astype(np.float64)),
            **prdc(r, f), "n_real": len(r), "n_syn": len(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed-tag", required=True)
    ap.add_argument("--syn", required=True)
    ap.add_argument("--real", default="real_validation")
    ap.add_argument("--name", required=True)
    ap.add_argument("--tier", default="tier_v1")
    ap.add_argument("--min-real", type=int, default=20)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    tier_of = species()[args.tier]
    ld = lambda s: (pd.read_csv(f"{PS}/{s}.meta.csv"), np.load(f"{PS}/{s}__{args.embed_tag}.emb.npy").astype(np.float32))
    mr, er = ld(args.real)
    ms, es = ld(args.syn)
    if "val_row" in ms and args.real == "real_validation":
        # controls / round trips are built FROM Validation chunks: drop their source recordings
        # from the reference, otherwise a "real" control is compared with itself
        vi = pd.read_csv(f"{DATA}/validation_index.csv")
        phys = vi.set_index("row")["recording_id" if "recording_id" in vi else "recording_idx"]  # physical file
        g = mr["row"].map(phys)
        src = set(g[mr["row"].isin(ms["val_row"])])
        keep = ~g.isin(src).to_numpy()
        mr, er = mr[keep].reset_index(drop=True), er[keep]
        print(f"[fidelity] reference excludes {len(src)} source recordings ({(~keep).sum()} chunks)")
    sub = set(ms.class_id) < set(mr.class_id)           # class-subset run (scarcity / class count, D5)
    if sub:                                              # compare against the same species only
        keep = mr.class_id.isin(set(ms.class_id)).to_numpy()
        mr, er = mr[keep].reset_index(drop=True), er[keep]
        print(f"[fidelity] class-subset run: reference restricted to its {ms.class_id.nunique()} species")
    rec = mr["recording_idx"].to_numpy()
    bw = median_bandwidth(_sub(er, 2000, rng), _sub(er, 2000, rng))
    res = {"embed": args.embed_tag, "syn": args.syn, "bandwidth": bw, "class_subset": bool(sub),
           "tiers": {}, "per_species": {}}
    tr, ts = mr.class_id.map(tier_of).to_numpy(), ms.class_id.map(tier_of).to_numpy()
    for t in sorted(set(tr)) + ["ALL"]:
        a = np.ones(len(tr), bool) if t == "ALL" else tr == t
        b = np.ones(len(ts), bool) if t == "ALL" else ts == t
        if a.sum() < 2 or b.sum() < 2:                   # tier absent from a class-subset run
            continue
        res["tiers"][t] = block(er[a], es[b], rec[a], rng, bw=bw)
        print(f"[fidelity] {t}: " + " ".join(f"{k}={v:.4f}" for k, v in res["tiers"][t].items() if isinstance(v, float)))
    for c in np.intersect1d(mr.class_id.unique(), ms.class_id.unique()):
        a, b = (mr.class_id == c).to_numpy(), (ms.class_id == c).to_numpy()
        if a.sum() >= args.min_real and b.sum() >= 10:
            res["per_species"][int(c)] = {"mmd2": mmd2_unbiased(_sub(er[a], 500, rng), es[b], bandwidth=bw),
                                          "n_real": int(a.sum())}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/fidelity_{args.name}.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
