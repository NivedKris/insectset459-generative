"""
F4: real-vs-synthetic discriminator AUC per tier, in a fixed label-free embedding space.

  python -m spl.eval.disc_auc --embed-tag ssl_s0 --syn syn_otcfm_s0_k0 --name otcfm_s0_k0

For each tier: real Validation chunks of that tier's species vs synthetic samples of the same
species, balanced by subsampling. Standardised logistic regression, 5-fold GroupKFold with
groups = species, so a fold's test species are never seen in training: the AUC measures
detectable "synthetic-ness" that generalises across species, not per-species memorisation.
AUC 0.5 = indistinguishable. The same procedure on two disjoint halves of real data (split by
recording) gives the floor. Writes results/v2/analysis/disc_<name>.json.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from spl.data.dataset import species
from spl.common import RESULTS

PS = f"{RESULTS}/per_sample"
OUT = f"{RESULTS}/analysis"


def cv_auc(a: np.ndarray, ya: np.ndarray, b: np.ndarray, yb: np.ndarray, rng, folds: int = 5) -> dict:
    n = min(len(a), len(b))
    ia, ib = rng.choice(len(a), n, replace=False), rng.choice(len(b), n, replace=False)
    X = np.concatenate([a[ia], b[ib]]).astype(np.float32)
    lab = np.r_[np.zeros(n), np.ones(n)]
    grp = np.r_[ya[ia], yb[ib]]
    k = min(folds, len(np.unique(grp)))
    if k < 2:
        return {"auc": None, "n_per_side": int(n)}
    aucs = []
    for tr, te in GroupKFold(k).split(X, lab, grp):
        if len(np.unique(lab[te])) < 2:
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        clf.fit(X[tr], lab[tr])
        aucs.append(roc_auc_score(lab[te], clf.predict_proba(X[te])[:, 1]))
    return {"auc": float(np.mean(aucs)) if aucs else None, "auc_fold_sd": float(np.std(aucs)) if aucs else None,
            "n_per_side": int(n), "folds": len(aucs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed-tag", required=True)
    ap.add_argument("--syn", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tier", default="tier_v1")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    sp = species()
    er = np.load(f"{PS}/real_validation__{args.embed_tag}.emb.npy")
    mr = pd.read_csv(f"{PS}/real_validation.meta.csv", usecols=["class_id", "recording_idx"])
    es = np.load(f"{PS}/{args.syn}__{args.embed_tag}.emb.npy")
    ys = pd.read_csv(f"{PS}/{args.syn}.meta.csv", usecols=["class_id"]).class_id.to_numpy()
    yr, rec = mr.class_id.to_numpy(), mr.recording_idx.to_numpy()
    tiers = sp[args.tier]
    out = {"syn": args.syn, "embed": args.embed_tag, "tier_col": args.tier, "tiers": {}}
    for t in ["all"] + sorted(tiers.unique()):
        cls = set(sp.index) if t == "all" else set(tiers[tiers == t].index)
        mr_t, ms_t = np.isin(yr, list(cls)), np.isin(ys, list(cls))
        cls = cls & set(ys[ms_t])                       # only species present in the synthetic set
        mr_t &= np.isin(yr, list(cls))
        res = cv_auc(er[mr_t], yr[mr_t], es[ms_t], ys[ms_t], rng)
        # floor: real vs real, halves split by recording (both halves cover the same species)
        recs = np.unique(rec[mr_t]); half = set(rng.permutation(recs)[: len(recs) // 2].tolist())
        h = np.isin(rec, list(half))
        a, b = mr_t & h, mr_t & ~h
        res["floor_real_vs_real"] = cv_auc(er[a], yr[a], er[b], yr[b], rng)["auc"]
        out["tiers"][t] = res
        print(f"[disc] {args.name} {t}: AUC {res['auc']}  floor {res['floor_real_vs_real']}  n={res['n_per_side']}")
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f"{OUT}/disc_{args.name}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
