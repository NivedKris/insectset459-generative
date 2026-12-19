"""
Identity analysis (WS2a/b): SIPR, real accuracy, rSIPR per tier, for several judges.

  python -m spl.eval.identity --syn syn_otcfm_s0_k0 --judges effv2s_s0 effv2s_s1 convnext_t_s0 \
      --name otcfm_s0 [--tier tier_v1] [--subset all|recordist_disjoint|active]

Definitions (per judge J, tier T):
  SIPR_T   = Σ_c correct_syn(c) / Σ_c n_syn(c)                 (pooled over species c ∈ T)
  Acc_T    = Σ_c n_syn(c)·acc_real(c) / Σ_c n_syn(c)            (real Validation accuracy,
             reweighted to the synthetic species mix, so numerator and denominator average
             over species with the SAME weights; chunk-pooled accuracy is kept as acc_real_pooled)
  rSIPR_T  = SIPR_T / Acc_T                                    (judge-normalised identity)
CIs: species-cluster bootstrap, 10,000 resamples within tier (paired for rSIPR).
Interaction test: GEE logistic regression correct ~ C(source) * C(tier), clustered by species,
exchangeable working correlation. The source × tier terms test whether the synthetic deficit
depends on tier, which is exactly R2's "is it tail-specific?" question.

Subsets of REAL chunks (synthetic samples unaffected):
  recordist_disjoint  only chunks whose (species, recordist) never occurs in train
  active              chunks with contrast_db ≥ the preregistered threshold (--active-db)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from spl.data.dataset import species
from spl.common import RESULTS

PS = f"{RESULTS}/per_sample"
OUT = f"{RESULTS}/analysis"
B = 10_000


def load(stag: str, jtag: str) -> tuple[pd.DataFrame, np.ndarray]:
    meta = pd.read_csv(os.path.join(PS, f"{stag}.meta.csv"))
    lg = np.load(os.path.join(PS, f"{stag}__{jtag}.logits.npy"))
    assert len(meta) == len(lg), (stag, jtag)
    return meta, lg


def counts(meta: pd.DataFrame, logits: np.ndarray, mask=None) -> pd.DataFrame:
    d = pd.DataFrame({"class_id": meta["class_id"].to_numpy(), "ok": logits.argmax(1) == meta["class_id"].to_numpy()})
    if mask is not None:
        d = d[mask]
    return d.groupby("class_id")["ok"].agg(["sum", "count"])


def boot_tier(s_syn, c_syn, s_real, c_real, rng):
    k = len(s_syn)
    idx = rng.integers(0, k, (B, k))
    acc_c = s_real / c_real                                    # per-species real accuracy
    syn = s_syn[idx].sum(1) / c_syn[idx].sum(1)
    real = (c_syn[idx] * acc_c[idx]).sum(1) / c_syn[idx].sum(1)   # same species weights as SIPR
    pt = lambda a, b: a.sum() / b.sum()
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    sipr, acc = pt(s_syn, c_syn), pt(c_syn * acc_c, c_syn)
    return {"n_species": int(k), "n_syn": int(c_syn.sum()), "n_real": int(c_real.sum()),
            "sipr": sipr, "sipr_ci": ci(syn),
            "acc_real": acc, "acc_real_ci": ci(real), "acc_real_pooled": pt(s_real, c_real),
            "gap_pts": 100 * (acc - sipr), "gap_ci": ci(100 * (real - syn)),
            "rsipr": sipr / acc, "rsipr_ci": ci(syn / real)}


def gee_interaction(meta_s, lg_s, meta_r, lg_r, tier_of, mask_r=None) -> dict:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    a = pd.DataFrame({"class_id": meta_s.class_id, "ok": (lg_s.argmax(1) == meta_s.class_id).astype(int), "source": "syn"})
    r = pd.DataFrame({"class_id": meta_r.class_id, "ok": (lg_r.argmax(1) == meta_r.class_id).astype(int), "source": "real"})
    if mask_r is not None:
        r = r[mask_r]
    a = a[a.class_id.isin(set(r.class_id))]                 # same species on both sides
    r = r[r.class_id.isin(set(a.class_id))]
    d = pd.concat([a, r], ignore_index=True)
    d["tier"] = d.class_id.map(tier_of)
    try:
        m = smf.gee("ok ~ C(source, Treatment('real')) * C(tier)", groups="class_id", data=d,
                    family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
        names = list(m.params.index)
        inter = [p for p in names if ":" in p]
        R = np.zeros((len(inter), len(names)))
        for i, p in enumerate(inter):
            R[i, names.index(p)] = 1.0
        w = m.wald_test(R, scalar=True)
        return {"coef": m.params[inter].to_dict(), "se": m.bse[inter].to_dict(),
                "p": m.pvalues[inter].to_dict(), "wald_chi2": float(np.squeeze(w.statistic)),
                "wald_p": float(w.pvalue), "df": len(inter), "n_obs": int(len(d))}
    except Exception as e:                      # recorded, never silently dropped
        return {"error": f"{type(e).__name__}: {e}", "wald_chi2": float("nan"), "wald_p": float("nan"), "df": 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--syn", required=True, help="source tag of the synthetic set (e.g. syn_otcfm_s0_k0)")
    ap.add_argument("--real", default="real_validation")
    ap.add_argument("--judges", nargs="+", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tier", default="tier_v1", choices=["tier_v1", "tier_v2", "tier_q"])
    ap.add_argument("--active-db", type=float, default=None, help="contrast threshold for 'active' subset")
    ap.add_argument("--no-gee", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    sp = species()
    tier_of = sp[args.tier]
    res = {"syn": args.syn, "real": args.real, "tier_scheme": args.tier, "judges": {}}

    subsets = {"all": None}
    meta_r0 = pd.read_csv(os.path.join(PS, f"{args.real}.meta.csv"))
    if "recordist_in_train" in meta_r0:
        subsets["recordist_disjoint"] = ~meta_r0["recordist_in_train"].astype(bool).to_numpy()
    if "source_sr" in meta_r0:          # recordings < 48 kHz have an empty 22–24 kHz band (T4 64% vs ~45%)
        subsets["fullband"] = (meta_r0["source_sr"] >= 48000).to_numpy()
    if args.active_db is not None:
        subsets["active"] = (meta_r0["contrast_db"] >= args.active_db).to_numpy()

    for j in args.judges:
        ms, ls = load(args.syn, j)
        mr, lr = load(args.real, j)
        cs = counts(ms, ls)
        res["judges"][j] = {}
        for sname, mask in subsets.items():
            cr = counts(mr, lr, mask)
            both = cs.join(cr, lsuffix="_s", rsuffix="_r", how="inner")
            both["tier"] = both.index.map(tier_of)
            tab = {}
            for t in sorted(both.tier.unique()) + ["ALL"]:
                sub = both if t == "ALL" else both[both.tier == t]
                tab[t] = boot_tier(*(sub[c].to_numpy().astype(float) for c in ("sum_s", "count_s", "sum_r", "count_r")), rng)
            if not args.no_gee:
                tab["gee_source_x_tier"] = gee_interaction(ms, ls, mr, lr, tier_of, mask)
            res["judges"][j][sname] = tab
            print(f"\n== {args.syn} | judge {j} | real subset: {sname}")
            print(f"{'tier':5} {'#sp':>4} {'SIPR%':>6} {'Acc%':>6} {'gap':>6} {'rSIPR':>6}  rSIPR 95% CI")
            for t, v in tab.items():
                if t.startswith("gee"):
                    print(f"  GEE source×tier: Wald χ²={v['wald_chi2']:.1f} (df {v['df']}), p={v['wald_p']:.2g}")
                    continue
                print(f"{t:5} {v['n_species']:4d} {100*v['sipr']:6.1f} {100*v['acc_real']:6.1f} {v['gap_pts']:6.1f} "
                      f"{v['rsipr']:6.3f}  [{v['rsipr_ci'][0]:.3f}, {v['rsipr_ci'][1]:.3f}]")
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, f"identity_{args.name}.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
