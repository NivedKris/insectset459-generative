"""
Primary test for H2 (controlled scarcity), exactly as pre-registered (§4):

  paired difference in rSIPR between a reduced level (n recordings per scarcity species) and
  "full" (the same generator family trained on the unreduced corpus), over the scarcity species
  and the generator seeds; hierarchical bootstrap (generator seed → species), two-sided, α = 0.05.
  Reported for every SIPR judge; the claim is made only if it holds for at least 2 of 3 judge
  families (EffNet, ConvNeXt, kNN).

Pairing: seed s at level n is paired with seed s at "full" (same seed, same sampling seed), and
the same resampled species set is used for both levels in every bootstrap draw.
rSIPR on a resampled (seeds S, species C) set = Σ correct_syn / Σ n_syn·acc_real(c), with
acc_real(c) the judge's real Validation accuracy on species c (the species-weighted definition
of spl.eval.identity), so a species with acc_real = 0 cannot divide by zero.
"Holds" = the reduction is significant: diff < 0 and the 95% CI excludes 0.

  python -m spl.eval.scarcity --levels 10 30 100 --seeds 0 1 2 --name main
  (stage H:  SPL_RESULTS=results/h_eco ... --levels 3 10 --seeds 0 1 --name h)
"""
import argparse
import json
import os

import numpy as np

from spl.common import RESULTS
from spl.eval.identity import counts, load

OUT = f"{RESULTS}/analysis"
JUDGES = {"effv2s_s0": "EffNet", "convnext_t_s0": "ConvNeXt", "knn_ssl_s0": "kNN",
          "effv2s_s1": "EffNet", "effv2s_s2": "EffNet"}
PRIMARY = {"EffNet": "effv2s_s0", "ConvNeXt": "convnext_t_s0", "kNN": "knn_ssl_s0"}
B = int(os.environ.get("SCAR_B", 20_000))


def tables(level_tags, seeds, judge, real="real_validation"):
    """→ species ids, acc_real (k,), and {level: (S, k) correct, (S, k) n} on the shared species."""
    mr, lr = load(real, judge)
    rc = counts(mr, lr)
    per = {}
    for lev, fmt in level_tags.items():
        per[lev] = [counts(*load(fmt.format(s=s), judge)) for s in seeds]
    sp = sorted(set.intersection(*[set(t.index) for ts in per.values() for t in ts]) & set(rc.index))
    acc = (rc.loc[sp, "sum"] / rc.loc[sp, "count"]).to_numpy(float)
    out = {lev: (np.stack([t.loc[sp, "sum"].to_numpy(float) for t in ts]),
                 np.stack([t.loc[sp, "count"].to_numpy(float) for t in ts])) for lev, ts in per.items()}
    return sp, acc, out


def rsipr(ok, n, acc):
    return ok.sum() / (n * acc).sum()


def paired_test(a, b, acc, rng):
    """a, b: (ok, n) arrays (S, k) for the reduced level and full. Hierarchical bootstrap."""
    S, k = a[0].shape
    point = rsipr(*a, acc) - rsipr(*b, acc)
    bs = np.empty(B)
    for i in range(B):
        si = rng.integers(0, S, S)
        ci = rng.integers(0, k, k)
        w = np.zeros((S, k))
        np.add.at(w, (si[:, None], ci[None, :]), 1.0)                    # seed × species multiplicities
        bs[i] = ((w * a[0]).sum() / (w * a[1] * acc).sum()) - ((w * b[0]).sum() / (w * b[1] * acc).sum())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = float(min(1.0, 2 * min((bs >= 0).mean(), (bs <= 0).mean()) + 1 / B))
    return {"diff": float(point), "ci95": [float(lo), float(hi)], "p": p,
            "reduced": bool(point < 0 and hi < 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", nargs="+", type=int, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--judges", nargs="+", default=list(JUDGES))
    ap.add_argument("--name", required=True)
    ap.add_argument("--prefix", default="scar_n", help="scar_n (H2) or kcls_K (class-count check, D5)")
    ap.add_argument("--full-tag", default="scar_full", help="tag of the unreduced runs (scarL_full: 4x budget)")
    args = ap.parse_args()
    tags = {"full": f"syn_{args.full_tag}_s{{s}}", **{f"n{n}": f"syn_{args.prefix}{n}_s{{s}}" for n in args.levels}}
    rng = np.random.default_rng(0)
    res = {"levels": args.levels, "seeds": args.seeds, "judges": {}}
    for j in args.judges:
        sp, acc, t = tables(tags, args.seeds, j)
        r = {"n_species": len(sp), "acc_real": float(np.mean(acc)),
             "rsipr": {lev: float(rsipr(*t[lev], acc)) for lev in tags},
             "rsipr_per_seed": {lev: [float(rsipr(t[lev][0][i], t[lev][1][i], acc)) for i in range(len(args.seeds))]
                                for lev in tags},
             "vs_full": {f"n{n}": paired_test(t[f"n{n}"], t["full"], acc, rng) for n in args.levels}}
        res["judges"][j] = r
        print(f"[scarcity] {j}: " + "  ".join(f"{lev} {v:.3f}" for lev, v in r["rsipr"].items()))
    if args.prefix != "scar_n":                  # exploratory contrasts: two-sided estimates only
        os.makedirs(OUT, exist_ok=True)
        json.dump(res, open(f"{OUT}/scarcity_{args.name}.json", "w"), indent=1)
        return
    primary = f"n{min(args.levels)}"                                      # pre-registered: smallest n vs full
    fam = {f: res["judges"][jt]["vs_full"][primary]["reduced"] for f, jt in PRIMARY.items() if jt in res["judges"]}
    res["primary"] = {"contrast": f"{primary} - full", "families_reduced": fam,
                      "h2_holds": bool(sum(fam.values()) >= 2)}
    print(f"[scarcity] primary {primary} vs full: {fam} → H2 {'holds' if res['primary']['h2_holds'] else 'not supported'}")
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/scarcity_{args.name}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
