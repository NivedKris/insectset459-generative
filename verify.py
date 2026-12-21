"""
Independent check of the numbers in the paper, its supplement and the response letter. CPU only, no raw audio.

    python verify.py            # everything except the GEE tests (a few minutes)
    python verify.py --gee      # also refit the GEE source x tier tests (slower)

It imports nothing from spl/. Metrics are re-implemented here from their definitions and computed from predictions/
(top-1 class of every judge for every sample; recording-level predictions of every classifier).
Each printed number in expected_numbers.json ends up in one of two groups:
  recomputed  derived again here from predictions and compared with the printed value
  traced      not derivable from predictions (needs audio, embeddings or checkpoints); it is only checked to be what
              `python -m spl.report` produces from the result files in results/
Exit code 0 only if every check passes.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))
PREREG = "851c7ebd8c45ac686b316ef21e751850658f5c45daa00d65cb88aebe23bc325d"
EXP = json.load(open("expected_numbers.json"))
ROOT = {"": ("predictions/v2", "results/v2", "data/v2"), "h.": ("predictions/h_eco", "results/h_eco", "data/h_eco")}
TIER = {p: pd.read_csv(f"{d}/species.csv").set_index("class_id").tier_v1 for p, (_, _, d) in ROOT.items()}
_cache = {}


def src(p, tag):
    if (p, tag) not in _cache:
        f = f"{ROOT[p][0]}/sources/{tag}.npz"
        _cache[p, tag] = dict(np.load(f)) if os.path.exists(f) else None
    return _cache[p, tag]


def per_species(cls, hit, K):
    return np.bincount(cls, weights=hit, minlength=K), np.bincount(cls, minlength=K).astype(float)


def identity(p, tag, judge, subset="all", species=None):
    """ok_syn, n_syn, acc_real per species, restricted to species present on both sides."""
    s, r = src(p, tag), src(p, "real_validation")
    if s is None or judge not in s:
        return None
    K = len(TIER[p])
    m = np.ones(len(r["class_id"]), bool)
    if subset == "recordist_disjoint":
        m = ~r["recordist_in_train"].astype(bool)
    elif subset == "fullband":
        m = r["source_sr"] >= 48000
    ok, n = per_species(s["class_id"], s[judge] == s["class_id"], K)
    rok, rn = per_species(r["class_id"][m], (r[judge] == r["class_id"])[m], K)
    keep = (n > 0) & (rn > 0)
    return ok, n, np.divide(rok, rn, out=np.zeros(K), where=rn > 0), keep


def tier_mask(p, t):
    v = TIER[p].sort_index().to_numpy()
    return np.ones(len(v), bool) if t == "ALL" else v == t


def stat(p, tag, judge, subset, t, what):
    x = identity(p, tag, judge, subset)
    if x is None:
        return None
    ok, n, acc, keep = x
    i = np.nonzero(keep & tier_mask(p, t))[0]
    sipr, a = ok[i].sum() / n[i].sum(), (n[i] * acc[i]).sum() / n[i].sum()
    if what in ("sipr", "acc", "rsipr"):
        return {"sipr": 100 * sipr, "acc": 100 * a, "rsipr": sipr / a}[what]
    rng = np.random.default_rng(12345)
    b = rng.choice(i, (10000, len(i)))
    return np.percentile(ok[b].sum(1) / (n[b] * acc[b]).sum(1), 2.5 if what == "rsipr_lo" else 97.5)


def gee(p, tag, judge, subset):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    s, r = src(p, tag), src(p, "real_validation")
    if s is None or judge not in s:
        return None
    m = {"all": slice(None), "recordist_disjoint": ~r["recordist_in_train"].astype(bool),
         "fullband": r["source_sr"] >= 48000}[subset]
    a = pd.DataFrame({"c": s["class_id"], "ok": (s[judge] == s["class_id"]).astype(int), "syn": 1})
    b = pd.DataFrame({"c": r["class_id"][m], "ok": (r[judge] == r["class_id"])[m].astype(int), "syn": 0})
    both = set(a.c) & set(b.c)
    d = pd.concat([a[a.c.isin(both)], b[b.c.isin(both)]], ignore_index=True)
    d["tier"] = d.c.map(TIER[p])
    fit = smf.gee("ok ~ syn * C(tier)", groups="c", data=d, family=sm.families.Binomial(),
                  cov_struct=sm.cov_struct.Exchangeable()).fit()
    names = list(fit.params.index)
    L = np.eye(len(names))[[i for i, x in enumerate(names) if ":" in x]]
    return float(fit.wald_test(L, scalar=True).pvalue)


SCAR = {"main": ("syn_scar_n{n}_s{s}", "syn_scar_full_s{s}"), "exposure": ("syn_scarx_n{n}_s{s}", "syn_scar_full_s{s}"),
        "long": ("syn_scarL_n{n}_s{s}", "syn_scarL_full_s{s}"), "classcount": ("syn_kcls_K{n}_s{s}", "syn_scar_full_s{s}"),
        "h": ("syn_scar_n{n}_s{s}", "syn_scar_full_s{s}")}
_scar = {}


def scarcity(p, name, judge, level, what):
    key = (p, name, judge, level)
    if key not in _scar:
        red, full = SCAR[name]
        seeds = range(2 if name == "h" else 3)
        allsp = None
        for lv in json.load(open(f"{ROOT[p][1]}/analysis/scarcity_{name}.json"))["levels"]:    # same species at all levels
            for s in seeds:
                for tag in (red.format(n=lv, s=s), full.format(s=s)):
                    k = identity(p, tag, judge)[3]
                    allsp = k if allsp is None else allsp & k
        i = np.nonzero(allsp)[0]
        tag = full if level == "full" else red.replace("{n}", level[1:])
        a = [identity(p, tag.format(s=s), judge) for s in seeds]
        b = [identity(p, full.format(s=s), judge) for s in seeds]
        ok = lambda z: np.stack([x[0][i] for x in z])
        den = lambda z: np.stack([x[1][i] * x[2][i] for x in z])
        _scar[key] = ok(a), den(a), ok(b), den(b)
    A, Da, F, Df = _scar[key]
    if what == "rsipr":
        return A.sum() / Da.sum()
    if what == "diff":
        return A.sum() / Da.sum() - F.sum() / Df.sum()
    rng = np.random.default_rng(777)
    S, k = A.shape
    bs = []
    for _ in range(10000):
        g = np.ix_(rng.integers(0, S, S), rng.integers(0, k, k))
        bs.append(A[g].sum() / Da[g].sum() - F[g].sum() / Df[g].sum())
    return np.percentile(bs, 2.5 if what == "lo" else 97.5)


_rec = {}


def rec_f1(split):
    """{run: per-class F1 on recordings}"""
    if split not in _rec:
        z = np.load(f"predictions/v2/recordings_{split}.npz")
        y, K = z["truth"], len(TIER[""])
        out = {}
        for r in z.files:
            if r != "truth":
                tp, t, q = (np.bincount(v, minlength=K) for v in (y[z[r] == y], y, z[r]))
                out[r] = np.divide(2 * tp, t + q, out=np.zeros(K), where=(t + q) > 0)
        _rec[split] = out
    return _rec[split]


def runs(split, stage, cond):
    """array [cache][classifier seed] of Tier-4 macro-F1"""
    t4 = tier_mask("", "T4")
    d = {}
    for r, f in rec_f1(split).items():
        m = re.fullmatch(re.escape(f"{stage}__{cond}") + r"__c(\d+)__s(\d+)", r)
        if m:
            d.setdefault(int(m[1]), {})[int(m[2])] = f[t4].mean()
    return np.array([[d[c][s] for s in sorted(d[c])] for c in sorted(d)]) if d else None


_hb = {}


def downstream(split, name, ref, cond):
    key = (split, name, ref, cond)
    if key not in _hb:
        st, c = cond.split(":") if ":" in cond else ("G2", cond)
        x, b = runs(split, st, c), runs(split, "G2", ref)
        if x is None or b is None:
            return None
        d = x - b[0][None, :]
        rng = np.random.default_rng(99)
        B, (nc, ns) = 40000, d.shape
        ci = rng.integers(0, nc, (B, nc))
        si = rng.integers(0, ns, (B, nc, ns))
        boot = d[ci[:, :, None], si].mean((1, 2))
        p = (np.sum(np.abs(boot - d.mean()) >= abs(d.mean())) + 1) / (B + 1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        l90, h90 = np.percentile(boot, [5, 95])
        _hb[key] = {"diff": d.mean(), "lo": lo, "hi": hi, "p": p, "lo90": l90, "hi90": h90,
                    "equiv": "equivalent" if l90 > -0.01 and h90 < 0.01 else "not equivalent"}
    return _hb[key]


def holm(split, name, ref, cond):
    f = json.load(open(f"results/v2/analysis/downstream_{name}.json"))["comparisons"][ref]
    p = {c: downstream(split, name, ref, c)["p"] for c in f}
    run = 0.0
    for i, c in enumerate(sorted(p, key=p.get)):
        run = max(run, min(1.0, (len(p) - i) * p[c]))
        if c == cond:
            return run


def recompute(key, with_gee):
    """value, tolerance (None = printed precision); or None when the number can only be traced"""
    p, k = ("h.", key[2:]) if key.startswith("h.") else ("", key)
    if k.endswith(".abs"):
        x = recompute(key[:-4] + ".diff", with_gee)
        return None if x is None else (abs(x[0]), x[1])
    J = r"(effv2s_s\d|convnext_t_s0|knn_ssl_s0)"
    if m := re.fullmatch(rf"id\.(.+)\.{J}\.(all|fullband|recordist_disjoint)\.(T\d|ALL)\.(rsipr|rsipr_lo|rsipr_hi|sipr|acc)", k):
        tag = json.load(open(f"{ROOT[p][1]}/analysis/identity_{m[1]}.json"))["syn"]
        v = stat(p, tag, *m.groups()[1:])
        return None if v is None else (v, 0.02 if "_" in m[5] else None)
    if m := re.fullmatch(rf"id3\.(.+)\.{J}\.(\w+)\.(T\d|ALL)\.(mean|min|max)", k):
        v = [stat(p, f"syn_{m[1]}_s{s}_k0", m[2], m[3], m[4], "rsipr") for s in range(3)]
        return None if None in v else (getattr(np, m[5])(v), None)
    if (m := re.fullmatch(rf"gee(max|min)\.(.+)\.{J}\.(all|fullband|recordist_disjoint)", k)) and with_gee:
        v = [gee(p, f"syn_{m[2]}_s{s}_k0", m[3], m[4]) for s in range(3)]
        return None if None in v else ((max if m[1] == "max" else min)(v), "rel")
    if m := re.fullmatch(rf"scar\.(main|exposure|long|classcount|h)\.{J}\.(full|n\d+)\.(rsipr|diff|lo|hi)", k):
        return scarcity(p, *m.groups()), 0.015 if m[4] in ("lo", "hi") else None
    if m := re.fullmatch(r"down\.(\w+?)_T4_(validation|test)\.mean\.(.+)", k):
        st, c = m[3].split(":") if ":" in m[3] else ("G2", m[3])
        return runs(m[2], st, c).mean(), None
    if m := re.fullmatch(r"down\.((\w+?)_T4_(validation|test))\.(specaug|raw)\.(.+)\.(diff|lo|hi|lo90|hi90|p_holm|equiv)", k):
        if m[6] == "p_holm":
            return holm(m[3], m[1], m[4], m[5]), "p"
        return downstream(m[3], m[1], m[4], m[5])[m[6]], 0.0015 if m[6] in ("lo", "hi", "lo90", "hi90") else None
    if m := re.fullmatch(r"screen\.(.+)", k):
        x = runs("validation", "G1", m[1])
        return None if x is None else (x.mean(), None)
    if m := re.fullmatch(r"cas\.(.+)\.(T\d|all)", k):
        f = [v for r, v in rec_f1("validation").items() if re.fullmatch(r"F\d__" + re.escape(m[1]) + r"__c\d+__s\d+", r)]
        if f:
            return float(np.mean([v[tier_mask("", "ALL" if m[2] == "all" else m[2])].mean() for v in f])), None
    if m := re.fullmatch(r"judge\.(effv2s|convnext_t)_s(\d)\.rec_f1", k):
        f = [v for r, v in rec_f1("validation").items() if re.fullmatch(rf"B\d__{m[1]}__c0__s{m[2]}", r)]
        if f:
            return float(f[0].mean()), None
    if m := re.fullmatch(rf"rt\.(rt_.+)\.{J}\.(T\d)\.t([\d.]+)\.(ok_true|ok_cond|real_ok)", k):
        s, r = src(p, "syn_" + m[1]), src(p, "real_validation")
        if s is not None and m[2] in s:
            i = np.isclose(s["t0"], float(m[4])) & (TIER[p].reindex(s["true_class"]).to_numpy() == m[3])
            v = {"ok_true": s[m[2]] == s["true_class"], "ok_cond": s[m[2]] == s["class_id"],
                 "real_ok": r[m[2]][s["val_row"]] == s["true_class"]}[m[5]]
            return v[i].mean(), None
    if m := re.fullmatch(r"filt\.bank_diffusion_s0__hard_top1_d1\.species_zero_used", k):
        s = src(p, "syn_bank_diffusion_s0")
        ok, _ = per_species(s["class_id"], s["effv2s_s1"] == s["class_id"], len(TIER[p]))
        return int((ok[tier_mask(p, "T4")] == 0).sum()), None
    if m := re.fullmatch(r"spg\.(sipr|rsipr)_vs_gain\.rho", k):
        f = rec_f1("validation")
        mean = lambda pat: np.mean([v for r, v in f.items() if re.fullmatch(pat, r)], 0)
        gain = mean(r"G2__gen_soft_d0\.25__c\d__s\d") - mean(r"G2__specaug__c0__s\d")
        x = [identity(p, f"syn_bank_diffusion_s{c}", "effv2s_s0") for c in range(3)]
        sipr, acc = np.mean([np.divide(a[0], a[1], out=np.zeros_like(a[0]), where=a[1] > 0) for a in x], 0), x[0][2]
        i = tier_mask(p, "T4") & ((acc > 0) if m[1] == "rsipr" else True)
        v = sipr[i] / acc[i] if m[1] == "rsipr" else sipr[i]
        return pd.Series(v).rank().corr(pd.Series(gain[i]).rank()), None
    return None


def agrees(printed, v, tol):
    if isinstance(v, str) or not re.fullmatch(r"[+-]?[\d.,]+(e[+-]?\d+)?", printed):
        return str(v) == printed
    x = float(printed.replace(",", ""))
    if tol == "rel":                                    # p values from a refit: same to within 5%, or both tiny
        return abs(v - x) <= 0.05 * max(v, x) + 1e-3 * (x > 0.01)
    if tol == "p":                                      # Monte-Carlo p, other random stream
        return abs(v - x) <= max(0.1 * max(x, v), 0.003)
    unit = 10.0 ** -(len(printed.split("e")[0].split(".")[1]) if "." in printed else 0)
    return abs(v - x) <= (tol or 0) + 0.5001 * unit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gee", action="store_true")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    bad = 0
    h = hashlib.sha256(open("prereg/PREREGISTRATION.md", "rb").read()).hexdigest()
    print(f"[1] preregistration hash {'matches' if h == PREREG else 'DOES NOT MATCH'} the one cited in the letter")
    bad += h != PREREG

    r = subprocess.run([sys.executable, "-m", "spl.report"], capture_output=True, text=True)
    now = json.load(open("paper/v2/numbers.json"))["numbers"] if r.returncode == 0 else {}
    skip = [k for k in EXP if k.startswith("v1.")]
    wrong = [k for k, e in EXP.items() if k not in skip and now.get(k) != e["value"]]
    print(f"[2] report rebuilt from results/: {len(EXP) - len(skip) - len(wrong)} of {len(EXP)} printed numbers identical, "
          f"{len(wrong)} different, {len(skip)} about the withdrawn first version (not shipped)")
    for k in wrong[:20]:
        print("    DIFFERENT", k, EXP[k]["value"], now.get(k))
    bad += len(wrong) + (r.returncode != 0)
    if r.returncode:
        print(r.stderr[-1500:])

    done, traced = 0, {}
    for k, e in sorted(EXP.items()):
        x = recompute(k, a.gee)
        if x is None:
            traced.setdefault(k.split(".")[1] if k.startswith("h.") else k.split(".")[0], []).append(k)
            continue
        done += 1
        if not agrees(e["value"], *x):
            bad += 1
            print(f"    MISMATCH {k}: printed {e['value']}, recomputed {x[0]}  ({', '.join(e['in'])})")
    print(f"[3] recomputed independently from predictions: {done} numbers")
    print(f"    traced to result files only: {sum(map(len, traced.values()))} "
          f"({', '.join(f'{g} {len(v)}' for g, v in sorted(traced.items()))})")
    print("ALL CHECKS PASSED" if not bad else f"{bad} PROBLEM(S)")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
