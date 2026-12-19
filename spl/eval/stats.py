"""
Statistics for downstream comparisons (WS6). No ad-hoc "deflation factors" anywhere.

Data model: a downstream score is indexed by (condition, cache, seed). Non-generative
conditions have a single dummy cache. Comparisons are PAIRED by classifier seed (same init,
same data order): d[cache, seed] = score_A[cache, seed] − score_B[seed].

hier_boot(d)       two-level bootstrap: resample caches, then seeds within each cache
                   → mean difference with percentile CI (captures cache-to-cache variance, R3)
tost(d, margin)    equivalence via the 90% hierarchical-bootstrap CI ⊂ (−margin, +margin)
holm(pvals)        Holm–Bonferroni adjusted p-values
boot_p(d)          two-sided bootstrap p-value for mean difference ≠ 0 (centred bootstrap)
"""
import numpy as np


def hier_boot(d: dict, B: int = 20_000, seed: int = 0) -> np.ndarray:
    """d: {cache_id: np.array of per-seed differences}. Returns B bootstrap means."""
    rng = np.random.default_rng(seed)
    caches = list(d)
    arrs = [np.asarray(d[c], float) for c in caches]
    out = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(caches), len(caches))
        out[b] = np.mean([arrs[k][rng.integers(0, len(arrs[k]), len(arrs[k]))].mean() for k in pick])
    return out


def point(d: dict) -> float:
    return float(np.mean([np.mean(v) for v in d.values()]))


def ci(boot: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    return float(np.quantile(boot, a)), float(np.quantile(boot, 1 - a))


def boot_p(d: dict, B: int = 20_000, seed: int = 0) -> float:
    """Two-sided p for H0: mean difference = 0 (bootstrap of the centred statistic)."""
    m = point(d)
    centred = {k: np.asarray(v) - m for k, v in d.items()}
    bs = hier_boot(centred, B, seed)
    return float(min(1.0, (np.sum(np.abs(bs) >= abs(m)) + 1) / (B + 1)))


def tost(d: dict, margin: float, B: int = 20_000, seed: int = 0) -> dict:
    bs = hier_boot(d, B, seed)
    lo, hi = ci(bs, 0.90)
    return {"mean": point(d), "ci90": [lo, hi], "margin": margin, "equivalent": bool(-margin < lo and hi < margin)}


def holm(pvals: dict) -> dict:
    keys = sorted(pvals, key=pvals.get)
    m, out, running = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


def compare(a: dict, b: dict, margin: float | None = None) -> dict:
    """a: {cache: {seed: score}}, b: {cache_or_'-': {seed: score}} (b may be non-generative).
    Pairs by seed if b has one cache (a non-generative condition), else by cache AND seed.
    Returns mean diff, 95% CI, bootstrap p, optional TOST."""
    if len(b) == 1:
        only = next(iter(b.values()))
        ref = {c: only for c in a}
    else:
        ref = b
    d = {c: np.array([sc - ref[c][s] for s, sc in seeds.items() if s in ref.get(c, {})]) for c, seeds in a.items()}
    d = {c: v for c, v in d.items() if len(v)}
    bs = hier_boot(d)
    res = {"mean_diff": point(d), "ci95": list(ci(bs)), "p": boot_p(d),
           "n_caches": len(d), "n_pairs": int(sum(len(v) for v in d.values()))}
    if margin is not None:
        res["tost"] = tost(d, margin)
    return res
