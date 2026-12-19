import numpy as np

from spl.eval.fidelity import prdc
from spl.eval.stats import compare, hier_boot, holm, tost


def test_hier_boot_wider_when_caches_disagree():
    rng = np.random.default_rng(0)
    same = {c: rng.normal(0.01, 0.005, 10) for c in range(3)}
    diff = {c: rng.normal(0.01 + 0.02 * c, 0.005, 10) for c in range(3)}
    w = lambda d: np.subtract(*np.quantile(hier_boot(d, 4000), [0.975, 0.025]))
    assert w(diff) > 2 * w(same)


def test_compare_pairs_by_seed_and_detects_effect():
    a = {c: {s: 0.52 + 0.001 * s for s in range(10)} for c in range(3)}
    b = {"-": {s: 0.50 + 0.001 * s for s in range(10)}}
    r = compare(a, b, margin=0.01)
    assert abs(r["mean_diff"] - 0.02) < 1e-9 and r["p"] < 0.01 and not r["tost"]["equivalent"]


def test_tost_equivalence_when_tiny_difference():
    rng = np.random.default_rng(1)
    d = {c: rng.normal(0.0, 0.002, 20) for c in range(3)}
    assert tost(d, 0.01)["equivalent"]


def test_holm_monotone_and_bounded():
    h = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h["a"] == 0.03 and h["c"] == 0.06 and h["b"] == 0.06


def test_prdc_identical_vs_disjoint():
    rng = np.random.default_rng(0)
    r = rng.normal(size=(500, 16)).astype(np.float32)
    same = prdc(r, r.copy())
    far = prdc(r, r + 50)
    assert same["precision"] > 0.99 and same["recall"] > 0.99 and same["coverage"] > 0.99
    assert far["precision"] == 0 and far["coverage"] == 0


def test_compare_pairs_by_cache_when_both_are_generative():
    from spl.eval.stats import compare
    a = {0: {0: 1.0, 1: 2.0}, 1: {0: 5.0, 1: 6.0}}
    b = {0: {0: 0.5, 1: 1.5}, 1: {0: 4.5, 1: 5.5}}          # a − b = 0.5 for every (cache, seed)
    r = compare(a, b)
    assert abs(r["mean_diff"] - 0.5) < 1e-12 and r["n_pairs"] == 4
    assert max(abs(x - 0.5) for x in r["ci95"]) < 1e-12
