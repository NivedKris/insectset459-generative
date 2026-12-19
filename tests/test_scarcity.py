import numpy as np

from spl.eval.scarcity import paired_test, rsipr


def _draw(rng, p, S=3, k=40, n=50):
    ok = rng.binomial(n, p, (S, k)).astype(float)
    return ok, np.full((S, k), float(n))


def test_null_not_reduced():
    rng = np.random.default_rng(1)
    acc = rng.uniform(0.3, 0.9, 40)
    hits = 0
    for r in range(20):
        a, b = _draw(rng, 0.5 * acc), _draw(rng, 0.5 * acc)
        hits += paired_test(a, b, acc, np.random.default_rng(r))["reduced"]
    assert hits <= 3                                   # ≈ 2.5% one-sided false positives


def test_reduction_detected():
    rng = np.random.default_rng(2)
    acc = rng.uniform(0.3, 0.9, 40)
    a, b = _draw(rng, 0.3 * acc), _draw(rng, 0.6 * acc)
    r = paired_test(a, b, acc, np.random.default_rng(0))
    assert r["reduced"] and abs(r["diff"] - (-0.3)) < 0.05


def test_rsipr_species_weighted():
    acc = np.array([0.5, 1.0])
    ok, n = np.array([[25.0, 50.0]]), np.array([[50.0, 50.0]])
    assert abs(rsipr(ok, n, acc) - 1.0) < 1e-12
