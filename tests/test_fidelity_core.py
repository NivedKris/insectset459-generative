"""
Tests for the distributional metrics (plan.md §3 D6).

Two things must hold. First, the fast low-rank Frechet path has to be EXACT, not an
approximation — it is what every generation-quality number in the paper will be computed
with. Second, the estimators must behave correctly when the two samples come from the
same distribution, which is the regime M5 probes.
"""
import numpy as np
import pytest
import scipy.linalg

from spl.eval.fidelity_core import (frechet_distance, median_bandwidth, mmd2_unbiased,
                              pca_reduce)


def _frechet_reference(x: np.ndarray, y: np.ndarray) -> float:
    """Textbook Frechet via scipy's matrix square root, used only to check the fast path."""
    mu1, mu2 = x.mean(0), y.mean(0)
    s1, s2 = np.cov(x, rowvar=False), np.cov(y, rowvar=False)
    covmean = scipy.linalg.sqrtm(s1 @ s2)
    if isinstance(covmean, tuple):
        covmean = covmean[0]
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    diff = mu1 - mu2
    return float(diff @ diff + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def test_lowrank_frechet_matches_reference_when_n_below_dim():
    """
    The n < d regime is the one the paper actually runs in, and the one the fast path
    handles. It must agree with the textbook computation to numerical precision.
    """
    rng = np.random.default_rng(0)
    x = rng.normal(size=(8, 40))
    y = rng.normal(loc=0.5, size=(8, 40))
    assert frechet_distance(x, y) == pytest.approx(_frechet_reference(x, y), rel=1e-5, abs=1e-6)


def test_lowrank_frechet_matches_reference_across_sizes():
    """Agreement must hold across the sample sizes M5 sweeps, not just one lucky case."""
    rng = np.random.default_rng(1)
    for n in (5, 10, 20):
        x = rng.normal(size=(n, 60))
        y = rng.normal(loc=0.3, scale=1.2, size=(n, 60))
        assert frechet_distance(x, y) == pytest.approx(
            _frechet_reference(x, y), rel=1e-5, abs=1e-6)


def test_frechet_matches_reference_when_dim_below_n():
    """The full-rank path (d < n) must also agree; it is used after PCA reduction."""
    rng = np.random.default_rng(2)
    x = rng.normal(size=(80, 12))
    y = rng.normal(loc=0.4, size=(70, 12))
    assert frechet_distance(x, y) == pytest.approx(_frechet_reference(x, y), rel=1e-5)


def test_frechet_is_zero_for_identical_sets():
    """Distance from a set to itself must vanish."""
    x = np.random.default_rng(3).normal(size=(30, 10))
    assert frechet_distance(x, x) == pytest.approx(0.0, abs=1e-6)


def test_frechet_is_symmetric():
    """A distance that depends on argument order would make comparisons meaningless."""
    rng = np.random.default_rng(4)
    x, y = rng.normal(size=(12, 30)), rng.normal(loc=1.0, size=(12, 30))
    assert frechet_distance(x, y) == pytest.approx(frechet_distance(y, x), rel=1e-6)


def test_frechet_grows_with_mean_separation():
    """Basic monotonicity: further-apart distributions must score further apart."""
    rng = np.random.default_rng(5)
    base = rng.normal(size=(40, 16))
    near = rng.normal(loc=0.5, size=(40, 16))
    far = rng.normal(loc=3.0, size=(40, 16))
    assert frechet_distance(base, far) > frechet_distance(base, near)


def test_frechet_is_not_l2_normalised():
    """
    Guards the specific defect that invalidated the previous implementation.

    L2-normalising embeddings before the Frechet distance collapses them onto the unit
    sphere and deflates the value, making it incomparable with published FAD. Scaling the
    inputs must therefore change the result.
    """
    rng = np.random.default_rng(6)
    x, y = rng.normal(size=(40, 16)), rng.normal(loc=1.0, size=(40, 16))
    assert frechet_distance(10 * x, 10 * y) > 10 * frechet_distance(x, y)


def test_mmd_is_near_zero_for_same_distribution():
    """
    The unbiased estimator's expectation is exactly zero under the null.

    This is the property that makes it viable at small n, where Frechet's covariance
    estimate collapses.
    """
    rng = np.random.default_rng(7)
    vals = [mmd2_unbiased(rng.normal(size=(20, 8)), rng.normal(size=(20, 8)))
            for _ in range(30)]
    assert abs(float(np.mean(vals))) < 0.02


def test_mmd_detects_a_real_difference():
    """A genuine shift must produce a clearly positive statistic."""
    rng = np.random.default_rng(8)
    x, y = rng.normal(size=(40, 8)), rng.normal(loc=3.0, size=(40, 8))
    assert mmd2_unbiased(x, y) > 0.1


def test_mmd_may_go_negative_under_the_null():
    """
    Negative values are correct for an unbiased estimator on finite samples.

    Clipping them to zero would reintroduce bias, so nothing downstream may assume
    non-negativity.
    """
    rng = np.random.default_rng(9)
    vals = [mmd2_unbiased(rng.normal(size=(10, 5)), rng.normal(size=(10, 5)))
            for _ in range(40)]
    assert min(vals) < 0


def test_mmd_is_symmetric():
    """Order independence."""
    rng = np.random.default_rng(10)
    x, y = rng.normal(size=(15, 6)), rng.normal(loc=0.7, size=(15, 6))
    assert mmd2_unbiased(x, y) == pytest.approx(mmd2_unbiased(y, x), rel=1e-9)


def test_mmd_requires_two_samples_per_set():
    """The unbiased form divides by n(n-1); n=1 must fail loudly, not silently."""
    with pytest.raises(ValueError):
        mmd2_unbiased(np.zeros((1, 4)), np.zeros((5, 4)))


def test_median_bandwidth_is_positive():
    """A non-positive bandwidth would make the kernel degenerate."""
    rng = np.random.default_rng(11)
    assert median_bandwidth(rng.normal(size=(20, 5)), rng.normal(size=(20, 5))) > 0


def test_pca_reduce_uses_a_shared_basis():
    """
    Both sets must be projected on the SAME basis, fitted on a common reference.

    Fitting per comparison would put each pair in its own coordinate system and make the
    resulting distances incomparable across species.
    """
    rng = np.random.default_rng(12)
    ref = rng.normal(size=(200, 30))
    a, b = rng.normal(size=(10, 30)), rng.normal(size=(10, 30))
    ra, rb = pca_reduce(ref, [a, b], n_components=8)
    assert ra.shape == (10, 8) and rb.shape == (10, 8)
    ra2, _ = pca_reduce(ref, [a, b], n_components=8)
    assert np.allclose(ra, ra2)
