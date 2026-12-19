"""
Distributional distances between real and generated feature sets.

Two estimators with very different small-sample behaviour, which is exactly what M5 tests:

  Frechet (FAD)  fits a full DxD covariance to each set. With D=1280 and n=12 the sample
                 covariance has rank <= 11, so the estimate is severely rank-deficient and
                 the distance is dominated by estimation error rather than by any real
                 difference between the distributions.

  MMD^2          a kernel two-sample statistic with an UNBIASED estimator: its expectation
                 is zero when both samples come from the same distribution, at any n. No
                 covariance is estimated, so it degrades gracefully as n shrinks.

NOTE ON A KNOWN FAILURE MODE: embeddings must NOT be L2-normalised before the Frechet
distance. Projecting onto the unit sphere shrinks both the mean gap and the covariance
traces, deflating the value and making it incomparable with any published FAD.
"""
from typing import Optional

import numpy as np


def frechet_distance(x: np.ndarray, y: np.ndarray, eps: float = 1e-6,
                     shrinkage: float = 0.0) -> float:
    """
    Frechet distance between Gaussians fitted to two feature sets.

    Args:
        x, y: (n_samples, n_features)
        shrinkage: optional ridge on the covariance diagonal, in [0, 1]. Regularisation
            that keeps the matrix invertible when n < n_features. 0 gives the standard,
            unregularised estimator.
    """
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    n1, n2 = x.shape[0], y.shape[0]
    d = x.shape[1]
    diff = x.mean(axis=0) - y.mean(axis=0)

    if shrinkage <= 0 and d > min(n1, n2):
        # Sample covariances are rank-deficient here, so work in the low-rank subspace.
        # The nonzero eigenvalues of S1@S2 equal those of M@M.T with M = xc@yc.T, which is
        # only (n1 x n2). Exact, and avoids a sqrtm on a (d x d) matrix.
        m = xc @ yc.T
        lam = np.linalg.eigvalsh(m @ m.T / ((n1 - 1) * (n2 - 1)))
        tr_covmean = float(np.sqrt(np.clip(lam, 0.0, None)).sum())
        tr1 = float((xc * xc).sum() / (n1 - 1))
        tr2 = float((yc * yc).sum() / (n2 - 1))
        return float(diff @ diff + tr1 + tr2 - 2 * tr_covmean)

    sigma1 = xc.T @ xc / (n1 - 1)
    sigma2 = yc.T @ yc / (n2 - 1)
    if shrinkage > 0:
        sigma1 = (1 - shrinkage) * sigma1 + shrinkage * np.trace(sigma1) / d * np.eye(d)
        sigma2 = (1 - shrinkage) * sigma2 + shrinkage * np.trace(sigma2) / d * np.eye(d)

    lam = np.linalg.eigvals(sigma1 @ sigma2)
    tr_covmean = float(np.sqrt(np.clip(lam.real, 0.0, None)).sum())
    return float(diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean)


def _sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise squared Euclidean distances, clipped at zero against round-off."""
    return np.maximum(
        (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T, 0.0
    )


def median_bandwidth(x: np.ndarray, y: np.ndarray, seed: int = 0,
                     max_points: int = 500) -> float:
    """
    Median heuristic for the RBF bandwidth, computed on the pooled sample.

    Subsampled above `max_points` because the pairwise matrix is O(n^2) and the median is
    stable well before the full set is needed.
    """
    pooled = np.vstack([x, y])
    if pooled.shape[0] > max_points:
        idx = np.random.default_rng(seed).choice(pooled.shape[0], max_points, replace=False)
        pooled = pooled[idx]
    d2 = _sq_dists(pooled, pooled)
    med = np.median(d2[np.triu_indices_from(d2, k=1)])
    return float(np.sqrt(med / 2.0)) if med > 0 else 1.0


def mmd2_unbiased(x: np.ndarray, y: np.ndarray, bandwidth: Optional[float] = None,
                  seed: int = 0) -> float:
    """
    Unbiased MMD^2 with an RBF kernel.

    Diagonal terms are excluded from the within-sample sums, which is what makes the
    estimator unbiased: its expectation is exactly zero when x and y are drawn from the
    same distribution, regardless of sample size. The value can therefore go slightly
    negative on finite samples — that is correct behaviour, not a bug.
    """
    m, n = x.shape[0], y.shape[0]
    if m < 2 or n < 2:
        raise ValueError("unbiased MMD requires at least 2 samples per set")

    sigma = bandwidth if bandwidth is not None else median_bandwidth(x, y, seed=seed)
    gamma = 1.0 / (2.0 * sigma**2)

    kxx = np.exp(-gamma * _sq_dists(x, x))
    kyy = np.exp(-gamma * _sq_dists(y, y))
    kxy = np.exp(-gamma * _sq_dists(x, y))

    np.fill_diagonal(kxx, 0.0)
    np.fill_diagonal(kyy, 0.0)

    return float(kxx.sum() / (m * (m - 1)) + kyy.sum() / (n * (n - 1)) - 2 * kxy.mean())


def fit_projector(reference: np.ndarray, n_components: int, seed: int = 0):
    """
    Fit a PCA basis ONCE on a common reference and return its transform.

    Reducing dimensionality below n is the standard remedy for the rank-deficient
    covariance that breaks Frechet at small n. The basis must be shared across every
    comparison: fitting per comparison would place each pair in its own coordinate system
    and make the resulting distances incomparable across species.
    """
    from sklearn.decomposition import PCA

    pca = PCA(n_components=n_components, random_state=seed).fit(reference)
    return pca.transform


def pca_reduce(reference: np.ndarray, sets: list, n_components: int,
               seed: int = 0) -> list:
    """Convenience wrapper around `fit_projector` for one-off use."""
    transform = fit_projector(reference, n_components, seed)
    return [transform(s) for s in sets]
