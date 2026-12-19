import numpy as np
import torch

from spl.data.dataset import Normaliser
from spl.eval.disc_auc import cv_auc


def _data(shift, rng, n=600, d=16, k=20):
    y = rng.integers(0, k, n)
    centers = rng.normal(0, 3, (k, d))
    a = centers[y] + rng.normal(0, 1, (n, d))
    yb = rng.integers(0, k, n)
    b = centers[yb] + rng.normal(0, 1, (n, d)) + shift
    return a, y, b, yb


def test_disc_auc_null_is_half():
    rng = np.random.default_rng(0)
    r = cv_auc(*_data(0.0, rng), rng)
    assert abs(r["auc"] - 0.5) < 0.06, r


def test_disc_auc_detects_shift_across_species():
    rng = np.random.default_rng(1)
    r = cv_auc(*_data(0.8, rng), rng)
    # Bayes-optimal linear AUC: shift norm 0.8*4 = 3.2 against per-direction sd sqrt(3^2 + 1)
    from scipy.stats import norm
    theory = norm.cdf(3.2 / np.sqrt(10) / np.sqrt(2))
    assert abs(r["auc"] - theory) < 0.05, (r, theory)


def test_chunk_norm_idempotent():
    x = torch.randn(4, 1, 128, 235) * 3 + 2
    n = Normaliser("chunk")
    once = n(x)
    assert torch.allclose(n(once), once, atol=1e-4)
