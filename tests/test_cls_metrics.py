import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from spl.eval.cls_metrics import per_class_f1, recording_level, tier_f1


def test_per_class_f1_matches_sklearn_with_explicit_labels():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 30, 2000), rng.integers(0, 30, 2000)
    ours = per_class_f1(y, p, 30)
    ref = f1_score(y, p, labels=np.arange(30), average=None, zero_division=0)
    assert np.allclose(ours, ref)


def test_tier_f1_ignores_other_tiers_predictions():
    """v1 bug: macro-F1 on a tier subset averaged in zero-F1 labels predicted from other tiers."""
    y = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    p = np.array([0, 2, 1, 3, 2, 2, 3, 3])          # tier A = {0,1}; errors predict tier-B classes
    tiers = pd.Series(["A", "A", "B", "B"], index=[0, 1, 2, 3])
    t = tier_f1(per_class_f1(y, p, 4), tiers)
    mask = np.isin(y, [0, 1])
    v1_style = f1_score(y[mask], p[mask], average="macro", zero_division=0)  # includes labels 2,3
    assert t["A"] == np.mean(per_class_f1(y, p, 4)[[0, 1]])
    assert t["A"] > v1_style


def test_recording_level_averages_probabilities():
    logits = np.log(np.array([[0.9, 0.1], [0.2, 0.8], [0.3, 0.7], [0.6, 0.4]]))
    rec = np.array([5, 5, 7, 7]); y = np.array([0, 0, 1, 1])
    r, y_r, p_r = recording_level(logits, rec, y)
    assert list(r) == [5, 7] and list(y_r) == [0, 1]
    assert np.allclose(p_r[0], [0.55, 0.45]) and np.allclose(p_r[1], [0.45, 0.55])
