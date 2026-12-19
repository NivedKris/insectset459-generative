"""
Classification metrics with explicit label sets (fixes v1's per-tier F1 bug, CODE_AUDIT 3.6).

per_class_f1(y, p, K)          F1 for every class 0..K-1 (0 when a class has no support and no predictions)
tier_f1(per_class, tiers)      mean of per-class F1 over each tier's OWN classes
recording_level(logits, rec)   average chunk softmax within each recording → one prediction per recording
"""
import numpy as np
import pandas as pd


def per_class_f1(y: np.ndarray, pred: np.ndarray, num_classes: int) -> np.ndarray:
    tp = np.bincount(y[pred == y], minlength=num_classes).astype(float)
    n_true = np.bincount(y, minlength=num_classes).astype(float)
    n_pred = np.bincount(pred, minlength=num_classes).astype(float)
    denom = n_true + n_pred
    return np.divide(2 * tp, denom, out=np.zeros(num_classes), where=denom > 0)


def tier_f1(per_class: np.ndarray, tier_of_class: pd.Series, present: np.ndarray | None = None) -> dict:
    """present: boolean mask of classes with support in this split (default: all)."""
    out = {}
    mask = np.ones(len(per_class), bool) if present is None else present
    for t in sorted(tier_of_class.unique()):
        cls = np.array(tier_of_class.index[tier_of_class == t])
        cls = cls[mask[cls]]
        out[t] = float(per_class[cls].mean()) if len(cls) else float("nan")
    return out


def softmax(z: np.ndarray) -> np.ndarray:
    z = z.astype(np.float64)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def recording_level(logits: np.ndarray, rec: np.ndarray, y: np.ndarray):
    """→ (rec_ids, y_rec, prob_rec). Requires each recording to have one label."""
    p = softmax(logits)
    df = pd.DataFrame({"rec": rec, "y": y})
    order = np.argsort(rec, kind="stable")
    rec_s, idx_start = np.unique(rec[order], return_index=True)
    sums = np.add.reduceat(p[order], idx_start, axis=0)
    counts = np.diff(np.append(idx_start, len(order)))[:, None]
    y_rec = df.groupby("rec")["y"].agg(lambda s: s.iloc[0]).loc[rec_s].to_numpy()
    assert (df.groupby("rec")["y"].nunique() == 1).all(), "recording with mixed labels"
    return rec_s, y_rec, sums / counts


def summary(logits: np.ndarray, y: np.ndarray, rec: np.ndarray, tier_of_class: pd.Series,
            num_classes: int | None = None) -> dict:
    num_classes = num_classes or logits.shape[1]
    pred = logits.argmax(1)
    pc = per_class_f1(y, pred, num_classes)
    present = np.bincount(y, minlength=num_classes) > 0
    _, y_r, p_r = recording_level(logits, rec, y)
    pc_r = per_class_f1(y_r, p_r.argmax(1), num_classes)
    return {
        "chunk_acc": float((pred == y).mean()),
        "chunk_macro_f1": float(pc[present].mean()),
        "rec_acc": float((p_r.argmax(1) == y_r).mean()),
        "rec_macro_f1": float(pc_r[present].mean()),
        "chunk_tier_f1": tier_f1(pc, tier_of_class, present),
        "rec_tier_f1": tier_f1(pc_r, tier_of_class, present),
    }
