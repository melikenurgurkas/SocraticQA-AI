from __future__ import annotations

import numpy as np


def prf(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    n = len(y_true)
    return {
        "n": int(n),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / n if n else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
    }


def tune_threshold(y_true, p_pos, min_recall: float = 0.85) -> dict:
    """Recall >= min_recall koşulunu sağlayan en yüksek precision'lı eşiği seçer.

    Koşul sağlanamıyorsa recall'u en yüksek (eşitlikte F1'i en iyi) eşik seçilir.
    """
    y_true = np.asarray(y_true)
    p_pos = np.asarray(p_pos)
    best = None
    fallback = None
    for thr in np.linspace(0.02, 0.98, 97):
        m = prf(y_true, (p_pos >= thr).astype(int))
        if m["recall"] >= min_recall:
            key = (m["precision"], thr)
            if best is None or key > best[0]:
                best = (key, thr, m)
        fkey = (m["recall"], m["f1"])
        if fallback is None or fkey > fallback[0]:
            fallback = (fkey, thr, m)
    if best is not None:
        _, thr, m = best
        return {"threshold": float(thr), "met_min_recall": True, "val_metrics": m}
    _, thr, m = fallback
    return {"threshold": float(thr), "met_min_recall": False, "val_metrics": m}
