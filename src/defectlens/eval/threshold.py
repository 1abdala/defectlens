"""Decision-threshold selection on validation data."""

from __future__ import annotations

import numpy as np


def select_threshold(
    y_true: np.ndarray, scores: np.ndarray, method: str = "f1", min_recall: float = 0.95
) -> float:
    """Choose the score threshold from **validation** labels and scores.

    Candidate thresholds are the observed scores (predict defective when ``score >= t``).

    Args:
        y_true: 0/1 validation labels.
        scores: Validation scores (higher = more likely defective).
        method: ``"f1"`` maximises F1; ``"recall"`` takes the highest threshold whose recall is
            at least ``min_recall`` (fewest false alarms while missing at most 5% of defects).
        min_recall: Target recall for ``method="recall"``.

    Returns:
        The chosen threshold. Ties are broken towards the *lower* threshold, i.e. towards
        catching more defects, because in quality control a missed defect usually costs more
        than a false alarm.
    """
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    if y.sum() == 0 or y.sum() == len(y):
        raise ValueError("validation set needs both good and defective images")
    candidates = np.unique(s)  # ascending
    preds = s[None, :] >= candidates[:, None]  # (T, N)
    tp = (preds & (y == 1)).sum(1)
    fp = (preds & (y == 0)).sum(1)
    fn = ((~preds) & (y == 1)).sum(1)
    if method == "f1":
        f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
        return float(candidates[int(np.argmax(f1))])  # argmax -> first (lowest) on ties
    if method == "recall":
        recall = tp / (tp + fn)
        ok = np.where(recall >= min_recall)[0]
        return float(candidates[ok[-1]])  # recall is non-increasing in t; index 0 always ok
    raise ValueError(f"unknown threshold method: {method}")
