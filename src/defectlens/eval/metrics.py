"""Image-level and pixel-level metrics.

Convention everywhere: label 1 = defective (the "positive" class), and a *higher* score means
"more likely defective". An image is predicted defective when ``score >= threshold``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score


def image_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    """AUROC (threshold-free) plus thresholded precision, recall, F1, accuracy and confusion.

    Args:
        y_true: 0/1 labels, shape (N,).
        scores: Anomaly/defect scores, shape (N,).
        threshold: Decision threshold (chosen on validation data, never on test data).

    Returns:
        Dict with ``auroc, precision, recall, f1, accuracy, tn, fp, fn, tp, threshold, n``.
    """
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    auroc = roc_auc_score(y_true, scores) if len(np.unique(y_true)) == 2 else float("nan")
    return {
        "auroc": float(auroc),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float((tp + tn) / len(y_true)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": float(threshold),
        "n": len(y_true),
    }


def bootstrap_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
    keys: tuple[str, ...] = ("auroc", "precision", "recall", "f1"),
) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap confidence intervals for test metrics.

    Test images are resampled with replacement **within each class** (stratified), so every
    resample keeps the original number of good and defective images and AUROC is always
    defined. The threshold stays fixed (it was chosen on validation data), so the intervals
    describe uncertainty from the *small test sample* only, not from threshold choice or
    training randomness.

    Returns:
        ``{metric: (lower, upper)}`` for a ``1 - alpha`` interval (95% by default).
    """
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    rng = np.random.default_rng(seed)
    idx_good, idx_bad = np.where(y == 0)[0], np.where(y == 1)[0]
    stats: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = np.concatenate(
            [rng.choice(idx_good, len(idx_good)), rng.choice(idx_bad, len(idx_bad))]
        )
        m = image_metrics(y[idx], s[idx], threshold)
        for k in keys:
            stats[k].append(m[k])
    q = (100 * alpha / 2, 100 * (1 - alpha / 2))
    return {
        k: (float(np.percentile(v, q[0])), float(np.percentile(v, q[1]))) for k, v in stats.items()
    }


def pixel_auroc(masks: np.ndarray, heatmaps: np.ndarray) -> float:
    """Pixel-level AUROC over all pixels of all images (masks 0/1, heatmaps same shape)."""
    m = np.asarray(masks).reshape(-1).astype(int)
    h = np.asarray(heatmaps, dtype=float).reshape(-1)
    if len(np.unique(m)) < 2:
        return float("nan")
    return float(roc_auc_score(m, h))
