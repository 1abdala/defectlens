"""Metric calculation and threshold selection on tiny hand-checked examples."""

import numpy as np
import pytest
import torch

from defectlens.eval.metrics import image_metrics, pixel_auroc
from defectlens.eval.threshold import select_threshold
from defectlens.models.resnet_classifier import class_weights


def test_image_metrics_by_hand() -> None:
    y = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([0.1, 0.4, 0.7, 0.35, 0.8, 0.9])
    m = image_metrics(y, s, threshold=0.5)
    # predictions: 0 0 1 | 0 1 1  -> tn=2 fp=1 fn=1 tp=2
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (2, 1, 1, 2)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["accuracy"] == pytest.approx(4 / 6)
    # AUROC: 9 (defect, good) pairs; defect scored higher in 7 of them
    # 0.35 beats 0.1 only; 0.8 and 0.9 beat all three goods -> 1 + 3 + 3 = 7
    assert m["auroc"] == pytest.approx(7 / 9)


def test_auroc_ignores_threshold() -> None:
    y = np.array([0, 1, 0, 1])
    s = np.array([0.1, 0.2, 0.3, 0.4])
    assert image_metrics(y, s, 0.0)["auroc"] == image_metrics(y, s, 1.0)["auroc"]


def test_pixel_auroc_perfect_and_random() -> None:
    masks = np.zeros((2, 4, 4), np.uint8)
    masks[0, :2, :2] = 1
    assert pixel_auroc(masks, masks.astype(float)) == pytest.approx(1.0)
    assert pixel_auroc(masks, np.ones_like(masks, dtype=float)) == pytest.approx(0.5)


def test_threshold_f1_picks_separating_value() -> None:
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.6, 0.9])
    t = select_threshold(y, s, "f1")
    assert t == pytest.approx(0.6)
    assert image_metrics(y, s, t)["f1"] == pytest.approx(1.0)


def test_threshold_f1_tie_prefers_lower_threshold() -> None:
    # t=0.1 -> tp2 fp2 fn0 (F1 2/3); t=0.2 -> 2/5; t=0.3 -> 1/2; t=0.9 -> tp1 fn1 (F1 2/3)
    # 0.1 and 0.9 tie on F1; the lower one catches every defect, so it must win.
    y = np.array([1, 0, 0, 1])
    s = np.array([0.1, 0.2, 0.3, 0.9])
    assert select_threshold(y, s, "f1") == pytest.approx(0.1)


def test_threshold_recall_mode() -> None:
    y = np.array([0, 0, 1, 1, 1, 1])
    s = np.array([0.1, 0.5, 0.2, 0.6, 0.7, 0.8])
    assert select_threshold(y, s, "recall", min_recall=1.0) == pytest.approx(0.2)
    assert select_threshold(y, s, "recall", min_recall=0.75) == pytest.approx(0.6)


def test_threshold_needs_both_classes() -> None:
    with pytest.raises(ValueError):
        select_threshold(np.array([1, 1]), np.array([0.2, 0.3]))


def test_class_weights_balance_the_loss() -> None:
    w = class_weights([0] * 9 + [1])
    assert torch.allclose(w, torch.tensor([10 / 18, 10 / 2]))
    # total weight per class is equal: 9 * w0 == 1 * w1
    assert 9 * w[0].item() == pytest.approx(w[1].item())
