"""Grad-CAM shape and sanity tests (random-weight ResNet-18, no download)."""

import numpy as np
import torch

from defectlens.models.gradcam import GradCAM
from defectlens.models.resnet_classifier import build_resnet18


def test_gradcam_shapes_and_nonnegative() -> None:
    torch.manual_seed(0)
    cam, probs = GradCAM(build_resnet18(pretrained=False))(torch.randn(2, 3, 64, 64))
    assert cam.shape == (2, 64, 64)
    assert probs.shape == (2,) and np.all((probs >= 0) & (probs <= 1))
    assert np.all(cam >= 0)


def test_gradcam_does_not_change_weights() -> None:
    model = build_resnet18(pretrained=False)
    before = [p.clone() for p in model.parameters()]
    GradCAM(model)(torch.randn(1, 3, 64, 64))
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))
