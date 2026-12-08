"""Grad-CAM (Selvaraju et al., 2017) for the ResNet-18 classifier.

Grad-CAM asks: which regions of the last convolutional feature map most increased the
"defective" logit? It takes the gradient of that logit w.r.t. each of the 512 channels of
``layer4`` (a 7×7 map at 224 px input), averages the gradient over space to get one weight per
channel, forms the weighted sum of the channel maps, and keeps only positive evidence (ReLU).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class GradCAM:
    """Grad-CAM on ``target_layer`` (default: ``model.layer4``) for class ``target_class``."""

    def __init__(
        self, model: nn.Module, target_layer: nn.Module | None = None, target_class: int = 1
    ) -> None:
        self.model = model.eval()
        self.target_class = target_class
        layer = target_layer if target_layer is not None else model.layer4
        self._acts: torch.Tensor | None = None
        self._grads: torch.Tensor | None = None
        layer.register_forward_hook(self._save_acts)
        layer.register_full_backward_hook(self._save_grads)

    def _save_acts(self, _m: nn.Module, _i: tuple, out: torch.Tensor) -> None:
        self._acts = out.detach()

    def _save_grads(self, _m: nn.Module, _gi: tuple, go: tuple) -> None:
        self._grads = go[0].detach()

    def __call__(self, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(cams, probs)``: raw (unnormalised) CAMs upsampled to the input size,
        shape (B, H, W), and the defect probabilities (B,)."""
        x = x.clone().requires_grad_(True)  # hooks need a graph even if the model is frozen
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        logits[:, self.target_class].sum().backward()
        weights = self._grads.mean(dim=(2, 3), keepdim=True)  # (B, C, 1, 1)
        cam = F.relu((weights * self._acts).sum(dim=1, keepdim=True))  # (B, 1, h, w)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        probs = F.softmax(logits.detach(), dim=1)[:, self.target_class]
        return cam[:, 0].cpu().numpy(), probs.cpu().numpy()
