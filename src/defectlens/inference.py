"""Single-image inference for both approaches (shared by evaluation, localisation and the API).

Both inspectors take a raw RGB ``uint8`` image, so the measured latency includes the same
preprocessing a production system would run (resize + normalise), not just the network.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from defectlens.data.transforms import preprocess
from defectlens.models.dinov2_knn import DinoKNNDetector, load_dinov2, upsample_heatmap
from defectlens.models.resnet_classifier import load_resnet


@dataclass
class Prediction:
    """Result for one image. ``heatmap`` is (size, size) float32 or None."""

    score: float
    label: int
    heatmap: np.ndarray | None = None
    global_score: float | None = None


class ResNetInspector:
    """Approach A: fine-tuned ResNet-18; score = softmax probability of "defective"."""

    def __init__(
        self, checkpoint: str | Path, cfg: dict[str, Any], threshold: float, device: str = "cpu"
    ) -> None:
        self.model = load_resnet(checkpoint, device)
        self.cfg, self.threshold, self.device = cfg, threshold, device

    @torch.no_grad()
    def predict(self, img: np.ndarray) -> Prediction:
        d = self.cfg["data"]
        x = preprocess(img, d["image_size"], d["mean"], d["std"])[None].to(self.device)
        score = float(F.softmax(self.model(x), dim=1)[0, 1])
        return Prediction(score, int(score >= self.threshold))


class DinoInspector:
    """Approach B: DINOv2 + k-NN memory bank; score = max patch distance, plus a heatmap."""

    def __init__(
        self,
        bank_path: str | Path,
        cfg: dict[str, Any],
        device: str = "cpu",
        model: torch.nn.Module | None = None,
    ) -> None:
        d, b = cfg["data"], cfg["dinov2"]
        model = model or load_dinov2(b["model_name"], d["image_size"], device)
        self.detector = DinoKNNDetector(model, device=device)
        state = self.detector.load(bank_path)
        self.threshold = float(state["threshold"])
        self.threshold_global = float(state["threshold_global"])
        self.cfg, self.device = cfg, device

    @torch.no_grad()
    def predict(self, img: np.ndarray, with_heatmap: bool = True) -> Prediction:
        d = self.cfg["data"]
        x = preprocess(img, d["image_size"], d["mean"], d["std"])[None]
        out = self.detector.score(x)
        score = float(out["image"][0])
        hm = None
        if with_heatmap:
            hm = upsample_heatmap(
                out["patch_map"][0].numpy(), d["image_size"], self.cfg["localisation"]["blur_sigma"]
            )
        return Prediction(score, int(score >= self.threshold), hm, float(out["global"][0]))
