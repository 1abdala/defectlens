"""Approach B: frozen DINOv2 features + k-nearest-neighbour distance to a memory bank of
features from good images only (the idea behind PatchCore, Roth et al., CVPR 2022).

* **Patch level:** a ViT-S/14 splits a 224 px image into a 16×16 grid of 14 px patches and
  outputs one 384-d feature per patch. Every patch feature of every good training image goes into
  the patch memory bank. A test patch whose nearest "normal" patch is far away is anomalous; the
  16×16 grid of these distances is the defect heatmap, and the image score is its maximum.
* **Image level:** the CLS token (one 384-d vector per image) is compared with a second memory
  bank of CLS tokens of good images. Kept as an ablation: global features tend to miss small,
  local defects.

Nothing is trained: the backbone is frozen and "fitting" just stores features.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def load_dinov2(model_name: str, image_size: int, device: str = "cpu") -> nn.Module:
    """Create a frozen DINOv2 ViT from timm (weights from Hugging Face) for ``image_size`` input.

    timm interpolates the position embeddings from the 518 px pretraining grid to
    ``image_size / 14`` patches per side.
    """
    import timm

    model = timm.create_model(model_name, pretrained=True, img_size=image_size, num_classes=0)
    model.eval().requires_grad_(False)
    return model.to(device)


@torch.no_grad()
def extract_features(model: nn.Module, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(cls, patches)`` with shapes (B, D) and (B, h, w, D) for a batch of images."""
    tokens = model.forward_features(images)  # (B, prefix + h*w, D), final LayerNorm applied
    n_prefix = getattr(model, "num_prefix_tokens", 1)
    cls, patches = tokens[:, 0], tokens[:, n_prefix:]
    side = int(round(patches.shape[1] ** 0.5))
    if side * side != patches.shape[1]:
        raise ValueError(f"expected a square patch grid, got {patches.shape[1]} patches")
    return cls, patches.reshape(patches.shape[0], side, side, -1)


def knn_distance(
    queries: torch.Tensor, bank: torch.Tensor, k: int = 1, chunk: int = 4096
) -> torch.Tensor:
    """Mean Euclidean distance from each query (Q, D) to its ``k`` nearest rows of ``bank``.

    Computed in chunks over the bank so memory stays bounded (Q × chunk distances at a time).
    """
    if bank.ndim != 2 or queries.ndim != 2 or bank.shape[1] != queries.shape[1]:
        raise ValueError("queries and bank must be 2-D with the same feature size")
    k = min(k, bank.shape[0])
    best = torch.full((queries.shape[0], k), float("inf"), device=queries.device)
    for start in range(0, bank.shape[0], chunk):
        d = torch.cdist(queries, bank[start : start + chunk])
        best = torch.cat([best, d], dim=1).topk(k, dim=1, largest=False).values
    return best.mean(dim=1)


def kcenter_greedy(features: torch.Tensor, n_select: int, seed: int = 0) -> torch.Tensor:
    """Greedy coreset (k-center) selection, as used by PatchCore to shrink the memory bank.

    Repeatedly adds the feature that is farthest from everything selected so far, so the subset
    covers the feature space instead of over-representing common patches.

    Returns:
        Indices of the selected rows (length ``n_select``).
    """
    n = features.shape[0]
    n_select = min(n_select, n)
    g = torch.Generator().manual_seed(seed)
    selected = [int(torch.randint(n, (1,), generator=g))]
    min_dist = torch.cdist(features, features[selected[0]][None]).squeeze(1)
    for _ in range(n_select - 1):
        idx = int(torch.argmax(min_dist))
        selected.append(idx)
        min_dist = torch.minimum(min_dist, torch.cdist(features, features[idx][None]).squeeze(1))
    return torch.tensor(selected)


class DinoKNNDetector:
    """DINOv2 + k-NN anomaly detector for one category.

    Args:
        model: Frozen DINOv2 backbone from :func:`load_dinov2`.
        k: Number of nearest neighbours averaged into a distance.
        normalize: L2-normalise features first (Euclidean distance then ranks like cosine).
        device: Torch device.
    """

    def __init__(
        self, model: nn.Module, k: int = 1, normalize: bool = True, device: str = "cpu"
    ) -> None:
        self.model = model
        self.k = k
        self.normalize = normalize
        self.device = device
        self.patch_bank: torch.Tensor | None = None
        self.cls_bank: torch.Tensor | None = None
        self.grid: int | None = None

    def _features(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cls, patches = extract_features(self.model, images.to(self.device))
        if self.normalize:
            cls, patches = F.normalize(cls, dim=-1), F.normalize(patches, dim=-1)
        return cls, patches

    def fit(
        self, batches: Iterable[torch.Tensor], coreset_fraction: float = 1.0, seed: int = 0
    ) -> dict[str, int]:
        """Build both memory banks from batches of **good** images (B, 3, H, W)."""
        cls_list, patch_list = [], []
        for images in batches:
            cls, patches = self._features(images)
            self.grid = patches.shape[1]
            cls_list.append(cls.cpu())
            patch_list.append(patches.reshape(-1, patches.shape[-1]).cpu())
        self.cls_bank = torch.cat(cls_list)
        patch_bank = torch.cat(patch_list)
        n_all = patch_bank.shape[0]
        if coreset_fraction < 1.0:
            keep = kcenter_greedy(patch_bank, int(n_all * coreset_fraction), seed)
            patch_bank = patch_bank[keep]
        self.patch_bank = patch_bank
        return {
            "images": int(self.cls_bank.shape[0]),
            "patches_extracted": n_all,
            "patches_in_bank": int(patch_bank.shape[0]),
        }

    @torch.no_grad()
    def score(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Score a batch. Returns ``image`` (B,) = max patch distance, ``global`` (B,) = CLS
        k-NN distance, and ``patch_map`` (B, h, w) = per-patch distances."""
        if self.patch_bank is None or self.cls_bank is None:
            raise RuntimeError("call fit() or load() first")
        cls, patches = self._features(images)
        b, h, w, d = patches.shape
        bank = self.patch_bank.to(self.device)
        patch_d = knn_distance(patches.reshape(-1, d), bank, self.k).reshape(b, h, w)
        global_d = knn_distance(cls, self.cls_bank.to(self.device), self.k)
        return {
            "image": patch_d.flatten(1).max(dim=1).values.cpu(),
            "global": global_d.cpu(),
            "patch_map": patch_d.cpu(),
        }

    def save(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        """Save memory banks (float16 to halve disk use) plus any metadata such as the
        validation-selected threshold."""
        torch.save(
            {
                "patch_bank": self.patch_bank.half(),
                "cls_bank": self.cls_bank.half(),
                "grid": self.grid,
                "k": self.k,
                "normalize": self.normalize,
                **(extra or {}),
            },
            path,
        )

    def load(self, path: str | Path) -> dict[str, Any]:
        """Load memory banks saved by :meth:`save`; returns the full saved dict."""
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.patch_bank = state["patch_bank"].float()
        self.cls_bank = state["cls_bank"].float()
        self.grid, self.k, self.normalize = state["grid"], state["k"], state["normalize"]
        return state


def upsample_heatmap(patch_map: np.ndarray, size: int, sigma: float = 4.0) -> np.ndarray:
    """Patch-distance grid (h, w) -> smooth (size, size) heatmap (bilinear + Gaussian blur)."""
    import cv2

    hm = cv2.resize(patch_map.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    if sigma > 0:
        hm = cv2.GaussianBlur(hm, (0, 0), sigmaX=sigma)
    return hm
