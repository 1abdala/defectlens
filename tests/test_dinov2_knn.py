"""Approach B building blocks, tested with a tiny stand-in backbone (no weight download)."""

import numpy as np
import pytest
import torch
from torch import nn

from defectlens.models.dinov2_knn import (
    DinoKNNDetector,
    extract_features,
    kcenter_greedy,
    knn_distance,
    upsample_heatmap,
)


class TinyViT(nn.Module):
    """Mimics timm's ViT ``forward_features``: CLS token + one token per 8x8 patch."""

    num_prefix_tokens = 1

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=8, stride=8)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        p = self.proj(x).flatten(2).transpose(1, 2)  # (B, N, D)
        return torch.cat([p.mean(1, keepdim=True), p], dim=1)


def test_knn_distance_matches_brute_force() -> None:
    g = torch.Generator().manual_seed(0)
    q, bank = torch.randn(5, 4, generator=g), torch.randn(50, 4, generator=g)
    full = torch.cdist(q, bank)
    for k in (1, 3):
        expected = full.topk(k, dim=1, largest=False).values.mean(1)
        got = knn_distance(q, bank, k=k, chunk=7)  # small chunk exercises the chunked path
        assert torch.allclose(got, expected, atol=1e-6)


def test_knn_distance_zero_for_bank_members() -> None:
    bank = torch.randn(10, 3)
    assert torch.allclose(knn_distance(bank[:4], bank), torch.zeros(4), atol=1e-5)


def test_kcenter_greedy_picks_spread_out_points() -> None:
    # two tight clusters far apart: a 2-point coreset must take one from each
    a = torch.zeros(20, 2) + torch.randn(20, 2) * 0.01
    b = torch.full((20, 2), 10.0) + torch.randn(20, 2) * 0.01
    idx = kcenter_greedy(torch.cat([a, b]), 2, seed=0)
    assert len(set(idx.tolist())) == 2
    assert {int(i) // 20 for i in idx} == {0, 1}


def test_extract_features_shapes() -> None:
    cls, patches = extract_features(TinyViT(), torch.randn(2, 3, 32, 32))
    assert cls.shape == (2, 8) and patches.shape == (2, 4, 4, 8)


def test_detector_scores_anomaly_higher() -> None:
    torch.manual_seed(0)
    det = DinoKNNDetector(TinyViT(), k=1, normalize=True)
    good = [torch.rand(4, 3, 32, 32) * 0.1 for _ in range(2)]  # dark, low-variation images
    info = det.fit(good)
    assert info == {"images": 8, "patches_extracted": 128, "patches_in_bank": 128}
    normal = torch.rand(2, 3, 32, 32) * 0.1
    anomal = normal.clone()
    anomal[:, :, 8:16, 8:16] = torch.rand(2, 3, 8, 8) * 3  # bright "defect" in one patch
    s_norm, s_anom = det.score(normal), det.score(anomal)
    assert (s_anom["image"] > s_norm["image"]).all()
    assert s_anom["patch_map"].shape == (2, 4, 4)
    # the defect patch (row 1, col 1) is the most anomalous one
    assert int(s_anom["patch_map"][0].flatten().argmax()) == 1 * 4 + 1


def test_detector_save_load_roundtrip(tmp_path) -> None:
    det = DinoKNNDetector(TinyViT(), k=1)
    det.fit([torch.rand(2, 3, 32, 32)])
    x = torch.rand(1, 3, 32, 32)
    before = det.score(x)["image"]
    det.save(tmp_path / "bank.pt", {"threshold": 0.5})
    det2 = DinoKNNDetector(det.model)
    state = det2.load(tmp_path / "bank.pt")
    assert state["threshold"] == 0.5
    assert torch.allclose(det2.score(x)["image"], before, atol=1e-2)  # float16 storage


def test_score_before_fit_raises() -> None:
    with pytest.raises(RuntimeError):
        DinoKNNDetector(TinyViT()).score(torch.rand(1, 3, 32, 32))


def test_upsample_heatmap_shape() -> None:
    hm = upsample_heatmap(np.random.rand(16, 16), 224)
    assert hm.shape == (224, 224) and hm.dtype == np.float32
