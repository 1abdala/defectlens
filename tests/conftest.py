"""Shared fixtures: a tiny fake MVTec category on disk."""

from __future__ import annotations

import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest

# (folder, number of images); defect folders also get masks
FAKE_LAYOUT = {
    "train/good": 30,
    "test/good": 10,
    "test/crack": 9,
    "test/scratch": 7,
}


def _write_png(path: Path, h: int = 40, w: int = 48, value: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(zlib.crc32(path.name.encode()))
    img = (
        rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        if value is None
        else np.full((h, w), value, np.uint8)
    )
    assert cv2.imwrite(str(path), img)


@pytest.fixture()
def fake_category(tmp_path: Path) -> Path:
    """Create ``tmp/fakecat`` with the MVTec folder layout and masks for every defect."""
    root = tmp_path / "fakecat"
    for folder, n in FAKE_LAYOUT.items():
        for i in range(n):
            _write_png(root / folder / f"{i:03d}.png")
            source, dtype = folder.split("/")
            if source == "test" and dtype != "good":
                mask = np.zeros((40, 48), np.uint8)
                mask[10:20, 10:30] = 255
                mask_path = root / "ground_truth" / dtype / f"{i:03d}_mask.png"
                mask_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(mask_path), mask)
    return root
