"""Preprocessing and dataset shape tests."""

from pathlib import Path

import numpy as np
import pytest
import torch

from defectlens.data.dataset import MVTecDataset
from defectlens.data.mvtec import scan_category
from defectlens.data.transforms import (
    augment,
    decode_image,
    load_image,
    load_mask,
    normalise,
    preprocess,
    resize,
)

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
AUG = {"hflip_p": 0.5, "vflip_p": 0.5, "rotate_deg": 15, "brightness": 0.1, "contrast": 0.1}


def test_load_image_is_rgb_uint8(fake_category: Path) -> None:
    img = load_image(next((fake_category / "train" / "good").iterdir()))
    assert img.dtype == np.uint8 and img.shape == (40, 48, 3)


def test_resize_and_preprocess_shapes(fake_category: Path) -> None:
    img = load_image(next((fake_category / "train" / "good").iterdir()))
    assert resize(img, 32).shape == (32, 32, 3)
    t = preprocess(img, 64, MEAN, STD)
    assert t.shape == (3, 64, 64) and t.dtype == torch.float32


def test_normalise_values() -> None:
    img = np.full((2, 2, 3), 255, np.uint8)
    out = normalise(img, MEAN, STD)
    np.testing.assert_allclose(out[0, 0], (1 - np.array(MEAN)) / np.array(STD), rtol=1e-6)


def test_mask_is_binary_and_resized(fake_category: Path) -> None:
    s = next(s for s in scan_category(fake_category) if s.label == 1)
    m = load_mask(s.mask_path, 32)
    assert m.shape == (32, 32) and set(np.unique(m)) <= {0, 1} and m.sum() > 0
    assert load_mask(None, 32).sum() == 0


def test_augment_keeps_shape_and_dtype() -> None:
    rng = np.random.default_rng(0)
    img = np.random.default_rng(1).integers(0, 255, (32, 32, 3), dtype=np.uint8)
    out = augment(img, AUG, rng)
    assert out.shape == img.shape and out.dtype == np.uint8


def test_augment_is_reproducible() -> None:
    img = np.random.default_rng(1).integers(0, 255, (32, 32, 3), dtype=np.uint8)
    a = augment(img, AUG, np.random.default_rng(5))
    b = augment(img, AUG, np.random.default_rng(5))
    np.testing.assert_array_equal(a, b)


def test_decode_image_rejects_garbage() -> None:
    with pytest.raises(ValueError):
        decode_image(b"definitely not an image")


def test_dataset_items(fake_category: Path) -> None:
    samples = scan_category(fake_category)
    ds = MVTecDataset(samples, 32, MEAN, STD, augment_params=None, with_masks=True)
    item = ds[len(ds) - 1]
    assert item["image"].shape == (3, 32, 32)
    assert item["mask"].shape == (32, 32)
    assert item["label"].item() in (0, 1)
    # without augmentation the same item is identical on every read
    assert torch.equal(ds[0]["image"], ds[0]["image"])
