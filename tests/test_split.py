"""Split tests: no leakage between train / val / test, determinism, stratification."""

from collections import Counter
from pathlib import Path

import pytest

from defectlens.data.mvtec import count_images, scan_category, verify_category
from defectlens.data.split import (
    SPLITS,
    make_splits,
    memory_bank_samples,
    save_split_csv,
    split_summary,
)
from tests.conftest import FAKE_LAYOUT

TF, PTF, VGF = 0.5, 0.6, 0.1


def _splits(root: Path, seed: int = 42):
    return make_splits(scan_category(root), TF, PTF, seed, VGF)


def test_scan_and_verify(fake_category: Path) -> None:
    assert verify_category(fake_category)
    counts = count_images(fake_category)
    assert counts == {k: v for k, v in FAKE_LAYOUT.items()}
    defects = [s for s in scan_category(fake_category) if s.label == 1]
    assert defects and all(s.mask_path is not None and s.mask_path.exists() for s in defects)


def test_no_image_in_two_splits(fake_category: Path) -> None:
    splits = _splits(fake_category)
    seen: Counter[str] = Counter()
    for name in SPLITS:
        seen.update(s.uid for s in splits[name])
        seen.update(str(s.path) for s in splits[name])  # also check by file path
    assert max(seen.values()) == 1


def test_every_image_assigned_exactly_once(fake_category: Path) -> None:
    splits = _splits(fake_category)
    assigned = sorted(s.uid for name in SPLITS for s in splits[name])
    assert assigned == sorted(s.uid for s in scan_category(fake_category))


def test_test_split_only_from_mvtec_test_folder(fake_category: Path) -> None:
    splits = _splits(fake_category)
    assert all(s.source == "test" for s in splits["test"])
    # the only MVTec-train images outside train are the val_good share, all good
    moved = [s for s in splits["val"] if s.source == "train"]
    assert len(moved) == round(30 * VGF) and all(s.label == 0 for s in moved)


def test_memory_bank_is_good_only_and_disjoint_from_eval(fake_category: Path) -> None:
    splits = _splits(fake_category)
    bank = memory_bank_samples(splits)
    assert bank and all(s.label == 0 for s in bank)
    eval_uids = {s.uid for s in splits["val"] + splits["test"]}
    assert not eval_uids & {s.uid for s in bank}


def test_split_is_deterministic_and_seed_dependent(fake_category: Path) -> None:
    a = {k: [s.uid for s in v] for k, v in _splits(fake_category, 42).items()}
    b = {k: [s.uid for s in v] for k, v in _splits(fake_category, 42).items()}
    c = {k: [s.uid for s in v] for k, v in _splits(fake_category, 7).items()}
    assert a == b
    assert a["test"] != c["test"]


def test_stratified_counts(fake_category: Path) -> None:
    splits = _splits(fake_category)
    test_types = Counter(s.defect_type for s in splits["test"])
    # round(10*0.5)=5 good, round(9*0.5)=4 crack, round(7*0.5)=4 scratch (banker's rounding: 3.5->4)
    assert test_types == {"good": 5, "crack": 4, "scratch": 4}
    summ = split_summary(splits)
    # MVTec train/good minus the val share, plus round(5*0.6) good images from the pool
    assert summ["train"]["good"] == 30 - round(30 * VGF) + 3
    assert summ["val"]["defect"] > 0 and summ["test"]["defect"] > 0 and summ["train"]["defect"] > 0


def test_invalid_fractions_raise(fake_category: Path) -> None:
    with pytest.raises(ValueError):
        make_splits(scan_category(fake_category), 1.0, 0.5, 0)


def test_split_csv_roundtrip(fake_category: Path, tmp_path: Path) -> None:
    splits = _splits(fake_category)
    out = tmp_path / "split.csv"
    save_split_csv(splits, out, fake_category.parent)
    lines = out.read_text().strip().splitlines()
    assert len(lines) == 1 + sum(len(v) for v in splits.values())
