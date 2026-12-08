"""Step 1 tests: seeding and config loading."""

import random
from pathlib import Path

import numpy as np
import torch

from defectlens.utils.config import REPO_ROOT, load_config
from defectlens.utils.seed import set_seed


def _draw() -> tuple[float, float, float]:
    return random.random(), float(np.random.rand()), float(torch.rand(1))


def test_set_seed_makes_all_rngs_repeatable() -> None:
    set_seed(123)
    first = _draw()
    set_seed(123)
    assert _draw() == first


def test_different_seeds_differ() -> None:
    set_seed(1)
    a = _draw()
    set_seed(2)
    assert _draw() != a


def test_default_config_loads_and_paths_are_absolute() -> None:
    cfg = load_config()
    assert cfg["seed"] == 42
    for value in cfg["paths"].values():
        assert Path(value).is_absolute()
        assert str(value).startswith(str(REPO_ROOT))
    assert 0 < cfg["data"]["test_fraction"] < 1
    assert 0 < cfg["data"]["pool_train_fraction"] < 1
    assert len(cfg["data"]["mean"]) == len(cfg["data"]["std"]) == 3
