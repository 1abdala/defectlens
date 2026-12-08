"""Bootstrap confidence intervals."""

import numpy as np

from defectlens.eval.metrics import bootstrap_ci, image_metrics


def _data(n_good: int, n_bad: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = np.r_[np.zeros(n_good, int), np.ones(n_bad, int)]
    s = np.r_[rng.normal(0, 1, n_good), rng.normal(1.5, 1, n_bad)]
    return y, s


def test_ci_contains_point_estimate_and_is_ordered() -> None:
    y, s = _data(30, 30)
    point = image_metrics(y, s, 0.75)
    ci = bootstrap_ci(y, s, 0.75, n_boot=300, seed=1)
    for k, (lo, hi) in ci.items():
        assert 0 <= lo <= point[k] <= hi <= 1


def test_ci_is_reproducible_and_narrows_with_more_data() -> None:
    y, s = _data(20, 20)
    assert bootstrap_ci(y, s, 0.75, 200, seed=3) == bootstrap_ci(y, s, 0.75, 200, seed=3)
    small = bootstrap_ci(y, s, 0.75, 300, seed=0)["auroc"]
    y2, s2 = _data(400, 400)
    large = bootstrap_ci(y2, s2, 0.75, 300, seed=0)["auroc"]
    assert (large[1] - large[0]) < (small[1] - small[0])


def test_perfect_separation_gives_degenerate_auroc_interval() -> None:
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert bootstrap_ci(y, s, 0.5, 100)["auroc"] == (1.0, 1.0)
