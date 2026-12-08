"""YAML config loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML config and resolve relative paths against the repository root.

    Args:
        path: Path to a YAML file. Defaults to ``configs/default.yaml``.

    Returns:
        The config as a nested dict. Entries under ``paths`` become absolute ``str`` paths.
    """
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG
    with open(cfg_path, encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)
    for key, value in cfg.get("paths", {}).items():
        p = Path(value)
        cfg["paths"][key] = str(p if p.is_absolute() else REPO_ROOT / p)
    cfg["_config_path"] = str(cfg_path.resolve())
    return cfg


def get_device(prefer: str = "auto") -> str:
    """Return ``"cuda"`` when available (and not overridden), otherwise ``"cpu"``."""
    import torch

    if prefer == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"
