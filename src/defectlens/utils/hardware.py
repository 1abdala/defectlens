"""Describe the hardware a result was produced on (timings are meaningless without it)."""

from __future__ import annotations

import platform

import torch


def describe_hardware(device: str) -> str:
    """Short description, e.g. ``"CPU: Intel Xeon ... (2 threads), torch 2.15.0+cpu"``."""
    if device == "cuda" and torch.cuda.is_available():
        return f"GPU: {torch.cuda.get_device_name(0)}, torch {torch.__version__}"
    cpu = platform.processor() or "unknown CPU"
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return f"CPU: {cpu} ({torch.get_num_threads()} threads), torch {torch.__version__}"
