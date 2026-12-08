"""Approach B: build the DINOv2 memory bank per category and pick the threshold on val.

Steps per category:
1. Extract DINOv2 patch + CLS features from the **good** training images only.
2. Store them as the memory banks (optionally reduced with a greedy coreset).
3. Score the validation images and choose the decision threshold on them
   (``threshold.method`` in the config). The test split is not touched here.

Writes ``outputs/memory_bank/<category>.pt`` and ``outputs/memory_bank/<category>_summary.json``.

Usage:
    python scripts/build_memory_bank.py --config configs/default.yaml [--categories screw]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from defectlens.data.dataset import MVTecDataset
from defectlens.data.split import get_splits, memory_bank_samples
from defectlens.eval.metrics import image_metrics
from defectlens.eval.threshold import select_threshold
from defectlens.models.dinov2_knn import DinoKNNDetector, load_dinov2
from defectlens.utils.config import REPO_ROOT, get_device, load_config
from defectlens.utils.hardware import describe_hardware
from defectlens.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None)
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = get_device(args.device)
    d, bcfg = cfg["data"], cfg["dinov2"]
    out_dir = Path(cfg["paths"]["output_dir"]) / "memory_bank"
    out_dir.mkdir(parents=True, exist_ok=True)
    hardware = describe_hardware(device)
    print(f"device: {hardware}")
    model = load_dinov2(bcfg["model_name"], d["image_size"], device)

    for cat in args.categories or d["categories"]:
        set_seed(cfg["seed"])
        splits = get_splits(cfg, cat)
        bank_samples = memory_bank_samples(splits)
        assert all(s.label == 0 for s in bank_samples), "memory bank must be good images only"

        def loader(samples: list) -> DataLoader:
            ds = MVTecDataset(samples, d["image_size"], d["mean"], d["std"], cache=False)
            return DataLoader(ds, batch_size=bcfg["batch_size"], shuffle=False)

        det = DinoKNNDetector(model, k=bcfg["k"], normalize=bcfg["normalize"], device=device)
        t0 = time.time()
        bank_info = det.fit(
            (b["image"] for b in loader(bank_samples)), bcfg["coreset_fraction"], cfg["seed"]
        )
        fit_s = time.time() - t0

        labels, scores, global_scores = [], [], []
        for b in loader(splits["val"]):
            out = det.score(b["image"])
            labels.append(b["label"].numpy())
            scores.append(out["image"].numpy())
            global_scores.append(out["global"].numpy())
        y_val = np.concatenate(labels)
        s_val, g_val = np.concatenate(scores), np.concatenate(global_scores)
        thr = select_threshold(y_val, s_val, cfg["threshold"]["method"])
        thr_global = select_threshold(y_val, g_val, cfg["threshold"]["method"])
        val_patch = image_metrics(y_val, s_val, thr)
        val_global = image_metrics(y_val, g_val, thr_global)

        summary = {
            "category": cat,
            "bank": bank_info,
            "fit_seconds": fit_s,
            "threshold": thr,
            "threshold_global": thr_global,
            "val_metrics_patch": val_patch,
            "val_metrics_global": val_global,
            "command": "python " + " ".join(sys.argv),
            "config": str(Path(cfg["_config_path"]).relative_to(REPO_ROOT)),
            "seed": cfg["seed"],
            "hardware": hardware,
            "dinov2": bcfg,
        }
        det.save(
            out_dir / f"{cat}.pt",
            {
                "threshold": thr,
                "threshold_global": thr_global,
                "category": cat,
                "model_name": bcfg["model_name"],
                "image_size": d["image_size"],
            },
        )
        with open(out_dir / f"{cat}_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(
            f"[{cat}] bank {bank_info}  fit {fit_s:.0f}s  threshold {thr:.4f}  "
            f"val AUROC patch {val_patch['auroc']:.3f} / global {val_global['auroc']:.3f}"
        )
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
