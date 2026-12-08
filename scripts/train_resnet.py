"""Approach A: fine-tune one ResNet-18 per category (good vs defective).

Writes the best checkpoint to ``checkpoints/resnet18_<category>.pt``, the per-epoch log to
``outputs/resnet/<category>_history.csv``, a training-curve plot, and a JSON summary that
records the command, config, seed and hardware.

Usage:
    python scripts/train_resnet.py --config configs/default.yaml [--categories screw]
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from defectlens.data.dataset import MVTecDataset  # noqa: E402
from defectlens.data.split import get_splits, split_summary  # noqa: E402
from defectlens.models.resnet_classifier import class_weights, train_resnet  # noqa: E402
from defectlens.utils.config import REPO_ROOT, get_device, load_config  # noqa: E402
from defectlens.utils.hardware import describe_hardware  # noqa: E402
from defectlens.utils.seed import set_seed  # noqa: E402


def plot_history(history_csv: Path, out_png: Path, title: str) -> None:
    """Train/val loss and val AUROC per epoch."""
    with open(history_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ep = [int(r["epoch"]) for r in rows]
    fig, ax1 = plt.subplots(figsize=(6, 3.8))
    ax1.plot(ep, [float(r["train_loss"]) for r in rows], "o-", label="train loss (weighted)")
    ax1.plot(ep, [float(r["val_loss"]) for r in rows], "s-", label="val loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("cross-entropy")
    ax2 = ax1.twinx()
    ax2.plot(ep, [float(r["val_auroc"]) for r in rows], "g^--", label="val AUROC")
    ax2.set_ylabel("val AUROC")
    ax2.set_ylim(0, 1.02)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(
        h1 + h2,
        l1 + l2,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        frameon=False,
    )
    ax1.set_title(title, fontsize=10)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None)
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = get_device(args.device)
    d, rcfg = cfg["data"], cfg["resnet"]
    out_dir = Path(cfg["paths"]["output_dir"]) / "resnet"
    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    hardware = describe_hardware(device)
    print(f"device: {hardware}")

    for cat in args.categories or d["categories"]:
        set_seed(cfg["seed"])
        splits = get_splits(cfg, cat)
        aug = {**cfg["augment"], **cfg.get("augment_overrides", {}).get(cat, {})}
        train_ds = MVTecDataset(
            splits["train"],
            d["image_size"],
            d["mean"],
            d["std"],
            augment_params=aug,
            seed=cfg["seed"],
        )
        val_ds = MVTecDataset(splits["val"], d["image_size"], d["mean"], d["std"])
        labels = [s.label for s in splits["train"]]
        print(
            f"[{cat}] train {split_summary(splits)['train']}  val {split_summary(splits)['val']}"
            f"  class weights {class_weights(labels).tolist()}"
        )
        ckpt = ckpt_dir / f"resnet18_{cat}.pt"
        hist = out_dir / f"{cat}_history.csv"
        summary = train_resnet(train_ds, val_ds, rcfg, cfg["seed"], device, ckpt, hist)
        plot_history(
            hist,
            out_dir / f"{cat}_curves.png",
            f"ResNet-18 fine-tuning: {cat} (best epoch {summary['best_epoch']})",
        )
        docs = REPO_ROOT / "docs" / "images"
        docs.mkdir(parents=True, exist_ok=True)
        shutil.copy(out_dir / f"{cat}_curves.png", docs / f"resnet_curves_{cat}.png")
        summary.update(
            {
                "category": cat,
                "command": "python " + " ".join(sys.argv),
                "config": str(Path(cfg["_config_path"]).relative_to(REPO_ROOT)),
                "seed": cfg["seed"],
                "hardware": hardware,
                "augment": aug,
                "checkpoint": str(ckpt.relative_to(REPO_ROOT)),
            }
        )
        with open(out_dir / f"{cat}_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(
            f"[{cat}] best epoch {summary['best_epoch']}  best val loss "
            f"{summary['best_val_loss']:.4f}  ({summary['seconds']:.0f}s)"
        )


if __name__ == "__main__":
    main()
