"""Step 5: evaluate both approaches on the same held-out test images.

For each category:
* Approach A: the ResNet-18 checkpoint; its threshold is chosen on **val** (same rule as B).
* Approach B: the DINOv2 memory bank; its threshold was chosen on **val** when the bank was built.
* B-global (ablation): DINOv2 CLS-token k-NN, threshold also from val.

Every test image is scored one at a time (batch size 1) from the PNG file, and the wall-clock
time per image (decode + resize + normalise + model) is measured after a few warm-up images.

Outputs in ``outputs/results/``: ``results.csv``, ``results.md``, ``predictions_<cat>.csv``,
``roc_<cat>.png``, ``thresholds.json`` and ``run_info.json`` (command, config, seed, hardware,
git commit).

Usage:
    python scripts/evaluate.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from defectlens.data.split import get_splits  # noqa: E402
from defectlens.data.transforms import load_image  # noqa: E402
from defectlens.eval.metrics import bootstrap_ci, image_metrics  # noqa: E402
from defectlens.eval.threshold import select_threshold  # noqa: E402
from defectlens.inference import DinoInspector, ResNetInspector  # noqa: E402
from defectlens.models.dinov2_knn import load_dinov2  # noqa: E402
from defectlens.utils.config import REPO_ROOT, get_device, load_config  # noqa: E402
from defectlens.utils.hardware import describe_hardware  # noqa: E402
from defectlens.utils.seed import set_seed  # noqa: E402

METHODS = {
    "A": "A: ResNet-18 fine-tuned (supervised)",
    "B": "B: DINOv2 patch k-NN (good images only)",
    "B_global": "B-global: DINOv2 CLS k-NN (ablation)",
}


def run_images(predict: Any, samples: list, warmup: int = 0) -> tuple[list[Any], list[float]]:
    """Call ``predict(rgb_image)`` on every sample; return outputs and per-image seconds."""
    for s in samples[:warmup]:  # untimed warm-up (allocations, caches, lazy init)
        predict(load_image(s.path))
    outs, times = [], []
    for s in samples:
        t0 = time.perf_counter()
        out = predict(load_image(s.path))
        times.append(time.perf_counter() - t0)
        outs.append(out)
    return outs, times


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None)
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = get_device(args.device)
    hardware = describe_hardware(device)
    out_dir = Path(cfg["paths"]["output_dir"]) / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    warmup = cfg["eval"]["timing_warmup"]
    print(f"device: {hardware}")
    dino = load_dinov2(cfg["dinov2"]["model_name"], cfg["data"]["image_size"], device)

    rows: list[dict[str, Any]] = []
    thresholds: dict[str, dict[str, float]] = {}
    categories = args.categories or cfg["data"]["categories"]
    for cat in categories:
        set_seed(cfg["seed"])
        splits = get_splits(cfg, cat)
        test, val = splits["test"], splits["val"]
        y_test = np.array([s.label for s in test])
        y_val = np.array([s.label for s in val])

        # --- Approach A: threshold from val scores, then test
        ckpt = Path(cfg["paths"]["checkpoint_dir"]) / f"resnet18_{cat}.pt"
        a = ResNetInspector(ckpt, cfg, threshold=0.5, device=device)
        val_out, _ = run_images(a.predict, val)
        a.threshold = select_threshold(
            y_val, np.array([p.score for p in val_out]), cfg["threshold"]["method"]
        )
        a_out, a_times = run_images(a.predict, test, warmup)

        # --- Approach B (+ global ablation): thresholds stored with the memory bank
        b = DinoInspector(
            Path(cfg["paths"]["output_dir"]) / "memory_bank" / f"{cat}.pt", cfg, device, model=dino
        )
        b_out, b_times = run_images(
            lambda img, det=b: det.predict(img, with_heatmap=False), test, warmup
        )
        thresholds[cat] = {"A": a.threshold, "B": b.threshold, "B_global": b.threshold_global}

        scores = {
            "A": (np.array([p.score for p in a_out]), a.threshold, a_times),
            "B": (np.array([p.score for p in b_out]), b.threshold, b_times),
            # the CLS distance comes from the same forward pass, so B and B-global share timing
            "B_global": (np.array([p.global_score for p in b_out]), b.threshold_global, b_times),
        }
        fig, ax = plt.subplots(figsize=(4.2, 4))
        for key, (s, thr, times) in scores.items():
            m = image_metrics(y_test, s, thr)
            ci = bootstrap_ci(y_test, s, thr, cfg["eval"]["bootstrap_n"], cfg["seed"])
            for k, (lo, hi) in ci.items():
                m[f"{k}_lo"], m[f"{k}_hi"] = lo, hi
            rows.append(
                {
                    "category": cat,
                    "method": key,
                    **m,
                    "ms_per_image": 1000 * float(np.mean(times)),
                    "ms_per_image_std": 1000 * float(np.std(times)),
                }
            )
            fpr, tpr, _ = roc_curve(y_test, s)
            ax.plot(fpr, tpr, label=f"{key} (AUROC {m['auroc']:.3f})")
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.set_xlabel("false positive rate (good flagged)")
        ax.set_ylabel("true positive rate (defects caught)")
        ax.set_title(f"ROC on held-out test: {cat}", fontsize=10)
        ax.legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(out_dir / f"roc_{cat}.png", dpi=110)
        plt.close(fig)

        with open(out_dir / f"predictions_{cat}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["uid", "label", "score_A", "pred_A", "score_B", "pred_B", "score_B_global"])
            for s, pa, pb in zip(test, a_out, b_out, strict=True):
                w.writerow(
                    [
                        s.uid,
                        s.label,
                        f"{pa.score:.6f}",
                        pa.label,
                        f"{pb.score:.6f}",
                        pb.label,
                        f"{pb.global_score:.6f}",
                    ]
                )
        for r in rows[-3:]:
            print(
                f"[{cat}] {r['method']:<9} AUROC {r['auroc']:.3f}  P {r['precision']:.3f}  "
                f"R {r['recall']:.3f}  F1 {r['f1']:.3f}  TP {r['tp']} FP {r['fp']} FN {r['fn']} "
                f"TN {r['tn']}  {r['ms_per_image']:.1f} ms/img"
            )

    # --- write CSV + Markdown (per category, then the mean over categories)
    keys = ["auroc", "precision", "recall", "f1", "accuracy"]
    for key in METHODS:
        sel = [r for r in rows if r["method"] == key]
        avg = {k: float(np.mean([r[k] for r in sel])) for k in keys + ["ms_per_image"]}
        tot = {k: int(sum(r[k] for r in sel)) for k in ("tp", "fp", "fn", "tn", "n")}
        rows.append(
            {
                "category": "mean",
                "method": key,
                **avg,
                **tot,
                "threshold": float("nan"),
                "ms_per_image_std": float("nan"),
            }
        )
    ci_keys = ["auroc", "precision", "recall", "f1"]
    fields = [
        "category",
        "method",
        "auroc",
        "precision",
        "recall",
        "f1",
        "accuracy",
        "tp",
        "fp",
        "fn",
        "tn",
        "n",
        "threshold",
        "ms_per_image",
        "ms_per_image_std",
    ]
    fields += [f"{k}_{b}" for k in ci_keys for b in ("lo", "hi")]
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    cmd = "python " + " ".join(sys.argv)
    info = {
        "command": cmd,
        "config": str(Path(cfg["_config_path"]).relative_to(REPO_ROOT)),
        "seed": cfg["seed"],
        "hardware": hardware,
        "git_commit": git_commit(),
        "categories": categories,
        "timing": "wall clock per image, batch size 1, PNG decode "
        "+ resize + normalise + model, mean over test images after warm-up",
    }
    md = [
        "| category | method | AUROC | precision | recall | F1 | TP | FP | FN | TN | ms/image |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def cell(r: dict[str, Any], k: str) -> str:
        if f"{k}_lo" in r:
            return f"{r[k]:.3f} ({r[k + '_lo']:.2f}–{r[k + '_hi']:.2f})"
        return f"{r[k]:.3f}"

    for r in rows:
        md.append(
            f"| {r['category']} | {METHODS[r['method']]} | "
            + " | ".join(cell(r, k) for k in ci_keys)
            + f" | {r['tp']} | {r['fp']} | {r['fn']} | {r['tn']} | "
            f"{r['ms_per_image']:.0f} |"
        )
    md += [
        "",
        f"Command: `{cmd}` · config `{info['config']}` · seed {cfg['seed']} · commit "
        f"`{info['git_commit']}`",
        f"Hardware: {hardware}. Timing: {info['timing']}.",
        "Thresholds chosen on the validation split only (max F1). Brackets: 95% percentile "
        f"bootstrap CI over test images ({cfg['eval']['bootstrap_n']} stratified resamples, "
        "threshold fixed), i.e. uncertainty from the small test set only. 'mean' rows average "
        "the per-category metrics (no CI); their TP/FP/FN/TN are sums.",
    ]
    (out_dir / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
