"""Step 6: defect localisation.

* Approach B: DINOv2 patch-distance heatmaps (16×16 grid → upsampled to 224 px, Gaussian blur).
* Approach A: Grad-CAM on ResNet-18 ``layer4`` (7×7 → 224 px), for comparison.

Pixel-level AUROC is computed against the MVTec ground-truth masks over **all test-split
images** (good images contribute only negative pixels), at the 224×224 model resolution (masks
resized with nearest neighbour). Saves example overlays and ``outputs/localisation/pixel_auroc.*``.

Usage:
    python scripts/localise.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from defectlens.data.split import get_splits  # noqa: E402
from defectlens.data.transforms import load_image, load_mask, preprocess, resize  # noqa: E402
from defectlens.eval.metrics import pixel_auroc  # noqa: E402
from defectlens.inference import DinoInspector  # noqa: E402
from defectlens.models.gradcam import GradCAM  # noqa: E402
from defectlens.models.resnet_classifier import load_resnet  # noqa: E402
from defectlens.utils.config import REPO_ROOT, get_device, load_config  # noqa: E402
from defectlens.utils.hardware import describe_hardware  # noqa: E402
from defectlens.utils.seed import set_seed  # noqa: E402


def overlay(img: np.ndarray, heat: np.ndarray, vmax: float) -> np.ndarray:
    """Blend a heatmap (scaled to [0, vmax]) over an RGB image with the JET colour map."""
    h = np.clip(heat / max(vmax, 1e-8), 0, 1)
    colour = cv2.cvtColor(
        cv2.applyColorMap((h * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB
    )
    return cv2.addWeighted(img, 0.55, colour, 0.45, 0)


def outline(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return cv2.drawContours(img.copy(), contours, -1, (255, 0, 0), 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None)
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = get_device(args.device)
    d = cfg["data"]
    size = d["image_size"]
    out_dir = Path(cfg["paths"]["output_dir"]) / "localisation"
    out_dir.mkdir(parents=True, exist_ok=True)
    docs = REPO_ROOT / "docs" / "images"
    docs.mkdir(parents=True, exist_ok=True)
    rows = []

    for cat in args.categories or d["categories"]:
        set_seed(cfg["seed"])
        test = get_splits(cfg, cat)["test"]
        dino = DinoInspector(
            Path(cfg["paths"]["output_dir"]) / "memory_bank" / f"{cat}.pt", cfg, device
        )
        cam = GradCAM(
            load_resnet(Path(cfg["paths"]["checkpoint_dir"]) / f"resnet18_{cat}.pt", device)
        )
        imgs, masks, heat_b, heat_a, probs_a = [], [], [], [], []
        for s in test:
            img = load_image(s.path)
            heat_b.append(dino.predict(img).heatmap)
            c, p = cam(preprocess(img, size, d["mean"], d["std"])[None].to(device))
            heat_a.append(c[0])
            probs_a.append(float(p[0]))
            imgs.append(resize(img, size))
            masks.append(load_mask(s.mask_path, size))
        m, hb, ha = np.stack(masks), np.stack(heat_b), np.stack(heat_a)
        row = {
            "category": cat,
            "pixel_auroc_B": pixel_auroc(m, hb),
            "pixel_auroc_A_gradcam": pixel_auroc(m, ha),
            "n_images": len(test),
            "defect_pixel_share": float(m.mean()),
        }
        rows.append(row)
        print(
            f"[{cat}] pixel AUROC  B (DINOv2) {row['pixel_auroc_B']:.3f}   "
            f"A (Grad-CAM) {row['pixel_auroc_A_gradcam']:.3f}   "
            f"defect pixels {row['defect_pixel_share']:.2%}"
        )

        # examples: one per defect type (up to n_examples) + one good image
        n_ex = cfg["localisation"]["n_examples"]
        picks, seen = [], set()
        for i, s in enumerate(test):
            if s.label == 1 and s.defect_type not in seen and len(picks) < n_ex:
                picks.append(i)
                seen.add(s.defect_type)
        picks.append(next(i for i, s in enumerate(test) if s.label == 0))
        vmax_b = float(np.percentile(hb, 99.9))  # one scale per category for all B overlays
        fig, axes = plt.subplots(len(picks), 3, figsize=(7.2, 2.4 * len(picks)))
        for r, i in enumerate(picks):
            s = test[i]
            score_b = float(hb[i].max())
            panels = [
                (outline(imgs[i], m[i]), f"{s.defect_type} (red = ground truth)"),
                (overlay(imgs[i], hb[i], vmax_b), f"B: DINOv2 k-NN (max {score_b:.3f})"),
                (
                    overlay(imgs[i], ha[i], float(ha[i].max())),
                    f"A: Grad-CAM (p_defect {probs_a[i]:.2f})",
                ),
            ]
            for c, (im, title) in enumerate(panels):
                axes[r, c].imshow(im)
                axes[r, c].set_title(title, fontsize=7)
                axes[r, c].axis("off")
        fig.suptitle(
            f"{cat}: localisation on held-out test images (B on a fixed scale; Grad-CAM "
            "normalised per image)",
            fontsize=8,
        )
        fig.tight_layout()
        fig.savefig(out_dir / f"{cat}_examples.png", dpi=100)
        plt.close(fig)
        shutil.copy(out_dir / f"{cat}_examples.png", docs / f"heatmaps_{cat}.png")
        del dino, cam
        torch.cuda.empty_cache()

    mean_b = float(np.mean([r["pixel_auroc_B"] for r in rows]))
    mean_a = float(np.mean([r["pixel_auroc_A_gradcam"] for r in rows]))
    with open(out_dir / "pixel_auroc.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cmd = "python " + " ".join(sys.argv)
    md = [
        "| category | pixel AUROC, B: DINOv2 k-NN | pixel AUROC, A: Grad-CAM | defect pixels |",
        "|---|---:|---:|---:|",
    ]
    md += [
        f"| {r['category']} | {r['pixel_auroc_B']:.3f} | {r['pixel_auroc_A_gradcam']:.3f} | "
        f"{r['defect_pixel_share']:.2%} |"
        for r in rows
    ]
    md += [
        f"| mean | {mean_b:.3f} | {mean_a:.3f} | |",
        "",
        f"Command: `{cmd}` · config `{Path(cfg['_config_path']).relative_to(REPO_ROOT)}` · "
        f"seed {cfg['seed']} · {describe_hardware(device)}. Pixel AUROC over all test-split "
        "pixels at 224×224.",
    ]
    (out_dir / "pixel_auroc.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "run_info.json").write_text(
        json.dumps({"command": cmd, "seed": cfg["seed"]}), encoding="utf-8"
    )
    print("\n".join(md))


if __name__ == "__main__":
    main()
