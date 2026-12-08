"""Print image counts for all 15 MVTec AD categories without downloading the images.

Lists the files in the pinned Hugging Face mirror (see ``download`` in the config). Used once
to choose the third category; counts are re-checked from disk by ``download_mvtec.py``.
"""

from __future__ import annotations

import argparse
from collections import Counter

from huggingface_hub import HfApi

from defectlens.utils.config import load_config

CATEGORIES = {
    "object": [
        "bottle",
        "cable",
        "capsule",
        "hazelnut",
        "metal_nut",
        "pill",
        "screw",
        "toothbrush",
        "transistor",
        "zipper",
    ],
    "texture": ["carpet", "grid", "leather", "tile", "wood"],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    dl = load_config(args.config)["download"]
    api = HfApi()
    print(
        f"{'category':<11}{'type':<8}{'train_good':>11}{'test_good':>10}{'test_defect':>12}"
        f"{'defect_types':>13}{'defect_share':>13}"
    )
    for kind, cats in CATEGORIES.items():
        for cat in cats:
            files = api.list_repo_tree(
                dl["hf_repo"],
                path_in_repo=cat,
                recursive=True,
                repo_type="dataset",
                revision=dl["hf_revision"],
            )
            counts: Counter[str] = Counter()
            for f in files:
                parts = f.path.split("/")
                if (
                    len(parts) == 4
                    and parts[3].lower().endswith(".png")
                    and parts[1] in ("train", "test")
                ):
                    counts[f"{parts[1]}/{parts[2]}"] += 1
            tg = counts["train/good"]
            sg = counts["test/good"]
            sd = sum(v for k, v in counts.items() if k.startswith("test/") and k != "test/good")
            types = sum(1 for k in counts if k.startswith("test/") and k != "test/good")
            print(f"{cat:<11}{kind:<8}{tg:>11}{sg:>10}{sd:>12}{types:>13}{sd / (sg + sd):>13.0%}")


if __name__ == "__main__":
    main()
