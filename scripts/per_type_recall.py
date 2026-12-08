"""Recall per defect type (and false-alarm rate on good images) from the saved predictions.

Reads ``outputs/results/predictions_<category>.csv`` and ``thresholds.json`` written by
``evaluate.py`` (no model is re-run) and writes ``outputs/results/per_type_recall.md``.

Usage:
    python scripts/per_type_recall.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from defectlens.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    res = Path(cfg["paths"]["output_dir"]) / "results"
    thresholds = json.loads((res / "thresholds.json").read_text())
    md = [
        "| category | defect type | n | recall A | recall B | recall B-global |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for cat in cfg["data"]["categories"]:
        hits: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        with open(res / f"predictions_{cat}.csv", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                dtype = row["uid"].split("/")[2]
                h = hits[dtype]
                h["n"] += 1
                for key in ("A", "B", "B_global"):
                    h[key] += float(row[f"score_{key}"]) >= thresholds[cat][key]
        for dtype in sorted(hits, key=lambda t: (t == "good", t)):
            h = hits[dtype]
            if dtype == "good":
                cells = " | ".join(f"{h[k]}/{h['n']} flagged" for k in ("A", "B", "B_global"))
                md.append(f"| {cat} | good (false alarms) | {h['n']} | {cells} |")
            else:
                cells = " | ".join(f"{h[k]}/{h['n']}" for k in ("A", "B", "B_global"))
                md.append(f"| {cat} | {dtype} | {h['n']} | {cells} |")
    md += [
        "",
        "Counts at the validation-selected thresholds on the held-out test split "
        "(from `outputs/results/predictions_<category>.csv`).",
    ]
    (res / "per_type_recall.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
