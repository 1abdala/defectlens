"""Copy generated result tables into README.md between marker comments.

The README never contains hand-typed result numbers: the blocks between
``<!-- BEGIN:<name> -->`` and ``<!-- END:<name> -->`` are replaced with files written by the
evaluation scripts.

Usage:
    python scripts/update_readme.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from defectlens.utils.config import REPO_ROOT, load_config


def replace_block(text: str, name: str, content: str) -> str:
    """Replace the marked block ``name`` in ``text`` (raises if the markers are missing)."""
    pattern = re.compile(rf"(<!-- BEGIN:{name} -->\n).*?(<!-- END:{name} -->)", re.S)
    if not pattern.search(text):
        raise KeyError(f"markers for {name!r} not found")
    return pattern.sub(lambda m: m.group(1) + content.rstrip("\n") + "\n" + m.group(2), text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    out = Path(load_config(args.config)["paths"]["output_dir"])
    readme = REPO_ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    text = replace_block(text, "results", (out / "results" / "results.md").read_text())
    text = replace_block(text, "pixel", (out / "localisation" / "pixel_auroc.md").read_text())
    text = replace_block(text, "pertype", (out / "results" / "per_type_recall.md").read_text())
    readme.write_text(text, encoding="utf-8")
    print("README.md updated")


if __name__ == "__main__":
    main()
