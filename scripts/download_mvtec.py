"""Download MVTec AD categories into ``paths.data_root``.

Tries the official MVTec URL first. Since late 2026 those links sit behind a Cloudflare
browser challenge (HTTP 403 for scripts, see DEBUGGING.md), so the script falls back to a
Hugging Face mirror pinned to a fixed revision, which holds the original, unmodified files.
After download it verifies the expected folder layout and prints per-folder image counts.

Usage:
    python scripts/download_mvtec.py --config configs/default.yaml [--categories screw carpet]
"""

from __future__ import annotations

import argparse
import shutil
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

from defectlens.data.mvtec import count_images, verify_category
from defectlens.utils.config import load_config


def _try_official(url: str, dest_root: Path) -> bool:
    """Download and extract one official ``.tar.xz``. Returns False on any HTTP/format error."""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "defectlens-downloader"})
        with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 (fixed https URL)
            if "html" in resp.headers.get("Content-Type", ""):
                print(f"  official link returned HTML (bot challenge), skipping: {url}")
                return False
            with tempfile.NamedTemporaryFile(suffix=".tar.xz") as tmp:
                shutil.copyfileobj(resp, tmp)
                tmp.flush()
                with tarfile.open(tmp.name, "r:xz") as tar:
                    tar.extractall(dest_root, filter="data")
        return True
    except (urllib.error.URLError, tarfile.TarError, OSError) as exc:
        print(f"  official download failed ({exc}); using mirror")
        return False


def _download_mirror(category: str, dest_root: Path, repo: str, revision: str) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=repo,
        repo_type="dataset",
        revision=revision,
        allow_patterns=[f"{category}/**"],
        local_dir=str(dest_root),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None)
    parser.add_argument("--categories", nargs="*", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = Path(cfg["paths"]["data_root"])
    root.mkdir(parents=True, exist_ok=True)
    categories = args.categories or cfg["data"]["categories"]
    dl = cfg["download"]

    for cat in categories:
        print(f"[{cat}]")
        if verify_category(root / cat, raise_on_error=False):
            print("  already present")
        elif not _try_official(dl["official_url"].format(category=cat), root):
            _download_mirror(cat, root, dl["hf_repo"], dl["hf_revision"])
        verify_category(root / cat)
        for split, n in count_images(root / cat).items():
            print(f"  {split:<35} {n:>4}")


if __name__ == "__main__":
    main()
