"""Inspection API: ``POST /inspect`` with an image, get label, score and a heatmap back.

Uses approach B (DINOv2 k-NN): it needs only good images to set up a new product and gives a
heatmap from the same forward pass. Models are loaded lazily per category and cached.

Run:
    uvicorn defectlens.api.app:app --host 0.0.0.0 --port 8000
    curl -F "file=@data/mvtec_ad/screw/test/scratch_head/000.png" \
         "http://localhost:8000/inspect?category=screw"
"""

from __future__ import annotations

import base64
import time
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, Protocol

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from defectlens.data.transforms import decode_image, resize
from defectlens.inference import Prediction
from defectlens.utils.config import load_config

MAX_BYTES = 10 * 1024 * 1024
MIN_SIDE = 32
ALLOWED_TYPES = {"image/png", "image/jpeg", "image/bmp", "image/tiff"}


class Inspector(Protocol):
    """Anything with ``predict(rgb_image) -> Prediction`` and a ``threshold``."""

    threshold: float

    def predict(self, img: np.ndarray, with_heatmap: bool = True) -> Prediction: ...


def heatmap_png(img: np.ndarray, heat: np.ndarray, threshold: float) -> str:
    """Overlay the heatmap on the (resized) image; return a base64-encoded PNG.

    The colour scale is fixed at [0, 2 × threshold], so the decision threshold is the middle of
    the colour map (green); red regions are well above it.
    """
    base = resize(img, heat.shape[0])
    h = np.clip(heat / (2 * threshold), 0, 1)
    colour = cv2.applyColorMap((h * 255).astype(np.uint8), cv2.COLORMAP_JET)
    blended = cv2.addWeighted(cv2.cvtColor(base, cv2.COLOR_RGB2BGR), 0.55, colour, 0.45, 0)
    ok, buf = cv2.imencode(".png", blended)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def create_app(
    categories: list[str],
    load_inspector: Callable[[str], Inspector],
) -> FastAPI:
    """Build the app. ``load_inspector(category)`` is injected so tests can use a fake model."""
    app = FastAPI(title="DefectLens inspection API", version="0.1.0")
    cache: dict[str, Inspector] = {}

    def get(category: str) -> Inspector:
        if category not in cache:
            cache[category] = load_inspector(category)
        return cache[category]

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "categories": categories, "loaded": sorted(cache)}

    @app.post("/inspect")
    async def inspect(
        file: Annotated[UploadFile, File(description="Image of one product (PNG/JPEG/BMP/TIFF)")],
        category: Annotated[str, Query(description="Product category, e.g. screw")],
        heatmap: Annotated[bool, Query(description="Include a base64 PNG heatmap overlay")] = True,
    ) -> dict[str, Any]:
        if category not in categories:
            raise HTTPException(422, f"unknown category {category!r}; choose from {categories}")
        if file.content_type not in ALLOWED_TYPES:
            raise HTTPException(415, f"unsupported content type {file.content_type!r}")
        data = await file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, f"image larger than {MAX_BYTES // (1024 * 1024)} MB")
        try:
            img = decode_image(data)
        except ValueError as exc:
            raise HTTPException(400, "file is not a valid image") from exc
        if min(img.shape[:2]) < MIN_SIDE:
            raise HTTPException(400, f"image too small (minimum side {MIN_SIDE} px)")

        inspector = get(category)
        t0 = time.perf_counter()
        pred = inspector.predict(img, with_heatmap=heatmap)
        ms = 1000 * (time.perf_counter() - t0)
        out: dict[str, Any] = {
            "category": category,
            "label": "defective" if pred.label else "good",
            "score": pred.score,
            "threshold": inspector.threshold,
            "method": "dinov2_knn",
            "inference_ms": round(ms, 1),
        }
        if heatmap and pred.heatmap is not None:
            out["heatmap_png_base64"] = heatmap_png(img, pred.heatmap, inspector.threshold)
        return out

    return app


def _default_app() -> FastAPI:
    from defectlens.inference import DinoInspector
    from defectlens.utils.config import get_device

    cfg = load_config()
    device = get_device()
    bank_dir = Path(cfg["paths"]["output_dir"]) / "memory_bank"

    def loader(category: str) -> Inspector:
        path = bank_dir / f"{category}.pt"
        if not path.exists():
            raise HTTPException(503, f"no memory bank for {category}; run build_memory_bank.py")
        return DinoInspector(path, cfg, device)

    return create_app(cfg["data"]["categories"], loader)


app = _default_app()
