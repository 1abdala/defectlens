# DefectLens

Industrial visual defect-inspection benchmark on MVTec AD: a supervised CNN (fine-tuned
ResNet-18) vs a foundation-model anomaly detector (frozen DINOv2 features + k-NN memory bank),
with defect heatmaps, a benchmark report and a small FastAPI inspection service.

> Work in progress — built step by step. Results will only be added from real script runs.

## Setup (local, CPU)

```bash
uv venv -p 3.11 .venv && source .venv/bin/activate
uv pip install --torch-backend cpu -r requirements.txt && uv pip install -e .
python scripts/download_mvtec.py --config configs/default.yaml
pytest -q && ruff check .
```

On Google Colab, open `notebooks/defectlens_colab.ipynb`.

## Dataset and licence

MVTec AD is released under CC BY-NC-SA 4.0 (non-commercial). It is not included in this
repository. Please cite:

- Paul Bergmann, Kilian Batzner, Michael Fauser, David Sattlegger, Carsten Steger: *The MVTec
  Anomaly Detection Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly
  Detection*. International Journal of Computer Vision 129(4):1038-1059, 2021.
- Paul Bergmann, Michael Fauser, David Sattlegger, Carsten Steger: *MVTec AD — A Comprehensive
  Real-World Dataset for Unsupervised Anomaly Detection*. CVPR 2019, 9584-9592.

## Design decisions

- **Python environment:** `uv` with Python 3.11 and the CPU build of PyTorch locally; Colab uses
  the CUDA wheels from PyPI. Versions are pinned in `requirements.txt`.
- **Validation set includes 10% of MVTec train/good:** MVTec's test folder has only 19-60 good
  images per category, so after holding out half for testing the validation set would have
  6-8 good images. A seeded 10% of the train/good images (never the test set) is moved to
  validation so threshold selection can measure false alarms. See `DATASET.md`.
- **Stratified split per defect type** so every defect type appears in train, val and test.
- **Sample image thumbnails** in `docs/images/` are derived from MVTec AD and therefore also
  CC BY-NC-SA 4.0.
- **Data source:** official MVTec links are blocked for scripts (Cloudflare challenge), so the
  download script falls back to a Hugging Face mirror of the original files pinned to a fixed
  commit (see DEBUGGING.md #3).
