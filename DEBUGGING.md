# Debugging log

Real problems hit while building DefectLens, in the order they happened. Each entry: symptom →
investigation → root cause → fix.

## 1. NumPy C-extension import error in a fresh Python 3.11 venv

- **Symptom:** `import torch` failed with `ImportError: Importing the numpy C-extensions failed …
  _multiarray_umath.cpython-314-x86_64-linux-gnu.so`, even though the venv was Python 3.11.
- **Investigation:** the traceback paths pointed at a *Python 3.14* `site-packages` outside the
  venv. `echo $PYTHONPATH` showed the shell inherited a `PYTHONPATH` from another tool's
  environment on the server.
- **Root cause:** `PYTHONPATH` entries are searched before the venv's own `site-packages`, so a
  NumPy built for 3.14 shadowed the venv's NumPy.
- **Fix:** run every project command with `PYTHONPATH` unset (`unset PYTHONPATH`, or
  `env -u PYTHONPATH`). Lesson: when a package "looks installed but is the wrong build",
  print `module.__file__` / check `sys.path` before reinstalling anything.

## 2. CPU-only install silently became a 5.8 GB CUDA install

- **Symptom:** the venv grew to 5.8 GB and `torch.__version__` was `2.15.0+cu132` on a machine
  with no GPU.
- **Investigation:** torch was first installed from the PyTorch CPU index, but a *second*
  `pip install timm …` resolved `torch` again from PyPI, whose Linux wheels bundle CUDA
  (`nvidia-*` packages and `triton` appeared in the install log).
- **Root cause:** dependency resolution in a separate command does not remember which index a
  package originally came from.
- **Fix:** rebuilt the venv and installed everything in **one** resolver run with
  `uv pip install --torch-backend cpu …` → `torch 2.15.0+cpu`, venv 1.4 GB.

## 3. Official MVTec AD download links blocked for scripts

- **Symptom:** the old `mydrive.ch` links (still used by many tutorials and by anomalib)
  return HTTP 404; the new `mvtec-datasets.com/…/<category>.tar.xz` links return HTTP 403 with
  an HTML page.
- **Investigation:** response headers showed `server: cloudflare` and `cf-mitigated: challenge`,
  i.e. a JavaScript browser check that `curl`/`urllib` cannot pass.
- **Root cause:** MVTec moved downloads behind a form plus a bot challenge.
- **Fix:** `scripts/download_mvtec.py` still tries the official URL first, then falls back to a
  Hugging Face mirror of the original files (`foersben/mvtec-ad`) **pinned to commit
  `c75b396…`** so everyone downloads identical bytes. The mirror is allowed by the dataset's
  CC BY-NC-SA 4.0 licence (share-alike, attribution). After download the script verifies the
  folder layout and that every defective image has a mask, and per-category counts were checked
  against the 15-category table (e.g. screw: 320 train/good, 41 test/good, 119 test defects).
