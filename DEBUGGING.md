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

## 4. Background job chain waited forever

- **Symptom:** a shell job meant to start transistor training *after* the screw/carpet run
  ("wait while `pgrep -f '...train_resnet.py ... screw carpet'` finds a process") was still
  waiting 25 minutes after the screw/carpet run had finished; no transistor log existed.
- **Investigation:** `ps` showed no training process, but the waiting job's own command line
  contained the exact pattern string it was searching for.
- **Root cause:** `pgrep -f` matches against full command lines, including the `bash -c "…"`
  line of the waiter itself, so the condition was always true.
- **Fix:** killed the waiter and ran the steps sequentially in one job
  (`scripts/reproduce.sh` now runs everything in order without polling). Lesson: wait on a
  PID (`wait $pid`) instead of pattern-matching process names.

## 5. Validation loss vs validation AUROC disagreed (screw, approach A)

- **Symptom:** screw validation loss was very noisy (0.45 → 0.93 → 0.65 between epochs 7-9) and
  rose again later, while validation AUROC kept improving (0.86 → 0.90 at epoch 12).
- **Investigation:** `outputs/resnet/screw_history.csv`; the validation set has 23 defects, and
  with the class-weighted loss the model's defect probabilities become very confident.
- **Root cause:** cross-entropy punishes *confident* mistakes heavily (a few badly calibrated
  images dominate the mean), while AUROC only measures ranking. The model can rank better
  while becoming worse calibrated.
- **Decision:** kept early stopping on validation loss as specified (best epoch 7). This is
  noted as a trade-off: stopping on validation AUROC might have chosen a later epoch. It is not
  changed after looking at results, to avoid tuning on noise.

## 6. `reproduce.sh` failed immediately: `No module named 'defectlens'`

- **Symptom:** the first full `bash scripts/reproduce.sh` run stopped at the download step with
  `ModuleNotFoundError: No module named 'defectlens'`.
- **Investigation:** the script was started from a fresh, non-activated shell; `python` resolved
  to the system interpreter, not `.venv/bin/python` where the package is installed (editable).
- **Root cause:** the script assumed the caller had activated the venv.
- **Fix:** `reproduce.sh` activates `.venv` itself when it exists (Colab has no venv and uses the
  system Python, so the check is conditional).

## 7. Validation and test disagreed on transistor (patch vs global features)

- **Symptom (development run):** on transistor *validation*, DINOv2 patch k-NN had AUROC 0.905
  vs 0.735 for the global CLS feature; on the *test* split the order flipped (0.845 vs 0.950).
- **Investigation:** looked at the heatmaps (`docs/images/heatmaps_transistor.png`) and per-type
  scores. For `misplaced` (transistor rotated or missing) the patch heatmap stays cool: every
  14 px patch of a rotated transistor still looks like *some* normal patch, so the nearest-neighbour
  distance is small. The CLS token encodes the global layout, which is exactly what changed.
- **Root cause:** a *logical/structural* anomaly (right parts, wrong arrangement) vs local
  texture anomalies; plus tiny sets (8 validation defects, 2 of them `misplaced`), so the
  validation ranking of methods is very noisy.
- **Decision:** reported both variants honestly; did not switch the primary method after seeing
  test numbers (that would be selecting on the test set). Combining local and global scores is
  listed under next steps.
