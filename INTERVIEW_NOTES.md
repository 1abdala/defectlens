# Interview notes

Concepts behind DefectLens, explained with this project's own code and results. Updated after
every build step.

## Reproducibility (Step 1)

**What:** the same command + config + seed must give the same numbers.

**How here:** `src/defectlens/utils/seed.py::set_seed` seeds Python `random`, NumPy and PyTorch
(CPU and CUDA) and asks PyTorch for deterministic kernels; `seed_worker` re-seeds each
DataLoader worker. All hyperparameters and paths live in `configs/default.yaml`; scripts take
`--config`, and every results file records the config path and seed. Dependencies are pinned in
`requirements.txt`, and the dataset mirror is pinned to a git commit.

**Interview angle:** "Why can two runs still differ on GPU?" Some CUDA kernels (e.g. atomic
adds in backward passes) are non-deterministic; `torch.use_deterministic_algorithms(True,
warn_only=True)` warns when one is used. Different hardware/library versions can also change
floating-point results slightly, which is why the hardware is stated next to every timing.

## Data licensing (Step 1)

MVTec AD is CC BY-NC-SA 4.0: non-commercial use only, credit the authors, share derivatives
under the same licence. That is why the dataset is never committed (`data/` is in
`.gitignore`), a download script is provided instead, and the README cites the papers. For a
company project you would need a commercial licence or your own data.

## Data leakage (Step 2)

**What:** information from the evaluation data reaching the model during training or model
selection, which makes results look better than they will be in production.

**Where it could happen here:**
- MVTec only has defects in its `test` folder, so the supervised model *must* borrow test
  images. If the same image (or the same physical part) ended up in both training and test, the
  CNN could memorise it. `src/defectlens/data/split.py::make_splits` assigns each image to
  exactly one split, and `tests/test_split.py` checks it by uid *and* by file path, checks that
  every image is assigned exactly once, and that the memory bank of approach B never contains a
  val/test image.
- Choosing the decision threshold (or the epoch to stop at) on the test set is also leakage: it
  tunes the model to the test set. Both are chosen on `val`; `test` is only read by the final
  evaluation.
- Preprocessing statistics: we normalise with fixed ImageNet mean/std, not statistics computed
  over the whole dataset, so nothing about the test images leaks through normalisation.

**Limitation to mention:** MVTec images are separate parts, but we cannot rule out that two
images show near-identical parts (same batch, same lighting). A production split would group by
part/batch/day ("group split") to avoid that.

## Class imbalance (Step 2)

From `DATASET.md`: approach A's training set is ≈8.4 : 1 good:defect for screw and ≈10.4 : 1
for carpet. A classifier trained naively on that can reach ~90% training accuracy by always
answering "good", which is useless for inspection. Options: weight the loss by inverse class
frequency (used here), oversample defects with a `WeightedRandomSampler`, or collect more
defects. The test set has the *opposite* imbalance (≈75% defective, because MVTec's test folder
is defect-heavy), which is another reason to report AUROC, precision and recall instead of
accuracy (see later notes).

## Stratified splitting (Step 2)

Each defect type is split separately (12 screw test images per defect type). With a plain random
split, a rare defect type could end up entirely in training and never be tested, or entirely in
test and never be learnt.

## Preprocessing choices (Step 2)

- `cv2.INTER_AREA` when shrinking (1024×1024 → 224×224) averages pixels instead of skipping
  them, which avoids aliasing; masks use nearest-neighbour so they stay binary.
- Augmentation is applied to **training only**: val/test must reflect real inputs.
- Rotations use reflect padding: black corners would be a pattern that only exists in augmented
  images, and the model could learn it as a shortcut.
- Augmentations must be label-preserving. Flips/rotations are fine for screws (they lie at random
  angles) and carpet, but would be wrong for a category where orientation *is* the defect.
- Resizing to 224 px shrinks a 1024 px screw image 4.6×: a thin scratch can shrink to 1-2
  pixels. That is a real limit on what both models can detect and is discussed with the results.
