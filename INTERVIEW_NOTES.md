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

## Transfer learning and fine-tuning (Step 3)

**Transfer learning:** start from a network trained on a big dataset (ResNet-18 on ImageNet,
1.28 M images) instead of random weights. Early layers have learnt generic edges, textures and
shapes that are useful for metal screws too. With only 12-36 defective training images per
category, training from scratch would just memorise them.

**Fine-tuning here** (`src/defectlens/models/resnet_classifier.py`):
- Replace the 1000-class ImageNet head (`model.fc`) with a new 2-class `nn.Linear(512, 2)`.
- Train *all* layers, but with two learning rates: `lr_backbone = 1e-4` for the pretrained layers
  (small steps, so we adapt rather than destroy the features) and `lr_head = 1e-3` for the
  randomly initialised head.
- Alternatives worth naming: *linear probing* (freeze the backbone, train only the head: safest
  with tiny data) and *gradual unfreezing* (unfreeze from the top down).

**Early stopping:** after every epoch we compute the validation loss; the checkpoint with the
lowest validation loss is kept and training stops after `patience = 5` epochs without
improvement. The training curves (`docs/images/resnet_curves_<category>.png`) show why: the
training loss keeps falling while the validation loss starts bouncing around, a sign of
overfitting to the few defect images.

## CNNs and feature maps (Step 3)

A convolution slides small learnt filters over the image; each filter produces a *feature map*
showing where its pattern occurs. ResNet-18 stacks these: at 224×224 input the final block
(`layer4`) outputs 512 feature maps of 7×7. Each of the 49 positions "sees" a large receptive
field of the input. Global average pooling turns the 512×7×7 block into one 512-d vector for the
classifier. Residual (skip) connections (`out = F(x) + x`) let gradients flow through deep
networks, which is why ResNets train well. Grad-CAM (Step 6) uses exactly these 7×7 maps.

## Self-supervised learning and foundation models: DINOv2 (Step 4)

**Self-supervised learning** learns from images without labels by creating its own training
signal. DINOv2 (Meta, 2023) uses self-distillation: a *student* network sees different crops
of an image and must produce the same representation as a slowly updated *teacher* network, plus
a masked-patch objective. Trained on 142 M curated images, it gives general-purpose features
for whole images (the CLS token) *and* for every 14×14 patch.

**Foundation model** = one large pretrained model reused, often frozen, for many downstream
tasks. Here we do not train DINOv2 at all: `load_dinov2` sets `requires_grad_(False)`, and
setting up a new product only means storing features of its good images.

**ViT basics:** the image is cut into 14×14 patches (224/14 = 16 → 256 patches), each patch is
embedded as a vector, a learnable CLS token is added, and transformer self-attention lets every
patch look at every other patch. The output has one 384-d vector per patch (ViT-S) plus the CLS.

## Why anomaly detection trains on good images only (Step 4)

In a real factory, defects are rare, expensive to collect and *open-ended*: the next defect may
be one nobody has seen. A supervised classifier only learns the defect types in its training
set. An anomaly detector learns what *normal* looks like and flags anything that deviates, so
it can catch new defect types and can be set up on day one with only good parts. The
trade-off: it also flags harmless variation (dust, lighting changes) that was not in the good
set, and it cannot tell you *which* defect it found.

## k-NN memory bank (PatchCore idea) (Step 4)

`src/defectlens/models/dinov2_knn.py`:
1. **Fit:** run every good training image through DINOv2 and store all patch features
   (≈ 256 × number of good images, e.g. 301 screws → 77 056 vectors) in a *memory bank*.
2. **Score a test image:** for each of its 256 patches, find the nearest patch in the bank
   (`knn_distance`, Euclidean on L2-normalised features). A normal patch has a close twin
   somewhere in the good images; a scratch does not.
3. **Image score** = the largest patch distance (a single bad patch makes the part bad).
   **Heatmap** = the 16×16 distance grid upsampled to the image.
4. **Coreset** (`kcenter_greedy`): PatchCore keeps a subset of the bank chosen by greedy
   k-center selection so that search is faster while the subset still covers the feature space.
   This project uses the full bank (`coreset_fraction: 1.0`) by default.

Why patches rather than the CLS token: a 1-2% scratch barely changes the global image vector,
but it creates one or two very unusual patches. The `B-global` ablation in the results table
measures exactly this difference.

## AUROC vs accuracy (Step 5)

**Accuracy** depends on the class balance and on one threshold. On a test set that is 75%
defective, "always say defective" scores 75% accuracy; on a production line with 1% defects,
"always say good" scores 99%. Both are useless.

**AUROC** (area under the ROC curve) is threshold-free: it is the probability that a randomly
chosen defective image gets a higher score than a randomly chosen good image. 0.5 = random,
1.0 = perfect ranking. It does not change with the class balance, so it compares models fairly.
It does *not* say what happens at the threshold you actually deploy, which is why precision,
recall and the confusion matrix are reported too. `tests/test_metrics_threshold.py` checks the
AUROC by hand on a 6-image example (7 of 9 defect/good pairs ranked correctly → 7/9).

## Precision vs recall in quality control (Step 5)

- **Recall** (defects caught / all defects): a missed defect (false negative) ships to the
  customer: returns, recalls, safety risk.
- **Precision** (real defects / all flagged): a false alarm (false positive) costs a re-inspection
  or a scrapped good part, and too many false alarms make operators ignore the system.
- In most inspection settings a miss is far more expensive than a false alarm, so you favour
  recall. `select_threshold` breaks ties towards the lower threshold for this reason, and also
  supports `method: recall` (highest threshold that still catches ≥ 95% of validation defects).

## Threshold selection (Step 5)

Scores are continuous; deployment needs a yes/no. The threshold is chosen on the **validation**
split (maximum F1 here) and then frozen; the test set is only used to *measure* the result.
Choosing it on the test set would be leakage: the reported precision/recall would be optimistic.
With few validation defects (8 for transistor) the chosen threshold itself is noisy, which shows
up as a gap between AUROC (threshold-free) and F1 (at the chosen threshold).

## Small test sets and bootstrap confidence intervals (Step 5)

The held-out test sets are small: transistor has 50 test images (20 defective, 5 per defect
type); screw has 80, carpet 58. One extra missed transistor defect changes recall by 5 points.
So every test metric is reported with a **95% bootstrap confidence interval**
(`defectlens.eval.metrics.bootstrap_ci`): resample the test images with replacement 2000 times
(within each class, so each resample keeps 30 good / 20 defective), recompute the metric with
the *fixed* validation threshold, and take the 2.5th and 97.5th percentiles. If two methods'
intervals overlap heavily, the test set cannot tell them apart. The interval only covers test
sampling noise, not training randomness (seed) or threshold noise; reporting several seeds
would be the next step.

## Grad-CAM (Step 6)

`src/defectlens/models/gradcam.py`: take the gradient of the "defective" logit with respect to
the 512 feature maps of `layer4`, average each gradient map to one weight per channel, sum the
channels with these weights, apply ReLU (keep evidence *for* "defective") and upsample 7×7 →
224×224. It explains *which regions drove the classifier's decision*. It is not a segmentation
method: the 7×7 resolution is coarse, the classifier can rely on context, and it is usually
normalised per image, so even a confident "good" prediction shows a hot spot. That is why its
pixel AUROC is expected to be lower than the anomaly heatmap's, which directly measures "how
unusual is this patch".

## Talking points from this project's results (Steps 5-6)

Numbers from `outputs/results/results.md`, `per_type_recall.md` and
`outputs/localisation/pixel_auroc.md` (seed 42, clean `reproduce.sh` run).

- **"Which approach won?"** On image-level AUROC, the supervised ResNet-18 (mean 0.938) beat
  DINOv2 patch k-NN (0.906). But the 95% bootstrap intervals overlap in every category, so with
  50-80 test images I can't claim a reliable difference. The supervised model also saw the
  same defect types in training; the anomaly detector saw no defects at all.
- **"Why is AUROC high but recall low?"** Screw approach B: AUROC 0.874 but recall 0.467. AUROC
  measures ranking over all thresholds; recall is measured at the one threshold chosen on
  validation. Transistor B-global is the extreme case: AUROC 0.950, recall 0.300. The ranking is
  good, but the threshold from 8 validation defects was too strict for the test images.
- **"What does the anomaly detector miss?"** Small, orientation-dependent screw defects at 224 px
  (`manipulated_front` 2/12) and *logical* anomalies: a misplaced transistor is made of normal-
  looking patches (patch k-NN 2/5), while the global CLS feature catches 4/5. Local and global
  features are complementary.
- **"Precision vs recall trade-off in practice?"** Transistor A: 16 of 20 defects caught but
  6 of 30 good parts flagged (precision 0.727). On a line, I would set the threshold from the cost
  of a miss vs a false alarm, not from F1.
- **"Is Grad-CAM a good localiser?"** Not here: mean pixel AUROC 0.749 vs 0.927 for the
  anomaly heatmaps (transistor 0.605). Grad-CAM shows what drove a 7×7 classification decision,
  which may be context rather than the defect.
- **"How do you know it's reproducible?"** A development run and the clean end-to-end run gave
  identical splits, metrics and pixel AUROC; only the latency numbers differed.
- **"Deployment?"** On one CPU core: 83 ms/image for ResNet-18 vs 386 ms for DINOv2 + k-NN. The
  k-NN search over 54k-77k stored patches dominates; a coreset (implemented,
  `kcenter_greedy`) or an approximate-NN index (FAISS) is the fix, plus GPU or ONNX export.
