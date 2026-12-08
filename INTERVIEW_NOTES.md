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
