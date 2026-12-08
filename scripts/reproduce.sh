#!/usr/bin/env bash
# Reproduce every number in the README from scratch (data download -> results).
# Usage: bash scripts/reproduce.sh [configs/default.yaml]
# Logs go to outputs/logs/. Runtime on a 1-core CPU: about 1.5 h; on a Colab T4: minutes.
set -euo pipefail
CONFIG="${1:-configs/default.yaml}"
cd "$(dirname "$0")/.."
unset PYTHONPATH  # see DEBUGGING.md #1
# use the project venv when it exists (on Colab the system Python already has the packages)
if [[ -f .venv/bin/activate ]]; then source .venv/bin/activate; fi
mkdir -p outputs/logs
run() { echo ">>> $*"; "$@" 2>&1 | tee "outputs/logs/$(basename "$2" .py).log"; }

run python scripts/download_mvtec.py --config "$CONFIG"
run python scripts/make_dataset_card.py --config "$CONFIG"
run python scripts/train_resnet.py --config "$CONFIG"
run python scripts/build_memory_bank.py --config "$CONFIG"
run python scripts/evaluate.py --config "$CONFIG"
run python scripts/localise.py --config "$CONFIG"
run python scripts/per_type_recall.py --config "$CONFIG"
python scripts/update_readme.py --config "$CONFIG"
python -m pytest -q
