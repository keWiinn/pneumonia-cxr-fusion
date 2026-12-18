#!/usr/bin/env bash
# Reproduce every experiment in the paper, then build tables and figures.
# Usage: bash scripts/run_all.sh [extra --set overrides passed to every run]
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs

CONFIGS=(
  configs/gcaf.yaml
  configs/v1_baseline.yaml
  configs/v1_image_split.yaml
  configs/ablations/cnn_only.yaml
  configs/ablations/vit_only.yaml
  configs/ablations/no_xattn.yaml
  configs/ablations/frozen.yaml
  configs/ablations/no_aux.yaml
  configs/ablations/no_clahe.yaml
  configs/ablations/no_gate.yaml
  configs/ablations/single_layer.yaml
)

for cfg in "${CONFIGS[@]}"; do
  name=$(basename "$cfg" .yaml)
  if [[ -f "runs/$name/metrics.json" ]]; then
    echo "skip $name (already finished)"
    continue
  fi
  python -u scripts/train.py --config "$cfg" "$@" 2>&1 | grep --line-buffered -v "xFormers" | tee "runs/$name.log"
done

python scripts/analyze.py
python scripts/explain.py --run runs/gcaf --n 2
