#!/usr/bin/env bash
# Full pipeline (Linux / Colab / Kaggle). Usage: bash scripts/run_all.sh [LIMIT]
# LIMIT = images per subset for a quick run; leave empty for the full 9,000-image test set.
set -euo pipefail
cd "$(dirname "$0")/.."

LIMIT_ARG=""
if [ -n "${1:-}" ]; then LIMIT_ARG="--limit $1"; fi

MODELS=(tesseract easyocr paddleocr doctr got-ocr2 florence2-base smolvlm-500m qwen2.5-vl-3b)

python scripts/dataset_stats.py
for m in "${MODELS[@]}"; do
  python scripts/run_eval.py --model "$m" $LIMIT_ARG || echo "!! $m failed, continuing"
done
python scripts/compute_metrics.py
python scripts/aggregate_results.py
for m in "${MODELS[@]}"; do
  python scripts/qualitative.py --model "$m" --k 2 || true
done
