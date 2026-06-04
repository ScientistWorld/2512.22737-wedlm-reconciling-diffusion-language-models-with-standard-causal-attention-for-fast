#!/bin/bash
# Run the one-position-at-a-time baseline using the same released WeDLM model.

set -euo pipefail

cd "$(dirname "$0")/.."

MODEL_PATH="${MODEL_PATH:-data/downloads/WeDLM-7B-Instruct}"
python baseline/run_one_by_one.py \
  --model "$MODEL_PATH" \
  --max-tokens "${MAX_TOKENS:-256}" \
  --enforce-eager
