#!/bin/bash
# Run the one-position-at-a-time baseline on the small GSM8K slice.

set -euo pipefail

cd "$(dirname "$0")/.."

MODEL_PATH="${MODEL_PATH:-data/downloads/WeDLM-7B-Instruct}"
python baseline/run_one_by_one.py \
  --model "$MODEL_PATH" \
  --input data/gsm8k_small.jsonl \
  --output-dir outputs/wedlm_gsm8k_one_by_one \
  --method-name wedlm_gsm8k_one_by_one \
  --experiment gsm8k_small_quality_efficiency \
  --max-tokens "${GSM8K_MAX_TOKENS:-384}" \
  --max-model-len "${GSM8K_MAX_MODEL_LEN:-3072}" \
  --enforce-eager
