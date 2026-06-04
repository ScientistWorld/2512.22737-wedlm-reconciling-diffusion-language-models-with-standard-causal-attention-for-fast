#!/bin/bash
# Run the paper's WeDLM streaming decoder on a small GSM8K slice.

set -euo pipefail

cd "$(dirname "$0")/.."

MODEL_PATH="${MODEL_PATH:-data/downloads/WeDLM-7B-Instruct}"
python method/run_wedlm_curated.py \
  --model "$MODEL_PATH" \
  --input data/gsm8k_small.jsonl \
  --output-dir outputs/wedlm_gsm8k_small \
  --method-name wedlm_gsm8k_small \
  --experiment gsm8k_small_quality_efficiency \
  --max-tokens "${GSM8K_MAX_TOKENS:-384}" \
  --window-size "${GSM8K_WEDLM_WINDOW_SIZE:-8}" \
  --entropy-threshold "${GSM8K_WEDLM_ENTROPY_THRESHOLD:-0.4}" \
  --pos-penalty "${GSM8K_WEDLM_POS_PENALTY:-0.02}" \
  --max-model-len "${GSM8K_MAX_MODEL_LEN:-3072}" \
  --enforce-eager
