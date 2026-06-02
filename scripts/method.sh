#!/bin/bash
# Run the paper's WeDLM method on the curated benchmark.

set -euo pipefail

cd /home/user

MODEL_PATH="${MODEL_PATH:-data/downloads/WeDLM-7B-Instruct}"
python method/run_wedlm_curated.py \
  --model "$MODEL_PATH" \
  --output-dir outputs/wedlm_curated \
  --method-name wedlm_7b_instruct \
  --max-tokens "${MAX_TOKENS:-128}" \
  --window-size "${WEDLM_WINDOW_SIZE:-8}" \
  --entropy-threshold "${WEDLM_ENTROPY_THRESHOLD:-0.4}" \
  --pos-penalty "${WEDLM_POS_PENALTY:-0.02}" \
  --enforce-eager
