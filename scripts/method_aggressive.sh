#!/bin/bash
# Run a more aggressive WeDLM operating point on the curated benchmark.

set -euo pipefail

cd "$(dirname "$0")/.."

MODEL_PATH="${MODEL_PATH:-data/downloads/WeDLM-7B-Instruct}"
python method/run_wedlm_curated.py \
  --model "$MODEL_PATH" \
  --output-dir outputs/wedlm_aggressive \
  --method-name wedlm_7b_aggressive \
  --experiment curated_math_quality_efficiency \
  --input data/curated_reasoning.jsonl \
  --max-tokens "${MAX_TOKENS:-256}" \
  --window-size "${WEDLM_AGGRESSIVE_WINDOW_SIZE:-16}" \
  --entropy-threshold "${WEDLM_AGGRESSIVE_ENTROPY_THRESHOLD:-0.8}" \
  --pos-penalty "${WEDLM_AGGRESSIVE_POS_PENALTY:-0.02}" \
  --enforce-eager
