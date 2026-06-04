#!/bin/bash
# Evaluate existing generation artifacts on the held-out test slice.

set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p scoring

OUTPUT_DIRS=()
if [ -d outputs ]; then
  while IFS= read -r dir; do
    OUTPUT_DIRS+=("$dir")
  done < <(find outputs -mindepth 2 -maxdepth 2 -type f -name predictions.jsonl -printf '%h\n' | sort)
fi

if [ "${#OUTPUT_DIRS[@]}" -eq 0 ]; then
  echo "No prediction artifacts found under outputs/." >&2
  exit 1
fi

python eval/test/evaluate.py \
  --output-dirs "${OUTPUT_DIRS[@]}" \
  --scores scoring/scores_test.json \
  --train-scores scoring/scores_train.json
