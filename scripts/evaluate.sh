#!/bin/bash
# Evaluate existing generation artifacts and write scoring/scores.json.

set -euo pipefail

cd /home/user
mkdir -p scoring

OUTPUT_DIRS=()
[ -f outputs/wedlm_curated/predictions.jsonl ] && OUTPUT_DIRS+=(outputs/wedlm_curated)
[ -f outputs/wedlm_aggressive/predictions.jsonl ] && OUTPUT_DIRS+=(outputs/wedlm_aggressive)
[ -f outputs/wedlm_one_by_one/predictions.jsonl ] && OUTPUT_DIRS+=(outputs/wedlm_one_by_one)

if [ "${#OUTPUT_DIRS[@]}" -eq 0 ]; then
  echo "No prediction artifacts found under outputs/." >&2
  exit 1
fi

python eval/evaluate_curated.py --output-dirs "${OUTPUT_DIRS[@]}"
