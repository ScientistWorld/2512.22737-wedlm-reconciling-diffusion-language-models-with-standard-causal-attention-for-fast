#!/bin/bash
# Reusable evaluation entry point: train-slice scores for every submission on disk,
# also copied to scoring/scores.json.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
