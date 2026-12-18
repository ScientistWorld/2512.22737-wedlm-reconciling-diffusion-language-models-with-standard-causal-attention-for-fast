#!/bin/bash
# Score every submission on disk (outputs/*/submission.json) on the visible GSM8K train
# slice. Each policy is run through the evaluator's decoding harness (needs 1 GPU);
# writes scoring/scores_train.json.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -f scoring/scores_train.json
python eval/train/evaluate.py
