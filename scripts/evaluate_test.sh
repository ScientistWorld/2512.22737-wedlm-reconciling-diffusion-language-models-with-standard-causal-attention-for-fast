#!/bin/bash
# Hidden test: score every submission on disk (outputs/*/submission.json) on the hidden
# GSM8K split in eval/test/. Each policy is run through the evaluator's decoding harness
# (needs 1 GPU); failed or rule-breaking runs get the worst value in every metric.
# Writes scoring/scores_test.json.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -f scoring/scores_test.json
python eval/test/evaluate.py
