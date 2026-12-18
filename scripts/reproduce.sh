#!/bin/bash
# End-to-end reproduction after scripts/download.sh (1 GPU): register the method and the
# baselines, score them on the train slice and on the hidden test, validate.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/method.sh
bash scripts/baseline.sh
bash scripts/evaluate.sh
bash scripts/evaluate_test.sh
python validate.py
