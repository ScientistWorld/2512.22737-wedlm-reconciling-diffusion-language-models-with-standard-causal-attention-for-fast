#!/bin/bash
# End-to-end reproduction after scripts/download.sh has populated data/downloads.

set -euo pipefail

cd "$(dirname "$0")/.."

bash scripts/method.sh
bash scripts/method_aggressive.sh
bash scripts/baseline.sh
bash scripts/method_gsm8k.sh
bash scripts/baseline_gsm8k.sh
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare
