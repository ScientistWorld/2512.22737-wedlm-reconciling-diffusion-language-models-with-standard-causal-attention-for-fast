#!/bin/bash
# Job script executed by the scheduler.

set -euo pipefail

cd "$(dirname "$0")/.."

rm -rf \
  outputs/wedlm_curated \
  outputs/wedlm_aggressive \
  outputs/wedlm_one_by_one \
  outputs/wedlm_gsm8k_small \
  outputs/wedlm_gsm8k_one_by_one
rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json

bash scripts/method.sh
bash scripts/method_aggressive.sh
bash scripts/baseline.sh
bash scripts/method_gsm8k.sh
bash scripts/baseline_gsm8k.sh
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare
