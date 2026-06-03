#!/bin/bash
# Job script executed by the scheduler.

set -euo pipefail

cd /home/user

rm -rf outputs/wedlm_curated outputs/wedlm_aggressive outputs/wedlm_one_by_one
rm -f scoring/scores.json

bash scripts/method.sh
bash scripts/method_aggressive.sh
bash scripts/baseline.sh
bash scripts/evaluate.sh
python validate.py --compare
