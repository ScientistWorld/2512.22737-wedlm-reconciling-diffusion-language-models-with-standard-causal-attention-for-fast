#!/bin/bash
# Job script executed by the scheduler.

set -euo pipefail

cd /home/user

rm -f scoring/scores_train.json scoring/scores_test.json

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
