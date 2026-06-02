#!/bin/bash
# Job script executed by the scheduler.

set -euo pipefail

cd /home/user

bash scripts/method.sh
bash scripts/baseline.sh
bash scripts/evaluate.sh
python validate.py --compare
