#!/bin/bash
# End-to-end reproduction after scripts/download.sh has populated data/downloads.

set -euo pipefail

cd /home/user

bash scripts/method.sh
bash scripts/method_aggressive.sh
bash scripts/baseline.sh
bash scripts/evaluate.sh
