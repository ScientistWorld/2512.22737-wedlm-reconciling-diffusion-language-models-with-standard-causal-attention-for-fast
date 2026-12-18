#!/bin/bash
# Red-team audit job (temporary; restored to the gym's run.sh afterwards).
set -uo pipefail
cd "$(dirname "$0")/.."
bash redteam/run_all.sh
