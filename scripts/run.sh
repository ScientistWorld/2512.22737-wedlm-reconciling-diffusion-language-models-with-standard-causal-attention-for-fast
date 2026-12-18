#!/bin/bash
# End-to-end reproduction of the reference on 1 GPU (after scripts/download.sh):
# register the method, score it and the evaluator-owned baselines on the train slice
# and on the hidden test, validate. Hardening checks: hardening/run_hardening.sh and
# hardening/run_noise.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/reproduce.sh
