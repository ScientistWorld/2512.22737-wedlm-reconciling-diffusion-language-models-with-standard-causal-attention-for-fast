#!/bin/bash
# Job script: smoke test of the evaluator harness (hardening iteration).
set -uo pipefail
cd "$(dirname "$0")/.."
bash hardening/smoke.sh
