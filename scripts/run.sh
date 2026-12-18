#!/bin/bash
# Current job: follow-up hardening checks (shortcut reruns, 64-lane noise rerun, stale-score check).
# The end-to-end reference reproduction is scripts/reproduce.sh.
set -uo pipefail
cd "$(dirname "$0")/.."
bash hardening/run_noise.sh
