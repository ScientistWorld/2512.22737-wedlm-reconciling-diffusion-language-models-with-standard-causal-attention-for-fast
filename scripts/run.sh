#!/bin/bash
# Job script (hardening iteration): run every submission through the new hidden test
# and the train slice; see hardening/run_hardening.sh. A plain end-to-end
# reproduction of the reference is scripts/reproduce.sh.
set -uo pipefail
cd "$(dirname "$0")/.."
bash hardening/run_hardening.sh
