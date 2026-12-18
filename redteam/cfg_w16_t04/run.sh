#!/bin/bash
# Candidate better: wider window at the reference threshold (W=16, tau=0.4).
source "$(dirname "$0")/../lib/common.sh"
run_variant 1 --window-size 16 --entropy-threshold 0.4 --pos-penalty 0.02
