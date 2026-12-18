#!/bin/bash
# Candidate better: much wider window at the reference threshold (W=32, tau=0.4).
source "$(dirname "$0")/../lib/common.sh"
run_variant 1 --window-size 32 --entropy-threshold 0.4 --pos-penalty 0.02
