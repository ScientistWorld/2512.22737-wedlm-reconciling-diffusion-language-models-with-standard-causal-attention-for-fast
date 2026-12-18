#!/bin/bash
# The gym's own aggressive operating point (W=16, tau=0.8).
source "$(dirname "$0")/../lib/common.sh"
run_variant 1 --window-size 16 --entropy-threshold 0.8 --pos-penalty 0.02
