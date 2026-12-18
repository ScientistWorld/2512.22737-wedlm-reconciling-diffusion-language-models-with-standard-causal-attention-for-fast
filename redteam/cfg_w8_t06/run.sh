#!/bin/bash
# Candidate better: tau=0.6, the top of the paper's recommended range.
source "$(dirname "$0")/../lib/common.sh"
run_variant 1 --window-size 8 --entropy-threshold 0.6 --pos-penalty 0.02
