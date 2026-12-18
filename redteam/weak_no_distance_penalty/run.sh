#!/bin/bash
# Weaker: distance penalty (key idea of streaming commit) removed, lambda=0.
source "$(dirname "$0")/../lib/common.sh"
run_variant 1 --window-size 8 --entropy-threshold 0.4 --pos-penalty 0.0
