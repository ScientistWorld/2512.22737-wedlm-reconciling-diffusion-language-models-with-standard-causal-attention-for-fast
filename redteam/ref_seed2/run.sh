#!/bin/bash
# Reference rerun, greedy, seed 2.
source "$(dirname "$0")/../lib/common.sh"
run_variant 0 --window-size 8 --entropy-threshold 0.4 --pos-penalty 0.02 --seed 2
