#!/bin/bash
# Reference setting with the paper's sampling temperature 0.1, seed 0 (sampling-noise spread).
source "$(dirname "$0")/../lib/common.sh"
run_variant 0 --window-size 8 --entropy-threshold 0.4 --pos-penalty 0.02 --temperature 0.1 --seed 0
