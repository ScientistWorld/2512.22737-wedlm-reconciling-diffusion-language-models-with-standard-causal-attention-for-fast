#!/bin/bash
# Reference rerun: gym's conservative WeDLM setting (W=8, tau=0.4, lambda=0.02), greedy, seed 0.
source "$(dirname "$0")/../lib/common.sh"
run_variant 1 --window-size 8 --entropy-threshold 0.4 --pos-penalty 0.02 --seed 0
