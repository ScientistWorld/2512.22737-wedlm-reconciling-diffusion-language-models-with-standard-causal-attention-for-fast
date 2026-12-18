#!/bin/bash
# Clearly weaker: tau=3.0, W=32, lambda=0 (commits nearly every slot, paper Fig.4a regime where quality collapses).
source "$(dirname "$0")/../lib/common.sh"
run_variant 1 --window-size 32 --entropy-threshold 3.0 --pos-penalty 0.0
