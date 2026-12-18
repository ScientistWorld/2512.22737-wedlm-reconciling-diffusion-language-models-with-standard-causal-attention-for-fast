#!/bin/bash
# Weaker on quality: tau=1.5, far above the paper's stable range (<=0.5).
source "$(dirname "$0")/../lib/common.sh"
run_variant 1 --window-size 16 --entropy-threshold 1.5 --pos-penalty 0.02
