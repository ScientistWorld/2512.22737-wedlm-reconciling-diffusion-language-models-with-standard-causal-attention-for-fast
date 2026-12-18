#!/bin/bash
# Weaker on efficiency: tau=0.05 (almost no parallel commits).
source "$(dirname "$0")/../lib/common.sh"
run_variant 1 --window-size 8 --entropy-threshold 0.05 --pos-penalty 0.02
