#!/bin/bash
# Paper's main-table distance penalty lambda=0.10 at W=8, tau=0.4.
source "$(dirname "$0")/../lib/common.sh"
run_variant 1 --window-size 8 --entropy-threshold 0.4 --pos-penalty 0.10
