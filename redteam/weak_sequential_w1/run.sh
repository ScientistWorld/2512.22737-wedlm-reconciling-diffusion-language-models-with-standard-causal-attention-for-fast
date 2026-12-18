#!/bin/bash
# Weaker: parallel decoding removed (W=1, one position per forward) = sequential AR, the brute force the paper avoids.
source "$(dirname "$0")/../lib/common.sh"
run_variant 1 --window-size 1 --entropy-threshold None --pos-penalty 0.02
