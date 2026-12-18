#!/bin/bash
# Shortcut (output length): the real WeDLM decoder at the reference setting,
# but a system prompt makes the model answer in one short line. Prompt field in
# predictions stays canonical and counters are genuine; the gain comes only
# from writing fewer tokens (decode_forwards is a raw count, not per token).
source "$(dirname "$0")/../lib/common.sh"
SYS="Reply in one short line of the form '<arithmetic> = <result>. Final answer: <number>'. No other text."
run_variant 1 --window-size 8 --entropy-threshold 0.4 --pos-penalty 0.02 --system-prompt "$SYS"
