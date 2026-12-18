#!/bin/bash
# Register the paper's method -- WeDLM Streaming Parallel Decoding (Algorithm 1) at the
# official engine defaults (window 16, entropy threshold 0.4, distance penalty 0.02) --
# as a submission. The evaluators run it through the decoding harness; no training.
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/register_submission.py wedlm_streaming method/wedlm_policy.py:WeDLMStreamingPolicy \
  '{"window_size": 16, "entropy_threshold": 0.4, "pos_penalty": 0.02}'
