#!/bin/bash
# Register the baselines (same released model, same harness). The evaluators always score
# these three names with their own copy of the code (eval/<split>/baselines.py) and these
# settings, whatever is registered here; registering them only makes them visible in outputs/.
#   ar_decoding            sequential next-token decoding (what the paper accelerates)
#   blockwise_decoding     block-wise parallel decoding with stop-and-wait (paper Fig. 4c)
#   one_position_per_step  the paper's step-wise scheme for its quality tables (W=6, lambda=0.10)
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/register_submission.py ar_decoding baseline/policies.py:ARDecodingPolicy '{}'
python scripts/register_submission.py blockwise_decoding baseline/policies.py:BlockwiseDecodingPolicy \
  '{"block_size": 16, "entropy_threshold": 0.4, "pos_penalty": 0.02}'
python scripts/register_submission.py one_position_per_step baseline/policies.py:OnePositionPerStepPolicy \
  '{"window_size": 6, "pos_penalty": 0.10}'
