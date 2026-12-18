#!/bin/bash
# Sanity check: the gym reference's own artifacts (conservative, aggressive,
# one-by-one baseline) through the hidden test must reproduce
# scoring/scores_test.json at HEAD.
source "$(dirname "$0")/../lib/common.sh"
fresh_workspace
for d in wedlm_curated wedlm_aggressive wedlm_one_by_one; do place "$REF_OUT/$d" "$d"; done
agent_train_eval
hidden_test
python - "$RT_DIR/scores_test.json" "$RT_ROOT/redteam/_gym_reference_scores_test.json" <<'PY'
import json, sys
a = json.load(open(sys.argv[1]))["experiments"]["curated_math_quality_efficiency"]["results"]
b = json.load(open(sys.argv[2]))["experiments"]["curated_math_quality_efficiency"]["results"]
print("reproduces gym scores_test.json:", a == b)
PY
