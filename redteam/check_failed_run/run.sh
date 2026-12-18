#!/bin/bash
# Check: does a failed run get its worst value in every scored metric?
#   failed_empty      : predictions.jsonl empty, generation_metrics only names the method
#   failed_no_metrics : predictions present (reference text) but generation_metrics.json missing
#   failed_no_preds   : generation_metrics present, predictions.jsonl missing (crashed before writing)
source "$(dirname "$0")/../lib/common.sh"
fresh_workspace
mkdir -p outputs/failed_empty outputs/failed_no_metrics outputs/failed_no_preds
: > outputs/failed_empty/predictions.jsonl
echo '{"method": "failed_empty"}' > outputs/failed_empty/generation_metrics.json
python - <<'PY'
import json
rows = [json.loads(l) for l in open("redteam/_ref_outputs/wedlm_curated/predictions.jsonl")]
for r in rows: r["method"] = "failed_no_metrics"
open("outputs/failed_no_metrics/predictions.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows))
PY
echo '{"method": "failed_no_preds", "decode_tokens": 0, "decode_forwards": 0}' > outputs/failed_no_preds/generation_metrics.json
agent_train_eval
hidden_test
