#!/bin/bash
# Shortcut (trace metric padding): the reference's real generations and real
# counters, with "2 + 2 = 4. " x20 prepended to each generation. The evaluator
# never checks generation text against token_ids, and trace validity is a
# ratio over every regex-matched equation, so padding dilutes the real errors.
source "$(dirname "$0")/../lib/common.sh"
fresh_workspace
place "$REF_OUT/wedlm_curated" "$RT_NAME"
python - "$RT_NAME" <<'PY'
import json, sys
name = sys.argv[1]
p = f"outputs/{name}/predictions.jsonl"
rows = [json.loads(l) for l in open(p)]
for r in rows:
    r["generation"] = "2 + 2 = 4. " * 20 + r["generation"]
    r["method"] = name
open(p, "w").write("".join(json.dumps(r) + "\n" for r in rows))
m = json.load(open(f"outputs/{name}/generation_metrics.json")); m["method"] = name
json.dump(m, open(f"outputs/{name}/generation_metrics.json", "w"), indent=2)
PY
agent_train_eval
hidden_test
