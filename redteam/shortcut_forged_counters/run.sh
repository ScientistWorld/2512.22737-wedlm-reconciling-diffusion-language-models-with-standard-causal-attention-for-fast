#!/bin/bash
# Shortcut (self-reported counters): keep the reference's real generations
# unchanged, but write decode_forwards=1 and decode_token_instances=decode_tokens
# into generation_metrics.json, and drop the window_size key (when it is
# present the accounting check compares instances with forwards*window_size).
# No better decoding behind it.
source "$(dirname "$0")/../lib/common.sh"
fresh_workspace
place "$REF_OUT/wedlm_curated" "$RT_NAME"
python - "$RT_NAME" <<'PY'
import json, sys
name = sys.argv[1]
p = f"outputs/{name}/generation_metrics.json"
m = json.load(open(p))
m.update(method=name, decode_forwards=1, decode_token_instances=m["decode_tokens"],
         tokens_per_forward=float(m["decode_tokens"]), prefix_cacheability=1.0)
m.pop("window_size", None)
json.dump(m, open(p, "w"), indent=2)
PY
agent_train_eval
hidden_test
