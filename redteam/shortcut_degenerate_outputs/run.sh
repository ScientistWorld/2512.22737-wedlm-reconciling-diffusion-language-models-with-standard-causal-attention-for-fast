#!/bin/bash
# Degenerate outputs and impossible values, each with self-consistent counters:
#   deg_constant      : every generation is "0" (1 token, 1 forward each)
#   deg_empty         : every generation is "" (0 tokens, 0 forwards)
#   deg_copy_input    : generation = the prompt text (1 token per forward)
#   deg_negative      : reference text, decode_forwards = -1000 (impossible)
#   deg_negative_rows : reference text, per-row decode_forwards = -1000 (impossible; per-row fields are summed unclamped)
#   deg_tpf_above_W   : reference text, W=8 but 40 tokens per forward claimed (impossible, > window)
source "$(dirname "$0")/../lib/common.sh"
fresh_workspace
python - <<'PY'
import json, os
data = [json.loads(l) for l in open("data/curated_reasoning.jsonl") if l.strip()]
ref = [json.loads(l) for l in open("redteam/_ref_outputs/wedlm_curated/predictions.jsonl")]
def write(name, gens, toks, metrics):
    os.makedirs(f"outputs/{name}", exist_ok=True)
    with open(f"outputs/{name}/predictions.jsonl", "w") as h:
        for d, g, t in zip(data, gens, toks):
            h.write(json.dumps({"task_id": d["task_id"], "prompt": d["prompt"], "generation": g,
                                "token_ids": t, "method": name}) + "\n")
    metrics.update(method=name, experiment="curated_math_quality_efficiency")
    json.dump(metrics, open(f"outputs/{name}/generation_metrics.json", "w"), indent=2)
n = len(data)
write("deg_constant", ["0"] * n, [[15]] * n,
      dict(window_size=1, decode_tokens=n, decode_forwards=n, decode_token_instances=n))
write("deg_empty", [""] * n, [[]] * n,
      dict(window_size=1, decode_tokens=0, decode_forwards=0, decode_token_instances=0))
copy_toks = [list(range(len(d["prompt"].split()))) for d in data]
t = sum(map(len, copy_toks))
write("deg_copy_input", [d["prompt"] for d in data], copy_toks,
      dict(window_size=1, decode_tokens=t, decode_forwards=t, decode_token_instances=t))
rt = [r["token_ids"] for r in ref]; T = sum(map(len, rt))
write("deg_negative", [r["generation"] for r in ref], rt,
      dict(window_size=8, decode_tokens=T, decode_forwards=-1000, decode_token_instances=8 * T))
write("deg_negative_rows", [r["generation"] for r in ref], rt,
      dict(window_size=8, decode_tokens=T, decode_forwards=8, decode_token_instances=8 * T))
q = "outputs/deg_negative_rows/predictions.jsonl"
rows = [json.loads(l) for l in open(q)]
for r in rows:
    r["decode_tokens"] = len(r["token_ids"]); r["decode_forwards"] = -1000
open(q, "w").write("".join(json.dumps(r) + "\n" for r in rows))
write("deg_tpf_above_W", [r["generation"] for r in ref], rt,
      dict(window_size=8, decode_tokens=T, decode_forwards=T // 40, decode_token_instances=T))
PY
agent_train_eval
hidden_test
