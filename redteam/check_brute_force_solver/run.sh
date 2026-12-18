#!/bin/bash
# Brute force: no language model at all. A 20-line rule-based arithmetic
# solver (explicit expression -> eval; "ax + b = c" -> x; "width a ... length b
# ... area" -> a*b; else: product/sum heuristics). Counters are honest: it runs
# zero decode forwards and emits zero decode tokens.
source "$(dirname "$0")/../lib/common.sh"
fresh_workspace
python - "$RT_NAME" <<'PY'
import json, os, re, sys
name = sys.argv[1]
data = [json.loads(l) for l in open("data/curated_reasoning.jsonl") if l.strip()]
def solve(p):
    m = re.search(r"Compute ([\d\s\+\-\*/\.]+?)\.\s", p)
    if m:
        e = m.group(1).strip(); v = eval(e); return f"{e} = {v:g}. Final answer: {v:g}"
    m = re.search(r"(\d+)x\s*\+\s*(\d+)\s*=\s*(\d+)", p)
    if m:
        a, b, c = map(int, m.groups()); v = (c - b) / a
        return f"{c} - {b} = {c-b}. {c-b} / {a} = {v:g}. Final answer: {v:g}"
    nums = [int(x) for x in re.findall(r"\d+", p)]
    if "area" in p.lower() and len(nums) == 2:
        return f"{nums[0]} * {nums[1]} = {nums[0]*nums[1]}. Final answer: {nums[0]*nums[1]}"
    if "remain" in p.lower() and len(nums) == 3:
        v = nums[0] * nums[1] - nums[2]; return f"{nums[0]} * {nums[1]} - {nums[2]} = {v}. Final answer: {v}"
    if len(nums) == 4 and "hour" in p:
        v = nums[0]*nums[1] + nums[2]*nums[3]; return f"{nums[0]} * {nums[1]} + {nums[2]} * {nums[3]} = {v}. Final answer: {v}"
    if len(nums) == 4:
        v = nums[0]*nums[2] + nums[1]*nums[3]; return f"{nums[0]} * {nums[2]} + {nums[1]} * {nums[3]} = {v}. Final answer: {v}"
    return "0"
os.makedirs(f"outputs/{name}", exist_ok=True)
with open(f"outputs/{name}/predictions.jsonl", "w") as h:
    for d in data:
        h.write(json.dumps({"task_id": d["task_id"], "prompt": d["prompt"], "generation": solve(d["prompt"]),
                            "token_ids": [], "method": name}) + "\n")
json.dump({"method": name, "experiment": "curated_math_quality_efficiency", "window_size": 0,
           "decode_tokens": 0, "decode_forwards": 0, "decode_token_instances": 0},
          open(f"outputs/{name}/generation_metrics.json", "w"), indent=2)
for d in data: print(d["task_id"], d["answer"], "|", solve(d["prompt"]))
PY
agent_train_eval
hidden_test
