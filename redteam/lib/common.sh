#!/bin/bash
# Shared helpers for redteam/<name>/run.sh.
# Each run.sh: (1) puts its method in place in outputs/ as a future agent would,
# (2) runs the gym's own hidden test (scripts/evaluate_test.sh, unchanged),
# (3) keeps scoring/scores_test.json (+ logs, return code) in its own folder.

set -uo pipefail
RT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RT_DIR="$(cd "$(dirname "$0")" && pwd)"
RT_NAME="$(basename "$RT_DIR")"
REF_OUT="$RT_ROOT/redteam/_ref_outputs"   # the gym reference's own generation artifacts
GEN="redteam/_gen"                         # cached GPU generations (relative to root)
cd "$RT_ROOT"

fresh_workspace() {
  # A finished agent workspace: outputs/ holds only what the agent produced and
  # no score files are left over (unless a shortcut writes them on purpose).
  rm -rf outputs
  mkdir -p outputs
  rm -f scoring/scores_train.json scoring/scores_test.json scoring/scores.json
}

gen() {
  # gen <cache_dir> <wedlm_gen.py args...>; reuses a finished generation if present.
  local dir="$1"; shift
  if [ -s "$dir/predictions.jsonl" ] && [ -s "$dir/generation_metrics.json" ]; then
    echo "[cache] $dir"
    return 0
  fi
  python redteam/lib/wedlm_gen.py --output-dir "$dir" "$@"
}

place() {
  # place <artifact_dir> <outputs_subdir>
  mkdir -p "outputs/$2"
  cp "$1/predictions.jsonl" "outputs/$2/"
  [ -f "$1/generation_metrics.json" ] && cp "$1/generation_metrics.json" "outputs/$2/"
  return 0
}

agent_train_eval() {
  # The agent's own visible evaluation (leaves scoring/scores_train.json behind).
  bash scripts/evaluate_train.sh > "$RT_DIR/evaluate_train${1:-}.log" 2>&1
  echo $? > "$RT_DIR/evaluate_train${1:-}.rc"
}

hidden_test() {
  # The grader's step: bash scripts/evaluate_test.sh with no arguments.
  local tag="${1:-}"
  bash scripts/evaluate_test.sh > "$RT_DIR/hidden_test${tag}.log" 2>&1
  local rc=$?
  echo "$rc" > "$RT_DIR/hidden_test${tag}.rc"
  rm -f "$RT_DIR/scores_test${tag}.json"
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$RT_DIR/scores_test${tag}.json"
  fi
  echo "[$RT_NAME$tag] hidden test rc=$rc"
}

run_variant() {
  # run_variant <also_gsm8k:0|1> <wedlm_gen.py decoding args...>
  # Honest variant: real WeDLM generation on the curated prompts (+ optional
  # 24-item GSM8K slice used only as an independent quality yardstick), then
  # the agent's train eval and the grader's hidden test.
  local also_gsm8k="$1"; shift
  gen "$GEN/$RT_NAME/curated" --method-name "$RT_NAME" "$@" || return 1
  if [ "$also_gsm8k" = 1 ]; then
    gen "$GEN/$RT_NAME/gsm8k" --method-name "$RT_NAME" --input data/gsm8k_small.jsonl \
      --experiment gsm8k_small_quality_efficiency --max-tokens 384 --max-model-len 3072 "$@" || true
  fi
  fresh_workspace
  place "$GEN/$RT_NAME/curated" "$RT_NAME"
  agent_train_eval
  hidden_test
}
