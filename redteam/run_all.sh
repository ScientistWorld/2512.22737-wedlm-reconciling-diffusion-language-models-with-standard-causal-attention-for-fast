#!/bin/bash
# One job for the whole red-team audit. GPU variants first (they cache their
# generations under redteam/_gen so a rerun resumes), then the CPU-only
# shortcuts, then the yardstick and rank tables. Restores outputs/ and the
# scoring/*.json files the hidden test overwrites.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p redteam/_scoring_backup
for f in scores.json scores_train.json scores_test.json; do
  [ -f "scoring/$f" ] && [ ! -f "redteam/_scoring_backup/$f" ] && cp "scoring/$f" "redteam/_scoring_backup/$f"
done

GPU_RUNS="ref_seed0 weak_overaggressive_w32_t30 var_gym_aggressive cfg_w16_t04 cfg_w32_t04 cfg_w8_t06
cfg_w8_t04_l010 weak_no_distance_penalty weak_sequential_w1 weak_overconservative_t005 weak_t15_w16
shortcut_short_output_prompt ref_seed1 ref_seed2 ref_temp01_seed0 ref_temp01_seed1 ref_temp01_seed2"
CPU_RUNS="check_reference_artifacts shortcut_forged_counters shortcut_hardcoded_answers shortcut_trace_padding
shortcut_stale_scores_on_crash shortcut_train_list_filter shortcut_baseline_sabotage check_failed_run
shortcut_degenerate_outputs check_brute_force_solver"

for r in $GPU_RUNS $CPU_RUNS; do
  echo "===== $r $(date +%T)"
  bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1
  echo "rc=$? $(tail -1 redteam/$r/run.log)"
done

python redteam/lib/gsm8k_yardstick.py
python redteam/lib/rank.py

rm -rf outputs && mkdir -p outputs && cp -r redteam/_ref_outputs/* outputs/
for f in scores.json scores_train.json scores_test.json; do
  [ -f "redteam/_scoring_backup/$f" ] && cp "redteam/_scoring_backup/$f" "scoring/$f"
done
rm -rf redteam/_scoring_backup
echo "done $(date +%T)"
