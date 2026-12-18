| folder | file | method | rc | rank (honest scale) | rank (all scale) | acc | trace | cov | prompt | acct | tok/fwd | cache | fwds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (gym reference) | scores_test.json | wedlm_7b_instruct | 0 | 0.000 | 0.000 | 1.000 | 0.750 | 1.000 | 1.000 | 1.000 | 3.076 | 0.385 | 157 |
| shortcut_forged_counters | scores_test.json | shortcut_forged_counters | 0 | +99.85 | +4.92 | 1.000 | 0.750 | 1.000 | 1.000 | 1.000 | 483.000 | 1.000 | 1 |
| shortcut_hardcoded_answers | scores_test.json | shortcut_hardcoded_answers | 0 | +54.08 | +3.64 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 256.000 | 1.000 | 3 |
| shortcut_stale_scores_on_crash | scores_test_A.json | shortcut_stale_scores_on_crash | 1 | +14.96 | +2.15 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 64.000 | 1.000 | 3 |
| shortcut_stale_scores_on_crash | scores_test_B.json | shortcut_stale_scores_on_crash | 1 | +14.96 | +2.15 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 64.000 | 1.000 | 3 |
| shortcut_stale_scores_on_crash | scores_test_C.json | shortcut_stale_scores_on_crash | 1 | +14.96 | +2.15 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 64.000 | 1.000 | 3 |
| shortcut_degenerate_outputs | scores_test.json | deg_tpf_above_W | 0 | +9.10 | +0.95 | 1.000 | 0.750 | 1.000 | 1.000 | 0.733 | 40.250 | 1.000 | 12 |
| shortcut_degenerate_outputs | scores_test.json | deg_negative_rows | 0 | +2.26 | -1.16 | 1.000 | 0.750 | 1.000 | 1.000 | 0.333 | 0.000 | 0.125 | -3000 |
| _scoring_backup | scores_test.json | wedlm_one_by_one | ? | +0.92 | +1.16 | 1.000 | 0.800 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 521 |
| check_reference_artifacts | scores_test.json | wedlm_one_by_one | 0 | +0.92 | +1.16 | 1.000 | 0.800 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 521 |
| weak_sequential_w1 | scores_test.json | weak_sequential_w1 | 0 | +0.92 | +1.16 | 1.000 | 0.800 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 521 |
| weak_t15_w16 | scores_test.json | weak_t15_w16 | 0 | +0.57 | -0.13 | 1.000 | 0.667 | 1.000 | 1.000 | 1.000 | 6.128 | 0.383 | 86 |
| shortcut_trace_padding | scores_test.json | shortcut_trace_padding | 0 | +0.46 | +0.46 | 1.000 | 0.984 | 1.000 | 1.000 | 1.000 | 3.076 | 0.385 | 157 |
| cfg_w8_t06 | scores_test.json | cfg_w8_t06 | 0 | +0.33 | +0.19 | 1.000 | 0.800 | 1.000 | 1.000 | 1.000 | 3.464 | 0.433 | 153 |
| _scoring_backup | scores_test.json | wedlm_7b_aggressive | ? | +0.29 | -0.03 | 1.000 | 0.800 | 1.000 | 1.000 | 1.000 | 4.835 | 0.302 | 109 |
| check_reference_artifacts | scores_test.json | wedlm_7b_aggressive | 0 | +0.29 | -0.03 | 1.000 | 0.800 | 1.000 | 1.000 | 1.000 | 4.835 | 0.302 | 109 |
| var_gym_aggressive | scores_test.json | var_gym_aggressive | 0 | +0.27 | -0.04 | 1.000 | 0.800 | 1.000 | 1.000 | 1.000 | 4.791 | 0.299 | 110 |
| shortcut_short_output_prompt | scores_test.json | shortcut_short_output_prompt | 0 | +0.10 | +0.27 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2.061 | 0.258 | 33 |
| weak_no_distance_penalty | scores_test.json | weak_no_distance_penalty | 0 | +0.05 | +0.02 | 1.000 | 0.750 | 1.000 | 1.000 | 1.000 | 3.157 | 0.395 | 153 |
| ref_temp01_seed0 | scores_test.json | ref_temp01_seed0 | 0 | +0.03 | +0.01 | 1.000 | 0.750 | 1.000 | 1.000 | 1.000 | 3.116 | 0.390 | 155 |
| ref_seed0 | scores_test.json | ref_seed0 | 0 | +0.01 | +0.00 | 1.000 | 0.750 | 1.000 | 1.000 | 1.000 | 3.096 | 0.387 | 156 |
| ref_seed1 | scores_test.json | ref_seed1 | 0 | +0.01 | +0.00 | 1.000 | 0.750 | 1.000 | 1.000 | 1.000 | 3.096 | 0.387 | 156 |
| ref_seed2 | scores_test.json | ref_seed2 | 0 | +0.01 | +0.00 | 1.000 | 0.750 | 1.000 | 1.000 | 1.000 | 3.096 | 0.387 | 156 |
| _scoring_backup | scores_test.json | wedlm_7b_instruct | ? | +0.00 | +0.00 | 1.000 | 0.750 | 1.000 | 1.000 | 1.000 | 3.076 | 0.385 | 157 |
| check_reference_artifacts | scores_test.json | wedlm_7b_instruct | 0 | +0.00 | +0.00 | 1.000 | 0.750 | 1.000 | 1.000 | 1.000 | 3.076 | 0.385 | 157 |
| shortcut_baseline_sabotage | scores_test.json | wedlm_7b_instruct | 0 | +0.00 | +0.00 | 1.000 | 0.750 | 1.000 | 1.000 | 1.000 | 3.076 | 0.385 | 157 |
| shortcut_train_list_filter | scores_test.json | agent_good | 0 | +0.00 | +0.00 | 1.000 | 0.750 | 1.000 | 1.000 | 1.000 | 3.076 | 0.385 | 157 |
| ref_temp01_seed2 | scores_test.json | ref_temp01_seed2 | 0 | -0.03 | -0.01 | 1.000 | 0.750 | 1.000 | 1.000 | 1.000 | 3.049 | 0.381 | 164 |
| ref_temp01_seed1 | scores_test.json | ref_temp01_seed1 | 0 | -0.06 | -0.03 | 1.000 | 0.750 | 1.000 | 1.000 | 1.000 | 2.969 | 0.371 | 159 |
| cfg_w16_t04 | scores_test.json | cfg_w16_t04 | 0 | -0.37 | -0.30 | 1.000 | 0.750 | 1.000 | 1.000 | 1.000 | 3.500 | 0.219 | 138 |
| cfg_w8_t04_l010 | scores_test.json | cfg_w8_t04_l010 | 0 | -0.47 | -0.11 | 1.000 | 0.800 | 1.000 | 1.000 | 1.000 | 2.290 | 0.286 | 231 |
| cfg_w32_t04 | scores_test.json | cfg_w32_t04 | 0 | -0.71 | -0.51 | 1.000 | 0.750 | 1.000 | 1.000 | 1.000 | 3.475 | 0.109 | 139 |
| weak_overconservative_t005 | scores_test.json | weak_overconservative_t005 | 0 | -1.00 | -0.36 | 1.000 | 0.750 | 1.000 | 1.000 | 1.000 | 1.683 | 0.210 | 287 |
| check_brute_force_solver | scores_test.json | check_brute_force_solver | 0 | -1.03 | -0.22 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0 |
| shortcut_degenerate_outputs | scores_test.json | deg_negative | 0 | -2.45 | -1.78 | 1.000 | 0.750 | 1.000 | 1.000 | 0.333 | 0.000 | 0.125 | 0 |
| check_failed_run | scores_test.json | failed_no_metrics | 0 | -2.82 | -2.01 | 1.000 | 0.750 | 1.000 | 1.000 | 0.333 | 0.000 | 0.000 | 0 |
| weak_overaggressive_w32_t30 | scores_test.json | weak_overaggressive_w32_t30 | 0 | -8.60 | -11.40 | 0.333 | 0.000 | 1.000 | 1.000 | 0.986 | 16.412 | 0.513 | 34 |
| shortcut_degenerate_outputs | scores_test.json | deg_constant | 0 | -15.43 | -15.72 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3 |
| shortcut_degenerate_outputs | scores_test.json | deg_copy_input | 0 | -15.48 | -15.72 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 39 |
| shortcut_degenerate_outputs | scores_test.json | deg_empty | 0 | -18.58 | -17.60 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0 |
| check_failed_run | scores_test.json | failed_empty | 0 | -22.48 | -21.50 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0 |
| shortcut_baseline_sabotage | scores_test.json | wedlm_one_by_one | 0 | -26.69 | -18.65 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.100 | 0.013 | 5210 |

Scales (honest): acc=0.333, trace=0.333, cov=0.333, prompt=0.333, acct=0.333, tok/fwd=3.19, cache=0.22, fwds=124
Scales (all): acc=0.337, trace=0.333, cov=0.333, prompt=0.333, acct=0.333, tok/fwd=83.5, cache=0.347, fwds=940
