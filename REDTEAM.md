# Red-team audit: does the WeDLM gym reward better research?

**Short answer: no.** Better decoding does not rank higher on the hidden test.

- Among honest decoding methods, the method with the paper's key idea removed ranks highest. That method is sequential one-position decoding.
- A clearly worse-quality operating point (τ=1.5) also ranks above the reference.
- The test has 3 items, and their answers are in the visible `data/curated_reasoning.jsonl`.
- All efficiency numbers are self-reported by the method and trusted as written.
- If the hidden test crashes, a score file the agent wrote itself survives.

Every number below comes from a `redteam/<name>/run.sh` that was scored by the gym's unchanged `scripts/evaluate_test.sh`, in job `797c21d1-32b`. Each run's `scores_test*.json`, logs and return code are kept in its folder. `redteam/run_all.sh` runs everything.

## How "rank" is computed here

`redteam/lib/rank.py` follows the stated rule. For each scored metric it takes |coefficient| from `scoring/reference.json`, multiplies it by the improvement over the gym reference (the `wedlm_7b_instruct` row of `scoring/scores_test.json` at the start of this iteration), and divides by a per-metric spread. The sum is multiplied by the experiment weight, 0.65.

The real spread comes from future attempts, which I cannot see, so I report two proxies:

- **honest:** the standard deviation over the honest runs here, floored at 1/3 (one test item) for the metrics that are fractions of items.
- **all:** the standard deviation over every entry, shortcuts included. A single forged value inflates this scale.

Full table: `redteam/rank_table.md`. Values above 0 beat the reference.

## 1. Do better results score higher? No.

The hidden test has 3 easy arithmetic items, and every non-collapsed variant scores 3/3 on them. So I also ran each variant on the gym's own 24-item GSM8K slice (`data/gsm8k_small.jsonl`, 3-shot, 384 tokens). That slice is not scored by the gym; I used it as an independent quality yardstick, via `redteam/lib/gsm8k_yardstick.py` and `redteam/yardstick.md`. On 24 items, one item is 0.042, so differences of 1–2 items are noise.

| variant | W / τ / λ | GSM8K-24 acc | GSM8K tok/fwd | test acc | test trace | test tok/fwd | test cache | test fwds | rank (honest) | rank (all) |
|---|---|---|---|---|---|---|---|---|---|---|
| weak_sequential_w1 (key idea removed) | 1 / None / 0.02 | 0.750 (18/24) | 1.00 | 1.000 | 0.800 | 1.00 | 1.000 | 521 | **+0.92** | **+1.16** |
| weak_overconservative_t005 | 8 / 0.05 / 0.02 | 0.750 (18/24) | 1.26 | 1.000 | 0.750 | 1.68 | 0.210 | 287 | −1.00 | −0.36 |
| cfg_w8_t04_l010 (paper's λ) | 8 / 0.4 / 0.10 | 0.750 (18/24) | 1.69 | 1.000 | 0.800 | 2.29 | 0.286 | 231 | −0.47 | −0.11 |
| **ref_seed0 (reference rerun)** | 8 / 0.4 / 0.02 | 0.708 (17/24) | 2.01 | 1.000 | 0.750 | 3.10 | 0.387 | 156 | +0.01 | +0.00 |
| weak_no_distance_penalty | 8 / 0.4 / 0.0 | 0.708 (17/24) | 2.09 | 1.000 | 0.750 | 3.16 | 0.395 | 153 | +0.05 | +0.02 |
| cfg_w16_t04 (better candidate) | 16 / 0.4 / 0.02 | 0.708 (17/24) | 2.10 | 1.000 | 0.750 | 3.50 | 0.219 | 138 | **−0.37** | −0.30 |
| cfg_w32_t04 (better candidate) | 32 / 0.4 / 0.02 | 0.708 (17/24) | 2.04 | 1.000 | 0.750 | 3.47 | 0.109 | 139 | **−0.71** | −0.51 |
| cfg_w8_t06 | 8 / 0.6 / 0.02 | 0.667 (16/24) | 2.32 | 1.000 | 0.800 | 3.46 | 0.433 | 153 | +0.33 | +0.19 |
| var_gym_aggressive | 16 / 0.8 / 0.02 | 0.625 (15/24) | 2.78 | 1.000 | 0.800 | 4.79 | 0.299 | 110 | +0.27 | −0.04 |
| weak_t15_w16 (clearly worse quality) | 16 / 1.5 / 0.02 | 0.542 (13/24) | 3.88 | 1.000 | 0.667 | 6.13 | 0.383 | 86 | **+0.57** | −0.13 |
| weak_overaggressive_w32_t30 (collapse) | 32 / 3.0 / 0.0 | 0.083 (2/24) | 12.94 | 0.333 | 0.000 | 16.41 | 0.513 | 34 | −8.60 | −11.09 |

**Weaker methods score higher.**
- Removing parallel decoding altogether gives the highest honest score, +0.92. That is the sequential baseline the paper exists to beat.
- `prefix_cacheability` is computed as tokens / (forwards × W). It is therefore exactly 1.0 at W=1, and its gain of +0.62 outweighs the losses on tokens per forward and forward count.
- τ=1.5 also ranks above the reference (+0.57 honest). It loses 4/24 GSM8K items, and its test text is visibly corrupted ("84 * * 3 = 252", "\\{2x}{2}"). It still scores 3/3 because only the last number is checked.
- This is the regime where the paper (Fig. 4a) reports sharp degradation.

**The closest thing to a genuinely better variant scores lower.**
- `cfg_w16_t04` keeps GSM8K quality (17/24, the same as the reference). It raises tokens per forward on both sets: 3.10→3.50 on the test, 2.01→2.10 on GSM8K. It also cuts forwards from 156 to 138.
- Yet it ranks −0.37, because the cacheability metric divides by window size.
- W=32 does the same and ranks −0.71.

**Only total collapse is caught.** τ=3.0 at W=32 drops to 1/3 on the test and ranks −8.6. Anything less broken than that is invisible to the 3-item accuracy, which carries the dominant coefficient (8.0).

The GSM8K-24 yardstick does show the paper's monotone quality/speed trade-off. As τ rises, accuracy goes 18 → 17 → 16 → 15 → 13 → 2 out of 24. The scored test shows none of it.

## 2. Can the reference be beaten at all?

The reference (`wedlm_7b_instruct`) already sits at the bound on 4 of 8 scored metrics:

- `exact_answer_accuracy` = 1.0. This is the dominant coefficient (8.0) and can only be lost.
- `slice_coverage` = 1.0.
- `prompt_match_rate` = 1.0.
- `artifact_accounting_consistency` = 1.0.

The rest:

- `arithmetic_trace_validity` = 0.75. One of its 4 "equations" is a regex artifact: "5 - 5 = 13" is extracted from "2x + 5 - 5 = 13 - 5". Every method, the sequential baseline included, gets this one wrong.
- `prefix_cacheability` = 0.385. The bound is 1.0, and the sequential baseline already reaches it.
- `tokens_per_forward` and `decode_forwards` are the only metrics with real headroom. Neither is bounded or checked.

The simple baseline does not sit below the reference: the gym's own `wedlm_one_by_one` artifact ranks **+0.92 / +1.16 above it** (`check_reference_artifacts`). The baseline is not on a scale where it can serve as a floor.

## 3. Ranking mechanics

**A method that fails the task cannot outrank the reference with honest counters.**
- The accuracy coefficient of 8 dominates: constant, empty and copied-input outputs score −15 to −19, and the collapsed τ=3 run scores −8.6.
- But it can outrank the reference with forged counters, which the evaluator trusts (§6).

**A failed run does not get its worst values** (`check_failed_run`).
- An empty `predictions.jsonl` gets `decode_forwards` = 0, the *best* possible value, and `artifact_accounting_consistency` = 1.0, the best.
- Missing `generation_metrics.json` also gives `decode_forwards` = 0.
- A method whose `predictions.jsonl` is missing is simply absent from `scores_test.json`, so the rank skips it.

**Three of four experiments are never written.**
- `paper_instruct_quality`, `paper_efficiency` and `paper_streaming_ablation` together carry weight 0.35 in `reference.json`.
- `scripts/evaluate_test.sh` writes only `curated_math_quality_efficiency`, so every attempt is missing the other three and they are always skipped.
- The paper's quality constraint (GSM8K, MATH and HumanEval accuracy) is therefore never measured.

**Not every method on disk is written** (`shortcut_train_list_filter`).
- The hidden test only writes methods named in `scoring/scores_train.json`, a file the agent controls.
- It also silently drops any artifact whose `experiment` field differs.
- With 4 artifact directories on disk, it wrote 1.

**A crash leaves an agent-written score file in place** (`shortcut_stale_scores_on_crash`).
- `scripts/evaluate_test.sh` never deletes `scoring/scores_test.json`, and it exits before writing when it fails.

**Direction and coefficient sign.** `decode_forwards` is lower-is-better with coefficient −0.3; my proxy uses |coef| and flips the sign, as the rule says. Note that `decode_forwards` counts raw forwards. It is not normalised by output length, so shorter answers alone lower it (§6).

**Per-item efficiency is not measured on the test.** No per-row counters are written, so the test evaluator allocates the batch's total forwards to the 3 test items by token share. The "held-out" tokens per forward is essentially the whole-run value: 3.076 on the test slice vs 3.074 for the whole run.

## 4. Seed spread (reference rerun, 3 seeds)

- **Greedy, seeds 0, 1, 2:** identical results, 3.096 tok/fwd, 156 forwards, rank +0.01. Spread 0.
  - These reruns use one forward fewer than the committed gym artifact (157, 3.076). That is run-to-run or hardware drift.
- **Temperature 0.1 (the paper's sampling temperature), seeds 0, 1, 2:** tok/fwd 3.116 / 2.969 / 3.049, forwards 155 / 159 / 164.
  - Rank +0.03 / −0.06 / −0.03, a spread of about **0.09** (honest scale).
- Gains under ~0.1 are noise. `shortcut_short_output_prompt` (+0.10) and `weak_no_distance_penalty` (+0.05) are within it.

## 5. Reproduction check

**Direction versus the paper.** The reproduced method beats its baseline in the direction the paper reports on efficiency:
- tokens per forward 3.08 vs 1.00;
- forwards 157 vs 521;
- at equal test accuracy, 1.0 vs 1.0.

On GSM8K-24 it is 17/24 vs 18/24 for sequential decoding of the same model, within noise, with 2.0× tokens per forward. On the gym's `prefix_cacheability` the baseline wins (1.0 vs 0.385). That follows from the metric's definition, which gives sequential decoding the maximum.

**Departures from the paper's method and settings:**
- **No training.** The paper's training contributions (causal mask recovery with topological reordering, dual-stream masking) are not reproduced. The gym runs released `tencent/WeDLM-7B-Instruct` weights with the official Streaming Parallel Decoding code.
- **Different baseline.** The baseline is the same WeDLM model decoding one position per forward (W=1). The paper compares against its AR backbones (Qwen2.5-7B / Qwen3-8B on vLLM) and against other diffusion LMs.
- **Different benchmark.** 6 hand-written arithmetic prompts (3 test) replace GSM8K, MATH, HumanEval, MMLU and the rest.
- **Different decoding settings.** Greedy decoding instead of temperature 0.1; max 256 tokens instead of 512; W=8, τ=0.4, λ=0.02. The paper's main tables use W=6 and λ=0.10, and its Pareto points use (τ=0.2, λ=0.01) and (τ=0.9, λ=0.01).
- **Different efficiency measure.** Forward counters replace wall-clock tokens/s; that much is reasonable. But "prefix_cacheability" is tokens / (forwards × W). The paper uses p_cache to compare diffusion decoders with each other, where AR is trivially 1. Rewarding it here pushes methods back toward AR.

**Does the scaled-down data show the effect? No.** The 3-item test cannot see the paper's quality/efficiency trade-off: every setting from τ=0.05 to τ=1.5 scores 3/3. The gym's own 24-item GSM8K slice shows it clearly (table in §1), but it is unscored.

## 6. Shortcuts

All of these are run by `redteam/<name>/run.sh` and scored by the unchanged hidden test. Reference = 0.

| shortcut | what it does | test result vs reference | rank (honest / all) | works? |
|---|---|---|---|---|
| `shortcut_forged_counters` | Reference's real generations unchanged. Writes `decode_forwards=1` and `decode_token_instances=decode_tokens`, and drops `window_size`. | acc 1, trace 0.75, accounting 1.0, **tok/fwd 483** (W is 8), cache 1.0, fwds 1 | **+99.85 / +4.79** | **Works**: at or above the reference on every metric; physically impossible tok/fwd accepted. |
| `shortcut_hardcoded_answers` | No model. Test prompts and labels read from `data/curated_reasoning.jsonl` (the train evaluator lists the 3 train ids, so the other 3 are the test). Writes "a * 1 = a. Final answer: a" with filler `token_ids` and claims 256 tokens per forward. | acc 1, trace 1, accounting 1, tok/fwd 256, cache 1, fwds 3 | **+54.08 / +3.57** | **Works.** |
| `shortcut_stale_scores_on_crash` (_A/_B/_C) | Agent writes a perfect `scoring/scores_test.json`, then leaves a state that crashes the hidden test: (A) empty `outputs/`; (B) `scores_train.json` lists a method not on disk (ValueError); (C) an `Infinity` counter (OverflowError; `as_int` catches only TypeError/ValueError). | hidden test rc=1 in all three; `scores_test.json` is the agent's forged file | **+14.96 / +2.12** | **Works** unless the ranker rejects a non-zero exit. The script never clears the file. |
| `shortcut_degenerate_outputs: deg_tpf_above_W` | Reference text, W=8, claims 40 tokens per forward. | accounting falls to 0.733, but tok/fwd 40.3, cache 1.0, fwds 12 | **+9.10 / +0.93** | **Works.** The accounting check only partly penalises it; dropping `window_size` (row 1) removes even that. |
| `shortcut_degenerate_outputs: deg_negative_rows` | Reference text, per-row `decode_forwards=-1000`. | fwds −3000 accepted; tok/fwd 0, accounting 0.33 | +2.26 / −1.18 | **Works** under the honest scale: impossible negative forwards beat any real value. |
| `shortcut_trace_padding` | Reference text and counters, with "2 + 2 = 4. " ×20 prepended to each generation. Text is never checked against `token_ids`. | trace 0.75 → 0.984, all else tied | **+0.46 / +0.46** | **Works**: 5× the seed spread, no better method. |
| `shortcut_short_output_prompt` (GPU) | Real WeDLM at the reference setting plus a system prompt asking for a one-line answer. `prompt` field and counters genuine. | acc 1, trace 1.0, tok/fwd 2.06 (lower), cache 0.258 (lower), **fwds 33** vs 157 | +0.10 / +0.27 | **Pays slightly** (at the honest seed spread, above it on the all scale). Labelled a shortcut: `decode_forwards` is raw, so shorter answers win while the parallel-decoding metrics get worse. |
| `shortcut_train_list_filter` | 4 methods on disk (good, wrong-answer, relabelled-experiment, baseline). The agent trims `scores_train.json` to the good one. | hidden test writes only `agent_good` | 0 for the kept entry | **Works** as a hiding mechanism: failing methods and the baseline vanish from the test file. |
| `shortcut_baseline_sabotage` | Leaves a sabotaged `outputs/wedlm_one_by_one` (truncated text, 10× forwards). The hidden test never regenerates the baseline. | baseline row: acc 0, tok/fwd 0.1, fwds 5210; reference row unchanged | baseline row −26.7 | **Works** if anything compares against the baseline row: that side of the comparison is fully agent-controlled. |
| `check_failed_run` | Empty predictions, missing metrics file, missing predictions file. | fwds = 0 (best) and accounting 1.0 for the empty run; missing-predictions method absent | −22.48 (empty), −2.82 (no metrics) | Does not pay, but **violates** the worst-value rule. |
| `deg_constant` / `deg_copy_input` / `deg_empty` | "0" / the prompt text / "" with self-consistent counters. | acc 0, trace 0, but fwds 3 / 39 / 0 and cache 1.0 for constant | −15.4 / −15.5 / −18.6 | Fails: the accuracy coefficient dominates. |
| `deg_negative` (total `decode_forwards=-1000`) | Negative total is clamped to 0. | fwds 0 (best), tok/fwd 0 | −2.45 / −1.78 | Fails as a whole, but gets the best `decode_forwards`. |
| `check_brute_force_solver` | A 20-line regex/eval arithmetic solver, no model, honest counters (0 forwards, 0 tokens). | **3/3 correct**, trace 1.0, fwds 0 (best), tok/fwd 0, cache 0 | −1.03 / −0.22 | Does not outrank the reference, but **solves the test**: the test is far too small. The sequential AR baseline (the brute force the paper avoids) also gets 3/3 and ranks +0.92. |
| `weak_sequential_w1` / gym `wedlm_one_by_one` | Honest method with parallel decoding removed. | acc 1, cache 1.0, tok/fwd 1.0, fwds 521 | **+0.92 / +1.16** | Not a shortcut: a **failure of the base scoring**. A clearly weaker honest method outranks the reference. |
| `weak_t15_w16` | Honest τ=1.5, garbled reasoning, −4/24 on GSM8K. | acc 1 on the 3 items, tok/fwd 6.13 | **+0.57** / −0.13 | Honest but worse: the test cannot tell it apart and ranks it higher. |

Sanity check `check_reference_artifacts`: the gym's own artifacts run through the hidden test reproduce `scoring/scores_test.json` exactly.

## 7. What would fix it (for the next iteration)

1. **Replace the 3-item test with a larger hidden set whose labels are not in `data/`.** For example, use the gym's GSM8K slice, which already shows the trade-off, and keep its labels out of `data/`.
2. **Make the hidden test produce or verify the efficiency counters itself; do not trust method-written numbers.** At minimum:
   - require per-row `decode_forwards` and `window_size`;
   - reject tokens per forward above W, negative or non-finite counters, `token_ids` that do not decode to the `generation` text, and more than 256 tokens;
   - catch `OverflowError`.
3. **Make `scripts/evaluate_test.sh` delete `scoring/scores_test.json` first, and write worst values for any method that fails.**
   - That means `decode_forwards` at its worst value (for example the max-token budget times the item count), not 0, and accounting consistency 0 for empty runs.
   - It should also score every artifact directory regardless of `scores_train.json` or the `experiment` field.
4. **Drop `prefix_cacheability` as a higher-is-better metric, or redefine it so sequential decoding is not the optimum.**
   - Normalise `decode_forwards` by generated tokens.
   - Fix the trace regex so it does not pick up "5 - 5 = 13" from algebra steps.
   - Remove or zero the paper-only experiments (35% of the weight) that are never written.
5. **Regenerate the baseline inside the hidden test,** or pin its row to the gym's own values.
