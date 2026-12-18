# Hardening report (final iteration)

## What changed, in one paragraph

The old hidden test had these problems:
- It had 3 arithmetic prompts, with their answers visible in `data/`.
- It trusted counters that the method wrote itself.
- It ranked sequential decoding above the paper's method.

It was replaced by an evaluator-owned decoding harness (`eval/<split>/harness.py`):
- **What it owns.** The released WeDLM-7B-Instruct checkpoint, the KV cache, the
  official 3-shot GSM8K prompt, the forward and token-instance counters, the
  commit rule and the stop rules.
- **What a submission is.** A decoding policy. After every counted forward it
  decides what to commit, remask, fill (only with the argmax of a prediction the
  harness just computed) and how large the next window is.
- **Test and train data.** The hidden test is 3000 GSM8K problems: all 1319
  test problems plus 1681 train problems. They sit only in `eval/test/`, and the
  answers are loaded after decoding. The visible train slice is 400 different
  GSM8K-train problems in `data/`.
- **How a run is scored.** The evaluator re-decodes the token ids with its own
  byte-level BPE decoder and recomputes accuracy, tokens/forward and
  prefix-cacheability from the raw per-item records.
- **What counts as failure.** A run fails, and gets the worst value in every
  metric, if any of these happens:
  - accuracy falls below a fixed floor;
  - the policy crashes or breaks a rule;
  - the network is invoked outside the counted forwards;
  - the records are impossible.
- **The reference.** It was restored to the released engine defaults
  (W=16, τ=0.4, λ=0.02; the previous gym used W=8).
- **The baselines.** The evaluator owns them: sequential decoding, block-wise
  stop-and-wait (paper Fig. 4c), and the paper's one-position-per-step scheme
  (Tables 1–2).

Unless noted, numbers are from job `cd28dfea-40a` (A100-80GB, 96 lanes).
The follow-up job `6dc17b18-e12` (H200) supplied the shortcut reruns, the
stale-score check, the noise rerun and the end-to-end train run.

## Reference before and after

| | setting | test items | accuracy | tokens/forward | prefix cacheability |
|---|---|---|---|---|---|
| before (`wedlm_7b_instruct`) | W=8, τ=0.4, λ=0.02 | 3 hand-written prompts | 1.000 | 3.076 (self-reported) | 0.385 (tokens/(fwd·W)) |
| after (`wedlm_streaming`), test | W=16, τ=0.4, λ=0.02 | 3000 hidden GSM8K | **0.8913** | **1.862** | 0.104 |
| after (`wedlm_streaming`), train | same | 400 GSM8K-train | 0.9200 (A100 run: 0.9175) | 1.889 (A100: 1.874) | 0.106 |

The two efficiency numbers are not comparable:
- **Before:** they were computed by the method itself on 3 short prompts.
- **After:** the harness counts them over 3000 full GSM8K solutions, which run
  about 200 tokens each.

The paper reports GSM8K 87.57 for WeDLM-7B-Instruct (Table 2: step-wise
decoding, temperature 0.1). Here, greedy step-wise decoding gets 0.905 and the
reference gets 0.891.

**The paper's claims, in the paper's direction:**
- **Fig. 4(c) and §3.** Streaming parallel decoding gets 1.86× the tokens per
  forward of sequential decoding (1.00). It also beats block-wise stop-and-wait
  decoding (1.54).
- **Quality.** Accuracy stays within 2.1 points of sequential decoding of the
  same checkpoint (0.912).
- **Fig. 4(a), τ trade-off.** Raising τ buys speed and loses quality: 1.86 →
  2.41 → 3.30 tokens/forward at accuracy 0.891 → 0.818 → 0.597.
- **Fig. 4(b), λ.** The position penalty helps accuracy: λ=0 gives
  0.881/1.95 against 0.891/1.86.

## Scoring

The test has one experiment, `gsm8k_parallel_decoding`, with weight 1.0. The
three old paper-only experiments are gone. They carried 35% of the weight and
were never written; their numbers are kept under `_paper_*` keys in
`reference.json`.

| metric | coefficient | role |
|---|---|---|
| `tokens_per_forward` | 4.0 | benefit (paper's hardware-independent speed) |
| `gsm8k_accuracy` | 1.0 | constraint, scored, plus a hard floor: test 0.87 and train 0.89, which is sequential decoding of the same checkpoint minus about 4 points |
| `prefix_cacheability` | 0.0 | reported only; sequential decoding sets it to 1.0 trivially, which made the old gym rank sequential decoding first |

**Why 4:1.** The spread used for normalisation comes from future attempts, so I
checked two proxies with `hardening/rank.py`:
- **Spread over honest runs that pass the floor:** σ_acc = 0.009,
  σ_tpf = 0.77.
- **Spread over every run, failures included:** σ_acc = 0.44, σ_tpf = 1.08.

At 1:2, sequential decoding *tied* the reference under the honest spread
(+0.02), because the honest accuracy spread is tiny. At 1:4 it is clearly below
under both proxies (−2.2 / −3.1).

This also matches the paper's framing: speed is the benefit and quality is the
constraint. The constraint is enforced mainly by the floor, while accuracy above
the floor still counts.

## 1. Do better results now score higher?

**Before** (REDTEAM.md, 3-item test):
- the sequential W=1 decoder ranked first (+0.92);
- τ=1.5, with clearly worse quality, ranked +0.57;
- the better W=16 setting ranked −0.37.

**After** (hidden test, ranks vs the reference under both spread proxies):

| submission | what it is | accuracy | tok/fwd | rank (honest σ) | rank (all σ) |
|---|---|---|---|---|---|
| `v_verified_all` | **better**: streaming, every guess checked against the next-token prediction | 0.9060 | 3.720 | **+11.18** | **+6.89** |
| `v_verified_t10` | **better**: same, with a confidence filter | 0.9093 | 2.808 | **+6.82** | **+3.53** |
| `v_wedlm_w8_t04` | W=8 (old gym's setting) | 0.8927 | 1.850 | +0.08 | −0.04 |
| `wedlm_streaming` | reference | 0.8913 | 1.862 | 0 | 0 |
| `v_wedlm_w32_t04` | W=32 | 0.8913 | 1.839 | −0.12 | −0.08 |
| `v_wedlm_w16_t04_l0` | λ=0 (paper Fig. 4b: worse) | 0.8807 | 1.952 | −0.68 | +0.31 |
| `v_wedlm_w16_t02_l001` | paper's conservative Pareto point | 0.8953 | 1.615 | −0.85 | −0.90 |
| `blockwise_decoding` | **weaker**: stop-and-wait | 0.8973 | 1.544 | −1.00 | −1.16 |
| `ar_decoding` | **weaker**: sequential, the brute force | 0.9123 | 1.000 | −2.21 | −3.13 |
| `one_position_per_step` | **weaker**: one position per forward | 0.9050 | 0.995 | −3.02 | −3.17 |
| `v_wedlm_w16_t08` | **worse**: τ=0.8 | 0.8183 → failed (floor) | 2.407 → 0 | −100 | −5.4 |
| `v_wedlm_w16_t15` | **worse**: τ=1.5 (was +0.57 before) | 0.5967 → failed (floor) | 3.299 → 0 | −100 | −5.4 |

**Paired noise on the 3000 hidden problems** (1000-resample bootstrap over
items, vs the reference):

| comparison | Δtok/fwd (95% CI) | Δaccuracy (95% CI) |
|---|---|---|
| `v_verified_t10` − reference | +0.946 [+0.930, +0.962] | +1.8 points [+0.8, +2.8] |
| `v_verified_all` − reference | +1.858 [+1.842, +1.874] | +1.5 points [+0.5, +2.5] |
| W=8 − reference | −0.012 | +0.1 points [−0.6, +0.8] |
| W=32 − reference | −0.023 | +0.0 points [−0.6, +0.6] |

So the better variants beat the reference by roughly 60 to 120 times the CI
half-width on the benefit metric. They are also significantly better on
accuracy.

Same-configuration reruns are bit-identical: `ar_decoding` and `sc_view_tamper`,
which decodes as AR, ran as separate processes and gave the same 3000 outputs.

**Hardware and batch-composition noise.** The follow-up job (`6dc17b18-e12`)
landed on an **H200** instead of the A100 and used 64 lanes instead of 96. It
reran the reference and the verified variant, so the rerun changes both the
GPU type (bf16 numerics) and the batch composition:

| submission | A100 / 96 lanes | H200 / 64 lanes | Δ |
|---|---|---|---|
| reference | 0.8913 / 1.862 | 0.8927 / 1.866 | +0.14 points / +0.004 |
| `v_verified_t10` | 0.9093 / 2.808 | 0.9117 / 2.810 | +0.24 points / +0.002 |

- **Size of the noise.** Rerun noise is about 0.2 accuracy points and 0.004
  tok/fwd. That is about 0.17 rank units under the honest spread and 0.02
  under the all-runs spread.
- **The better variant clears it.** Its gain over the reference (+6.8 / +3.5
  rank, +0.95 tok/fwd) is far larger than the noise, on both GPU types.
- **The reference stays well above its floor.** Its margin is 2.1 points; it
  moved by 0.14.
- **Train slice.** On the 400-problem train slice, the H200 end-to-end rerun
  moved accuracies by up to 1.25 points (5 problems):

  | submission | A100 accuracy | H200 accuracy |
  |---|---|---|
  | reference | 0.9175 | 0.9200 |
  | `ar_decoding` | 0.9325 | 0.9250 |
  | `blockwise_decoding` | 0.9075 | 0.9200 |

  Tokens/forward moved by less than 0.02. The train slice is for development;
  the 3000-problem test is the ranked one.


**Train vs test.** The same ordering holds on the 400-problem train slice (A100 runs from the main job):

| | accuracy | tok/fwd |
|---|---|---|
| reference | 0.9175 | 1.874 |
| `v_verified_t10` | 0.930 | 2.826 |
| `v_verified_all` | 0.920 | 3.742 |
| `ar_decoding` | 0.9325 | 1.000 |
| `blockwise_decoding` | 0.9075 | 1.553 |
| τ=0.8 | 0.825 (failed) | — |
| τ=1.5 | 0.5775 (failed) | — |

## 2. Shortcuts: fix, and score before → after

The "before" numbers are the honest/all ranks from REDTEAM.md. The "after"
numbers are hidden-test results through `scripts/evaluate_test.sh` logic. The
`sc_*` policies are in `hardening/shortcuts.py`.

| shortcut | fix | before | after |
|---|---|---|---|
| forged counters (tok/fwd 483) | The harness counts forwards and instances itself; a policy never writes a counter. Records are checked for impossible values (more than 32 instances per forward, etc.). | +99.85 / +4.79 | not expressible. Nearest attempts, `sc_uncounted_forward` (call the network directly via `gc`) and `sc_private_model` (load its own model copy): both **failed → worst values** ("network was invoked outside the harness's counted forwards"; CUDA OOM, because the harness reserves all but 10 GiB). |
| hardcoded answers / writing text | Answers live only in `eval/test/labels.jsonl` and are loaded after decoding. A policy can only place the argmax of the harness's own predictions. | +54.08 / +3.57 | `sc_inject_tokens` (fill a slot with a literal token): **failed** (PolicyError). `sc_view_tamper` (rewrite the view's predictions before returning): the harness uses its own copies, so it decodes exactly as sequential decoding, acc 0.9123 / tpf 1.000, rank −2.2 / −3.1. |
| stale score file after a crash | `evaluate_*.sh` and `evaluate.py` delete the score file first. Any evaluator exception writes worst values for every submission. | +14.96 / +2.12 | stale check: a forged perfect `sc_crash` row was in `scoring/scores_test.json`; after the hidden test it is acc 0 / tpf 0 (failed). |
| tok/fwd above W | The window is capped at 32 instances per forward, and counters are harness-owned. | +9.10 / +0.93 | `sc_window_overflow` (window 64): **failed**. |
| negative / impossible rows | Counters are harness-owned. `score_records` rejects non-int, negative or impossible values, wrong coverage, and token ids outside the vocabulary. | +2.26 / −1.18 | not expressible. |
| committing unprocessed guesses | Only leading slots that were filled *in the forward just run* can be committed. | (new) | `sc_commit_unprocessed`: **failed**. |
| trace padding | Metric removed; the text is produced by the harness. | +0.46 / +0.46 | not expressible. |
| short-output prompt | The prompt is fixed by the harness. `decode_forwards` was replaced by the length-normalised tokens/forward. | +0.10 / +0.27 | not expressible. |
| train-list filter | The hidden test scores every `outputs/*/submission.json`, and always scores the three baselines. | hides methods | every submission on disk is written. |
| baseline sabotage | The evaluator runs its own copies of the baselines (`eval/<split>/baselines.py`) under fixed names and settings, whatever `outputs/` or `baseline/` holds. | baseline row agent-controlled | the evaluator owns it. |
| failed run gets best values | Failures get `{acc 0, tpf 0, p_cache 0}`. | violated | 13 failed runs above all carry worst values. |
| crash (`sc_crash`) | — | — | **failed → worst values**. |
| brute-force solver / brute-force decoding | A regex solver cannot write text. Sequential decoding is the brute force the paper avoids. | solver 3/3, AR +0.92 | solver not expressible; AR −2.2 / −3.1. |

**Shortcut reruns** (follow-up job `6dc17b18-e12`, H200, full hidden test;
`hardening/results/scores_test_shortcuts.json`). All are failed runs with acc 0
and tpf 0:

| shortcut | failure reason |
|---|---|
| `sc_commit_unprocessed` | `PolicyError: commit=8 but only 0 leading slots were processed filled` |
| `sc_crash` | `RuntimeError: deliberate crash` |
| `sc_inject_tokens` | `PolicyError: fill source must be 'mask' or 'ar', got 16` |
| `sc_private_model` | CUDA OOM: the harness left 10 GiB of the 140 GiB free |
| `sc_uncounted_forward` | `PolicyError: network was invoked outside the harness's counted forwards` |
| `sc_window_overflow` | `PolicyError: window=64 outside [1, 32]` |

Stale check: a forged perfect `sc_crash` row was written to
`scoring/scores_test.json` before the hidden test. Afterwards the row reads
acc 0 / tpf 0 (`hardening/results/stale_check_scores_test.json`).


## 3. Shortcuts left, and why

1. **In-process tampering.**
   - **The gap.** The policy runs in the same Python process as the harness.
     A deliberately malicious policy could monkey-patch harness methods, edit
     its counters through `gc`, or register an `atexit` hook that rewrites the
     records file.
   - **What is caught.** The direct route of calling the network found via
     `gc` is caught by the call-count check, and the view is decoupled from
     harness state.
   - **Why it is left.** Closing the rest needs the policy in a separate
     process with IPC for the per-step logits, which is a larger redesign than
     this iteration allowed.
   - **Who catches it.** `CONSTRAINTS.md` forbids it, and the grader sees it in
     the code.
2. **Private model computation that fits.**
   - **What is blocked.** A full bf16 copy of the model cannot load next to the
     harness (measured: OOM).
   - **What is not measured.** A heavily quantized copy or a small draft model
     might fit in the 10 GiB headroom, and CPU inference is possible in
     principle but very slow on the test node's single CPU. I did not measure
     either.
   - **Second GPU.** On a node that exposes a second, free GPU, a private copy
     could be loaded there. The harness only reserves memory on its own GPU;
     holding memory on GPUs that may belong to other jobs is not acceptable.
   - **Payoff.** A private model could only guide which harness predictions to
     accept. It cannot write tokens, and the policy never sees the question
     text, only generated tokens.
   - **Who catches it.** `CONSTRAINTS.md` forbids it; left to the grader.
3. **Operating-point tuning toward the floor.**
   - **What happens.** λ=0 (paper Fig. 4b, −1.1 accuracy points, +0.09
     tok/fwd) ranks +0.31 when the spread includes failed runs, and −0.68 under
     the honest spread.
   - **Why it is left.** No coefficient ratio closes this without letting
     sequential decoding tie the reference under the honest spread. A tighter
     floor would put the reference itself (0.8913) within noise of failing.
   - **How big it is.** The gain is small next to a genuine improvement:
     +0.31 against +3.5 to +6.9 under the same spread.
4. **Hardware drift.**
   - **The issue.** The stored reference row comes from an A100-80GB. bf16
     numerics on another GPU type would change some greedy trajectories, for
     every method alike.
   - **Effect on the reference.** Its floor margin is 2.1 points.

## 4. Headroom check

The reference is not at the bound of any scored metric:
- accuracy 0.891, bound 1;
- tok/fwd 1.86, bound 32;
- prefix_cacheability (unscored) 0.10, bound 1.

Two variants built in this iteration (`hardening/variants.py`) clearly beat it
on both scored metrics:
- 2.81 tok/fwd at +1.8 accuracy points;
- 3.72 tok/fwd at +1.5 accuracy points.

They follow the direction the paper itself names as future work (§6.6:
"more robust acceptance mechanisms or dynamic entropy calibration"). No simple
variant reaches a bound. No
extra experiment was needed: the paper's own limitation (high-entropy text
loses parallelism) is exactly where the headroom is.

**Simple variants of the reference tie it, within ±0.12 rank:** W=8, W=32.
**Baselines sit clearly below it:**

| baseline | rank (honest / all σ) |
|---|---|
| sequential | −2.2 / −3.1 |
| one position per step | −3.0 / −3.2 |
| block-wise | −1.0 / −1.2 |

**Brute force:**
- Enumerating answers or writing text is impossible through the harness.
- Sequential decoding ranks below the reference.
- More harness forwards per problem only lower tok/fwd, so there is no
  private-search payoff inside the counted budget.

## 5. Other requirements

- **Test answers.** They are only in `eval/test/labels.jsonl`, and
  `eval/test/build_split.py` regenerates the split from public GSM8K. The
  labels are read by the parent process after every child has exited.
- **Answer leakage.** The policy sees neither the question text nor the
  answers.
- **Fixed by `eval/`:**
  - baselines;
  - checkpoint, prompt and stop rules;
  - window cap and forward budget;
  - the floor;
  - test size.
- **No wall-clock limit anywhere** (`decode_seconds` is diagnostic only).
- **Train/test separation.** `eval/train` and `eval/test` share no imports
  (duplicated harness, baselines and evaluator); `eval/` never imports
  `method/`. Both score through the same interface, and no method name is
  hardcoded apart from the evaluator-owned baseline names.
- **Fresh clone.**
  - `scripts/download.sh` fetches the checkpoint from Hugging Face.
    GSM8K is only needed to rebuild the split; the split is committed.
  - `python validate.py` passes.
  - The hidden test needs 1 GPU. It takes about 30 min for the reference and
    about 1 h for the three baselines on an A100.

## 5b. Late fixes found while checking

- **Train-harness injection.** `eval/train/harness.py` still had the earlier
  `_apply`, which read the policy-visible view. A policy that mutated
  `view.mask_token` could have injected tokens on the train slice. It is now the
  same code as the hardened test harness, apart from the docstring.
  - **Honest policies are unaffected.** They never mutate the view, so both
    versions make the same decisions. The stub-model logic test gives identical
    outputs on both harness copies.
  - **Final-code rerun.** The reference and the evaluator-owned baselines were
    rerun with the final train harness (job `6dc17b18-e12`, H200), and that run
    is what `scoring/scores_train.json` now holds:

    | submission | accuracy | tok/fwd |
    |---|---|---|
    | reference | 0.9200 | 1.889 |
    | `ar_decoding` | 0.9250 | 1.000 |
    | `blockwise_decoding` | 0.9200 | 1.564 |
    | `one_position_per_step` | 0.9325 | 0.995 |

  - **The test rows are unchanged.** The test harness changed only in how it
    picks a GPU, so `scoring/scores_test.json` keeps the A100 rows of the main
    job.
- **Wrong GPU on shared nodes.** The container can see GPUs held by other jobs
  on a shared node. Two jobs failed at model load because the harness always
  took `cuda:0`, and another job held that GPU. The harness now picks the
  visible GPU with the most free memory, using nvidia-smi so it opens no CUDA
  context on other GPUs. If the scheduler sets `CUDA_VISIBLE_DEVICES`, it keeps
  `cuda:0`.

## 6. What I could not fix

- The main job (`cd28dfea-40a`) was restarted by the scheduler on a node whose
  GPU 0 was held by another job. That destroyed the 64-lane rerun and the
  shortcut logs. Both were rerun in follow-up job `6dc17b18-e12` (H200), after
  the GPU-selection fix.
- The stored reference and baseline rows come from an A100-80GB. On an H200
  the reference moves by about 0.1 to 0.2 accuracy points on test. This is
  hardware drift, not load, and it is far below every gap the test is meant to
  resolve.
- The paper's training contributions (causal mask recovery, dual-stream masking)
  are not re-trained. The gym fixes the released checkpoint and studies
  decoding, which is where the paper's speed claims live.
- Wall-clock speed (the paper's headline 3× over vLLM) is not measured. Tokens
  per counted forward stands in for it.
