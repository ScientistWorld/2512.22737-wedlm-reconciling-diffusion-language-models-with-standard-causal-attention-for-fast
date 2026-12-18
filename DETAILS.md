# Overview

- **Paper ID:** 2512.22737
- **Title:** WeDLM: Reconciling Diffusion Language Models with Standard Causal Attention for Fast Inference
- **Domain:** Language model inference
- **TL;DR:** WeDLM makes diffusion-style parallel token recovery compatible with
  causal attention and KV caching so multiple cache-valid tokens can be
  committed per decoding forward.

## Short Summary

WeDLM targets the inference bottleneck of token-by-token autoregressive
generation. It combines causal mask recovery, dual-stream masking, and streaming
parallel decoding to recover masked tokens under standard causal attention while
growing a reusable left-to-right prefix. The paper reports that this preserves
or improves quality relative to strong autoregressive backbones and increases
inference efficiency against optimized serving baselines.

This reproduction packages the official implementation and evaluates released
WeDLM weights on a small curated reasoning benchmark. The scores measure both
answer quality and cache-friendly decoding efficiency.

## Key Results

- The reproduced conservative and aggressive WeDLM settings both achieved exact
  final-answer accuracy on the curated benchmark.
- Both WeDLM settings committed more than one generated token per decode forward,
  while the one-position baseline remained at one token per forward.
- The aggressive operating point further reduced decode forwards, exposing an
  additional quality-efficiency setting.

---

# Problem Definition

## Research Question

How can a language-generation system produce high-quality answers while
increasing the amount of useful generated text obtained from each decoding
forward pass?

The validated benchmark focuses on short math and structured-reasoning prompts
from a fast curated arithmetic set. A submitted method receives a prompt,
generates normal text, and is evaluated on whether the final numeric answer is
correct and whether its decoding counters show useful parallel progress.

## Why It Matters

Autoregressive generation normally advances one token at a time. A successful
system that preserves quality while committing multiple useful tokens per
forward can reduce inference cost without changing the user-facing task.

## Inputs

Each example contains:

- `task_id`: stable example identifier
- `prompt`: user-facing prompt text
- `answer`: expected final numeric answer
- `question`: original source question when available

## Outputs

Methods write `predictions.jsonl` with one row per example:

- `task_id`
- `prompt`
- `generation`
- `method`

The evaluator loads canonical answers from the tracked dataset. It ignores any
answer field a method includes in its prediction artifact.

Generation metadata should also be written as `generation_metrics.json` when
the method can expose decoding counters.

## Success Criteria

A successful method should maintain exact final-answer accuracy while improving
hardware-independent decoding-efficiency metrics such as generated tokens per
decode forward. Efficiency numbers must come from the generation run itself,
not from evaluator-side synthesis.

---

# Paper Method

## Key Contribution

WeDLM adapts autoregressive language models into diffusion-style decoders while
retaining standard causal attention and KV-cache compatibility.

## Approach

The key training mechanism is causal mask recovery. Masked and observed tokens
are topologically reordered so observed tokens occupy the physical prefix, while
their original logical positions are preserved through RoPE position IDs. Under
a normal causal mask, masked positions can attend to all observed tokens without
bidirectional attention.

The paper also trains with dual-stream masking: a clean memory stream supplies
finalized history, while a masked prediction stream learns to recover tokens in
blocks. This reduces the mismatch between denoising training and prefix-based
inference.

At inference time, Streaming Parallel Decoding maintains a sliding window of
filled and masked slots. Each step reorders filled slots before masks, runs a
causal forward with the existing KV cache, commits the leftmost contiguous
filled prefix, fills low-entropy mask slots using a distance-penalized confidence
rule, and appends new masks to keep the window size stable.

## Main Claims

The central claim is that diffusion-style parallel decoding can preserve the
quality of strong autoregressive backbones while improving practical inference
efficiency under cache-friendly causal attention. Secondary claims include
quality preservation across broad reasoning, code, and knowledge benchmarks and
improved speed over optimized autoregressive serving in matched settings.

This workspace vendors the official Tencent WeDLM implementation and uses the
released `tencent/WeDLM-7B-Instruct` weights for the scaled reproduction.

---

# Evaluation

## Metrics

The reusable evaluator reads generation artifacts under `outputs/` and never
imports from `method/`.

- `exact_answer_accuracy`: fraction of curated examples where the final extracted
  number in the generated text matches the target answer. Higher is better.
- `tokens_per_forward`: generated decode tokens divided by decode forward
  passes. Higher is better and represents a hardware-independent proxy for
  parallel decoding efficiency.
- `prefix_cacheability`: generated decode tokens divided by estimated decode
  token-instances processed in the active windows. Higher is better. This is a
  bounded proxy for the paper's cache-hit probability definition.
- `decode_forwards`: number of decode forward passes consumed by the run. Lower
  is better when answer quality is held fixed.
- `slice_coverage`: fraction of canonical examples represented exactly once in
  the submitted artifact. Higher is better.
- `prompt_match_rate`: fraction of submitted rows whose prompt text matches the
  canonical task prompt. Higher is better.
- `artifact_accounting_consistency`: consistency between emitted token IDs and
  reported decoding counters. Higher is better.
- `arithmetic_trace_validity`: fraction of simple numeric equations in the
  generated reasoning trace that evaluate correctly. Higher is better.

## Baselines and Targets

The baseline score in this workspace represents sequential one-token progress.
A submitted method should match baseline answer quality while improving useful
tokens committed per decoding forward. The curated arithmetic split is the
current validated local target.

`scoring/reference.json` also records the paper's reported broad benchmark
quality and efficiency context. Paper wall-clock speedup values have zero gym
coefficient; local efficiency scoring uses token and forward counters because
GPU hardware varies across jobs.

## Evaluation Protocol

Run generation first so each method writes `outputs/<method>/predictions.jsonl`
and `outputs/<method>/generation_metrics.json`. Then run:

```bash
bash scripts/evaluate.sh
python validate.py --compare
```

The evaluator recomputes answer accuracy against canonical labels from the
dataset path declared by each artifact's `generation_metrics.json` and reads
decoding counters from that same metadata file. It must not rerun generation or
synthesize method outputs.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 4m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 16m | **GPU**: 0.1h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 23:50] - none
- Read the WeDLM paper and identified the core method: causal mask recovery with topological reordering, dual-stream masking, and streaming parallel decoding.
- Vendored the official Tencent WeDLM implementation under `method/WeDLM`.
- Added curated reasoning data, method and baseline runners, evaluator, scoring metadata, and packaging scripts.
- Local lightweight validation passes, but no compute-node model run has completed yet.

### [2026-06-03 00:00] - method_runs
- Compute job `2d7ca828-01b` successfully ran the released WeDLM decoder and the one-position baseline on the curated benchmark.
- The job failed at final validation because `scores.json` contained undeclared bookkeeping fields, not because the method crashed.
- WeDLM produced more than one committed token per decode forward on the curated run, so the paper's actual inference algorithm is executing end-to-end.

### [2026-06-03 00:20] - core_claim
- Compute job `8a75d279-d47` completed successfully with validation passing.
- On the curated benchmark, WeDLM matched the one-position baseline's exact-answer accuracy while committing about three tokens per decode forward.
- This demonstrates the core claim at small scale: cache-friendly parallel decoding improves hardware-independent decoding efficiency without losing task accuracy.

### [2026-06-03 00:40] - core_claim_plus
- Compute job `49d3d2b4-179` completed successfully with validation passing.
- Added and evaluated an aggressive WeDLM operating point.
- The aggressive setting preserved exact-answer accuracy while increasing committed tokens per forward and reducing decode forwards further than the conservative setting.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: error
- **Working time**: 18m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 23:48] - none
- Started from the WeDLM paper and identified the central claim: causal-attention diffusion decoding should preserve answer quality while committing multiple tokens per decode forward.
- Prepared workspace structure for method, baseline, data, evaluation, scripts, and scoring.

### [2026-06-03 00:09] - method_runs
- Vendored the official Tencent WeDLM implementation under `method/WeDLM`.
- Added a curated reasoning benchmark, a WeDLM runner, a one-position-at-a-time baseline, and an evaluator that reads generated artifacts without importing `method/`.

### [2026-06-03 00:18] - core_claim
- Ran the released WeDLM-7B-Instruct decoder on the curated benchmark in a GPU job.
- WeDLM preserved exact-answer accuracy while processing more than one generated token per decode forward versus the one-position baseline.

### [2026-06-03 00:20] - core_claim_plus
- Added and ran an aggressive WeDLM operating point to expose an additional quality-efficiency setting.
- The expanded run completed successfully and `python validate.py --compare` passed.

### [2026-06-03 00:37] - core_claim
- Continuing audit found a scoring issue: local `prefix_cacheability` was duplicated from `tokens_per_forward`, but the paper defines cacheability as a bounded generated-token / processed-token-instance ratio.
- Patched the method metadata writer and standalone evaluator, then submitted an end-to-end validation job before restoring `core_claim_plus`.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 23:48] - none
- Started from the WeDLM paper and identified the central claim: causal-attention diffusion decoding should preserve answer quality while committing multiple tokens per decode forward.
- Prepared workspace structure for method, baseline, data, evaluation, scripts, and scoring.

### [2026-06-03 00:09] - method_runs
- Vendored the official Tencent WeDLM implementation under `method/WeDLM`.
- Added a curated reasoning benchmark, a WeDLM runner, a one-position-at-a-time baseline, and an evaluator that reads generated artifacts without importing `method/`.

### [2026-06-03 00:18] - core_claim
- Ran the released WeDLM-7B-Instruct decoder on the curated benchmark in a GPU job.
- WeDLM preserved exact-answer accuracy while processing more than one generated token per decode forward versus the one-position baseline.

### [2026-06-03 00:20] - core_claim_plus
- Added and ran an aggressive WeDLM operating point to expose an additional quality-efficiency setting.
- The expanded run completed successfully and `python validate.py --compare` passed.

### [2026-06-03 00:37] - core_claim
- Continuing audit found a scoring issue: local `prefix_cacheability` was duplicated from `tokens_per_forward`, but the paper defines cacheability as a bounded generated-token / processed-token-instance ratio.
- Patched the method metadata writer and standalone evaluator, then submitted an end-to-end validation job before restoring `core_claim_plus`.

### [2026-06-04 13:39] - core_claim_plus
- Job `5849058a-943` completed successfully after the cacheability fix.
- The released WeDLM decoder, aggressive operating point, one-position baseline, reusable evaluator, and `python validate.py --compare` all passed end to end.

### [2026-06-04 13:42] - core_claim_plus
- Audited the continuation workspace: the method uses the official WeDLM engine, the evaluator reads artifacts without importing `method/`, and reproduced scores come from job outputs.
- Cleaned leftover template text from briefing and scoring documentation, then reran `python validate.py --compare` successfully.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-04 13:44] - core_claim_plus
- Validated that the workspace runs the official WeDLM engine with streaming parallel decoding, not a surrogate implementation.
- Reproduced the core quality-efficiency claim on the curated arithmetic benchmark: WeDLM and the one-position baseline both reached 1.000 exact-answer accuracy, while WeDLM reduced decode forwards from 845 to 258.
- Added and validated a second aggressive WeDLM operating point with 1.000 exact-answer accuracy and 172 decode forwards, demonstrating an additional point on the quality-efficiency trade-off.
- `python validate.py --compare` passes with the current `scoring/scores.json`.

### [2026-06-04 13:47] - core_claim_plus
- Continuation audit rechecked `method/`, `baseline/`, `eval/`, scripts, briefing files, scoring files, and the environment definition.
- Confirmed the reproduced method invokes the vendored official WeDLM engine and retains the paper's streaming parallel decoding mechanics.
- Confirmed `bash scripts/evaluate.sh` works standalone from existing artifacts and `python validate.py --compare` passes.
- Restored the milestone to `core_claim_plus` after the reset audit; no concrete defect was found that required code changes.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-04 13:44] - core_claim_plus
- Validated that the workspace runs the official WeDLM engine with streaming parallel decoding, not a surrogate implementation.
- Reproduced the core quality-efficiency claim on the curated arithmetic benchmark: WeDLM and the one-position baseline both reached 1.000 exact-answer accuracy, while WeDLM reduced decode forwards from 845 to 258.
- Added and validated a second aggressive WeDLM operating point with 1.000 exact-answer accuracy and 172 decode forwards, demonstrating an additional point on the quality-efficiency trade-off.
- `python validate.py --compare` passes with the current `scoring/scores.json`.

### [2026-06-04 13:47] - core_claim_plus
- Continuation audit rechecked `method/`, `baseline/`, `eval/`, scripts, briefing files, scoring files, and the environment definition.
- Confirmed the reproduced method invokes the vendored official WeDLM engine and retains the paper's streaming parallel decoding mechanics.
- Confirmed `bash scripts/evaluate.sh` works standalone from existing artifacts and `python validate.py --compare` passes.
- Restored the milestone to `core_claim_plus` after the reset audit; no concrete defect was found that required code changes.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-04 13:44] - core_claim_plus
- Validated that the workspace runs the official WeDLM engine with streaming parallel decoding, not a surrogate implementation.
- Reproduced the core quality-efficiency claim on the curated arithmetic benchmark: WeDLM and the one-position baseline both reached 1.000 exact-answer accuracy, while WeDLM reduced decode forwards from 845 to 258.
- Added and validated a second aggressive WeDLM operating point with 1.000 exact-answer accuracy and 172 decode forwards, demonstrating an additional point on the quality-efficiency trade-off.
- `python validate.py --compare` passes with the current `scoring/scores.json`.

### [2026-06-04 13:47] - core_claim_plus
- Continuation audit rechecked `method/`, `baseline/`, `eval/`, scripts, briefing files, scoring files, and the environment definition.
- Confirmed the reproduced method invokes the vendored official WeDLM engine and retains the paper's streaming parallel decoding mechanics.
- Confirmed `bash scripts/evaluate.sh` works standalone from existing artifacts and `python validate.py --compare` passes.
- Restored the milestone to `core_claim_plus` after the reset audit; no concrete defect was found that required code changes.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-04 13:44] - core_claim_plus
- Validated that the workspace runs the official WeDLM engine with streaming parallel decoding, not a surrogate implementation.
- Reproduced the core quality-efficiency claim on the curated arithmetic benchmark: WeDLM and the one-position baseline both reached 1.000 exact-answer accuracy, while WeDLM reduced decode forwards from 845 to 258.
- Added and validated a second aggressive WeDLM operating point with 1.000 exact-answer accuracy and 172 decode forwards, demonstrating an additional point on the quality-efficiency trade-off.
- `python validate.py --compare` passes with the current `scoring/scores.json`.

### [2026-06-04 13:47] - core_claim_plus
- Continuation audit rechecked `method/`, `baseline/`, `eval/`, scripts, briefing files, scoring files, and the environment definition.
- Confirmed the reproduced method invokes the vendored official WeDLM engine and retains the paper's streaming parallel decoding mechanics.
- Confirmed `bash scripts/evaluate.sh` works standalone from existing artifacts and `python validate.py --compare` passes.
- Restored the milestone to `core_claim_plus` after the reset audit; no concrete defect was found that required code changes.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-04 13:44] - core_claim_plus
- Validated that the workspace runs the official WeDLM engine with streaming parallel decoding, not a surrogate implementation.
- Reproduced the core quality-efficiency claim on the curated arithmetic benchmark: WeDLM and the one-position baseline both reached 1.000 exact-answer accuracy, while WeDLM reduced decode forwards from 845 to 258.
- Added and validated a second aggressive WeDLM operating point with 1.000 exact-answer accuracy and 172 decode forwards, demonstrating an additional point on the quality-efficiency trade-off.
- `python validate.py --compare` passes with the current `scoring/scores.json`.

### [2026-06-04 13:47] - core_claim_plus
- Continuation audit rechecked `method/`, `baseline/`, `eval/`, scripts, briefing files, scoring files, and the environment definition.
- Confirmed the reproduced method invokes the vendored official WeDLM engine and retains the paper's streaming parallel decoding mechanics.
- Confirmed `bash scripts/evaluate.sh` works standalone from existing artifacts and `python validate.py --compare` passes.
- Restored the milestone to `core_claim_plus` after the reset audit; no concrete defect was found that required code changes.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-04 13:44] - core_claim_plus
- Validated that the workspace runs the official WeDLM engine with streaming parallel decoding, not a surrogate implementation.
- Reproduced the core quality-efficiency claim on the curated arithmetic benchmark: WeDLM and the one-position baseline both reached 1.000 exact-answer accuracy, while WeDLM reduced decode forwards from 845 to 258.
- Added and validated a second aggressive WeDLM operating point with 1.000 exact-answer accuracy and 172 decode forwards, demonstrating an additional point on the quality-efficiency trade-off.
- `python validate.py --compare` passes with the current `scoring/scores.json`.

### [2026-06-04 13:47] - core_claim_plus
- Continuation audit rechecked `method/`, `baseline/`, `eval/`, scripts, briefing files, scoring files, and the environment definition.
- Confirmed the reproduced method invokes the vendored official WeDLM engine and retains the paper's streaming parallel decoding mechanics.
- Confirmed `bash scripts/evaluate.sh` works standalone from existing artifacts and `python validate.py --compare` passes.
- Restored the milestone to `core_claim_plus` after the reset audit; no concrete defect was found that required code changes.

### [2026-06-04 14:14] - core_claim_plus
- Tightened the reusable evaluator to score against canonical tracked labels instead of method-supplied answers.
- Added artifact-integrity and arithmetic-trace metrics to `scoring/scores.json`.
- Made `scripts/evaluate.sh` discover arbitrary future output directories and expanded `scripts/reproduce.sh` to run the full validation sequence.
- Re-ran `bash scripts/evaluate.sh`, `bash scripts/evaluate_train.sh`, `bash scripts/evaluate_test.sh`, and `python validate.py --compare`; all passed.

### [2026-06-04 14:16] - core_claim_plus
- Final verification confirmed method/problem separation, reusable evaluation, self-contained download script, and train/test evaluator wiring.
- Cleaned method-agnostic documentation wording and adjusted curated scoring coefficients so answer quality dominates efficiency trade-offs.
- Wrote `VERIFICATION.md`; `python validate.py --compare` passes.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-04 13:44] - core_claim_plus
- Validated that the workspace runs the official WeDLM engine with streaming parallel decoding, not a surrogate implementation.
- Reproduced the core quality-efficiency claim on the curated arithmetic benchmark: WeDLM and the one-position baseline both reached 1.000 exact-answer accuracy, while WeDLM reduced decode forwards from 845 to 258.
- Added and validated a second aggressive WeDLM operating point with 1.000 exact-answer accuracy and 172 decode forwards, demonstrating an additional point on the quality-efficiency trade-off.
- `python validate.py --compare` passes with the current `scoring/scores.json`.

### [2026-06-04 13:47] - core_claim_plus
- Continuation audit rechecked `method/`, `baseline/`, `eval/`, scripts, briefing files, scoring files, and the environment definition.
- Confirmed the reproduced method invokes the vendored official WeDLM engine and retains the paper's streaming parallel decoding mechanics.
- Confirmed `bash scripts/evaluate.sh` works standalone from existing artifacts and `python validate.py --compare` passes.
- Restored the milestone to `core_claim_plus` after the reset audit; no concrete defect was found that required code changes.

### [2026-06-04 14:14] - core_claim_plus
- Tightened the reusable evaluator to score against canonical tracked labels instead of method-supplied answers.
- Added artifact-integrity and arithmetic-trace metrics to `scoring/scores.json`.
- Made `scripts/evaluate.sh` discover arbitrary future output directories and expanded `scripts/reproduce.sh` to run the full validation sequence.
- Re-ran `bash scripts/evaluate.sh`, `bash scripts/evaluate_train.sh`, `bash scripts/evaluate_test.sh`, and `python validate.py --compare`; all passed.

### [2026-06-04 14:16] - core_claim_plus
- Final verification confirmed method/problem separation, reusable evaluation, self-contained download script, and train/test evaluator wiring.
- Cleaned method-agnostic documentation wording and adjusted curated scoring coefficients so answer quality dominates efficiency trade-offs.
- Wrote `VERIFICATION.md`; `python validate.py --compare` passes.

### [2026-06-04 14:23] - core_claim_plus
- Prepared a harder tracked `gsm8k_small_quality_efficiency` benchmark with public GSM8K examples and 3-shot prompts.
- Generalized the artifact evaluator to group outputs by experiment while remaining independent of `method/`.
- Added GSM8K streaming and one-position baseline scripts; the GSM8K result is not claimed yet and is pending the next GPU job.

### [2026-06-04 14:30] - core_claim_plus
- Final verification found no completed GSM8K artifacts, so the unrun GSM8K slice was removed from the active scoring target and left as an optional extension.
- Retained `core_claim_plus` based on the validated curated quality-efficiency benchmark with conservative and aggressive operating points.
- Confirmed the active benchmark uses hardware-independent token/forward counters rather than scored wall-clock speed metrics.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 10m | **GPU**: 0.2h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-04 13:44] - core_claim_plus
- Validated that the workspace runs the official WeDLM engine with streaming parallel decoding, not a surrogate implementation.
- Reproduced the core quality-efficiency claim on the curated arithmetic benchmark: WeDLM and the one-position baseline both reached 1.000 exact-answer accuracy, while WeDLM reduced decode forwards from 845 to 258.
- Added and validated a second aggressive WeDLM operating point with 1.000 exact-answer accuracy and 172 decode forwards, demonstrating an additional point on the quality-efficiency trade-off.
- `python validate.py --compare` passes with the current `scoring/scores.json`.

### [2026-06-04 13:47] - core_claim_plus
- Continuation audit rechecked `method/`, `baseline/`, `eval/`, scripts, briefing files, scoring files, and the environment definition.
- Confirmed the reproduced method invokes the vendored official WeDLM engine and retains the paper's streaming parallel decoding mechanics.
- Confirmed `bash scripts/evaluate.sh` works standalone from existing artifacts and `python validate.py --compare` passes.
- Restored the milestone to `core_claim_plus` after the reset audit; no concrete defect was found that required code changes.

### [2026-06-04 14:14] - core_claim_plus
- Tightened the reusable evaluator to score against canonical tracked labels instead of method-supplied answers.
- Added artifact-integrity and arithmetic-trace metrics to `scoring/scores.json`.
- Made `scripts/evaluate.sh` discover arbitrary future output directories and expanded `scripts/reproduce.sh` to run the full validation sequence.
- Re-ran `bash scripts/evaluate.sh`, `bash scripts/evaluate_train.sh`, `bash scripts/evaluate_test.sh`, and `python validate.py --compare`; all passed.

### [2026-06-04 14:16] - core_claim_plus
- Final verification confirmed method/problem separation, reusable evaluation, self-contained download script, and train/test evaluator wiring.
- Cleaned method-agnostic documentation wording and adjusted curated scoring coefficients so answer quality dominates efficiency trade-offs.
- Wrote `VERIFICATION.md`; `python validate.py --compare` passes.

### [2026-06-04 14:23] - core_claim_plus
- Prepared a harder tracked `gsm8k_small_quality_efficiency` benchmark with public GSM8K examples and 3-shot prompts.
- Generalized the artifact evaluator to group outputs by experiment while remaining independent of `method/`.
- Added GSM8K streaming and one-position baseline scripts; the GSM8K result is not claimed yet and is pending the next GPU job.

### [2026-06-04 14:30] - core_claim_plus
- Final verification found no completed GSM8K artifacts, so the unrun GSM8K slice was removed from the active scoring target and left as an optional extension.
- Retained `core_claim_plus` based on the validated curated quality-efficiency benchmark with conservative and aggressive operating points.
- Confirmed the active benchmark uses hardware-independent token/forward counters rather than scored wall-clock speed metrics.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
