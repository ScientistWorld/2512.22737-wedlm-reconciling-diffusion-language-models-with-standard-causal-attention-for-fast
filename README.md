# Overview

- **Paper ID:** <!-- e.g. 1706.03762 -->
- **Title:** <!-- e.g. Attention Is All You Need -->
- **Domain:** <!-- e.g. Computer Vision / Object Detection -->
- **TL;DR:** <!-- One sentence: what this paper does and why it matters -->

## Short Summary

<!-- 3-5 sentences covering the problem, approach, and main findings -->

## Key Results

<!-- 2-3 bullet points: main findings or numbers in bullet points -->
## Overview

WeDLM is a diffusion-style language model framework designed to make parallel
token recovery compatible with standard causal attention and KV caching. It uses
topological reordering, dual-stream masking, and streaming parallel decoding to
commit multiple cache-valid prefix tokens per forward pass.

This reproduction packages the official implementation and evaluates released
WeDLM weights on a small curated reasoning benchmark. The scores measure both
answer quality and the constraint the paper emphasizes: cache-friendly decoding
efficiency.

---

# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

<!-- What problem or challenge does this paper tackle? What gap in existing work does it address? -->

## Why It Matters

<!-- Why is this problem important? What would a good solution enable? Make it short -->

## Success Criteria

<!-- What would a successful solution look like? What properties should it have? This is about the goal, not the paper's specific approach. Make it short -->
## Problem

Generate text from a prompt while preserving answer quality and improving the
amount of useful work obtained from each decoding forward pass.

The benchmark focuses on math and structured reasoning prompts, because the
paper argues that low- and medium-entropy generations allow multiple tokens to
be accepted per decoding iteration. A submitted method must produce normal text
answers and write prediction artifacts in the expected JSONL format.

## Inputs

Each example contains:

- `task_id`: stable example identifier
- `prompt`: user-facing prompt text
- `answer`: expected final numeric answer for curated evaluation

## Outputs

Methods write `predictions.jsonl` with one row per example:

- `task_id`
- `prompt`
- `answer`
- `generation`
- `method`

Generation metadata should also be written as `generation_metrics.json` when
the method can expose decoding counters.

---

# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

<!-- What is the paper's main contribution? -->

## Approach

<!-- How does the paper solve the problem? Key ideas, architecture, algorithm. -->

## Main Claims

<!-- What are the paper's central claims? Which are primary vs. secondary? -->
## Paper Method

WeDLM adapts autoregressive language models into diffusion-style decoders while
retaining standard causal attention.

The key training mechanism is causal mask recovery. Masked and observed tokens
are topologically reordered so observed tokens occupy the physical prefix, while
their original logical positions are preserved through RoPE position IDs. Under
a normal causal mask, masked positions can therefore attend to all observed
tokens without bidirectional attention.

The paper also trains with dual-stream masking: a clean memory stream supplies
finalized history, while a masked prediction stream learns to recover tokens in
blocks. This reduces the mismatch between denoising training and prefix-based
inference.

At inference time, Streaming Parallel Decoding maintains a sliding window of
filled and masked slots. Each step reorders filled slots before masks, runs a
causal forward with the existing KV cache, commits the leftmost contiguous
filled prefix, fills low-entropy mask slots using a distance-penalized confidence
rule, and appends new masks to keep the window size stable.

This workspace vendors the official Tencent WeDLM implementation and uses the
released `tencent/WeDLM-7B-Instruct` weights for the scaled reproduction.

---

# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

<!-- What metrics are used? How are they computed? What does higher/lower mean? -->

## Baselines and Targets

<!-- What performance levels exist as reference points? Include the paper's reported numbers as targets, and any standard baselines. A scientist agent should know what "good" looks like. -->

## Evaluation Protocol

<!-- How should evaluation be run? What data split, what conditions? Any important details about how to compare fairly (e.g., fixed seeds, specific test sets, averaging over runs). -->
## Evaluation

The reusable evaluator reads generation artifacts under `outputs/` and never
imports from `method/`.

The curated reproduction experiment measures:

- `exact_answer_accuracy`: whether the final extracted number in the generated
  text matches the target answer.
- `tokens_per_forward`: generated decode tokens divided by decode forward
  passes, a hardware-independent proxy for parallel decoding efficiency.
- `prefix_cacheability`: generated decode tokens divided by estimated decode
  token-instances processed in the active windows. This is a bounded proxy for
  the paper's cache-hit probability definition.
- `decode_forwards`: the number of decode forward passes consumed by the run.

The paper also reports broad benchmark accuracy and wall-clock throughput.
Because raw wall-clock speed varies by GPU, this environment scores decoding
efficiency through token/forward counters where possible.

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


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim_plus`.
