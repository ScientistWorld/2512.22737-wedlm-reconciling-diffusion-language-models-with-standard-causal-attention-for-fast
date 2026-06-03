# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`.
