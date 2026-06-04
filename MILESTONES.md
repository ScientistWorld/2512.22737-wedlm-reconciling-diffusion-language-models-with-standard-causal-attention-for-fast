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

### [2026-06-03 00:37] - core_claim
- Continuing audit found a scoring issue: local `prefix_cacheability` was duplicated from `tokens_per_forward`, but the paper defines cacheability as a bounded generated-token / processed-token-instance ratio.
- Patched the method metadata writer and standalone evaluator, then submitted an end-to-end validation job before restoring `core_claim_plus`.

### [2026-06-04 13:39] - core_claim_plus
- Job `5849058a-943` completed successfully after the cacheability fix.
- The released WeDLM decoder, aggressive operating point, one-position baseline, reusable evaluator, and `python validate.py --compare` all passed end to end.

### [2026-06-04 13:42] - core_claim_plus
- Audited the continuation workspace: the method uses the official WeDLM engine, the evaluator reads artifacts without importing `method/`, and reproduced scores come from job outputs.
- Cleaned leftover template text from briefing and scoring documentation, then reran `python validate.py --compare` successfully.

## Stop Justification
- Completed at milestone `core_claim_plus`: the environment demonstrates the paper's core quality-efficiency claim on a curated benchmark and adds an additional operating point after the corrected cacheability metric was validated.
