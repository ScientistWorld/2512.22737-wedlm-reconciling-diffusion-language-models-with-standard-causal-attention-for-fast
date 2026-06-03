# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`.
