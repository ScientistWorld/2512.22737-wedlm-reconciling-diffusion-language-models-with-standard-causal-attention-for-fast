# Reproduction Milestones

**Current: method_runs**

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

## Stop Justification
