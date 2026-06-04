# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`.
- Higher milestones would require broader benchmark reproduction or additional paper ablations beyond the current curated, compute-budgeted gym.
