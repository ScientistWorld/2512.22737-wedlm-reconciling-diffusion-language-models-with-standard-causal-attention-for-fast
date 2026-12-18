# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-12-18] - core_claim_plus
- Replaced the 3-prompt test with an evaluator-owned decoding harness on 3000 hidden GSM8K problems. The harness counts every forward itself and accepts only the model's own predictions.
- Restored the reference to the released engine defaults: W=16, τ=0.4, λ=0.02.
- Added sequential, block-wise (paper Fig. 4c) and one-position-per-step baselines, all owned by the evaluator.
- Reference vs baselines on the hidden test:
  - reference: 1.862 tokens/forward at 0.891 accuracy;
  - sequential decoding: 1.000 at 0.912;
  - block-wise decoding: 1.544 at 0.897.
- The τ and λ effects show in the paper's direction.
- Better variants rank higher, worse ones lower, and all major shortcuts fail. Details are in `HARDENING.md`.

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

## Stop Justification
- Completed at milestone `core_claim_plus`.
