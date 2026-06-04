# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with a working WeDLM reproduction,
existing GPU-run artifacts, and passing validation. The claimed milestone is
justified: the official method runs on the curated benchmark, preserves final
answer quality, and demonstrates improved hardware-independent decoding
efficiency over the sequential baseline at two operating points.

## Issues Found

- **Minor:** `briefing/evaluation.md` and `scoring/EXPERIMENTS.md` contained
  method-specific script references and wording that was unnecessary for
  from-scratch agents.
- **Minor:** `briefing/problem.md` listed `answer` as a method output field even
  though the evaluator should use canonical labels, not method-supplied labels.
- **Minor:** The local curated scoring coefficients underweighted answer
  accuracy. Because the current benchmark accuracy is saturated, efficiency
  gains could otherwise compensate too easily for quality regressions.

## Fixes Applied

- Reworded method-agnostic briefing and experiment documentation to describe
  only the artifact contract and high-level experiment purpose.
- Clarified that canonical answers are loaded by the evaluator from
  `data/curated_reasoning.jsonl` and that any answer field in predictions is
  ignored.
- Increased the curated accuracy coefficient and aligned integrity/efficiency
  coefficients so quality preservation is the dominant scoring constraint.
- Re-ran `bash scripts/evaluate.sh`, `python validate.py --compare`, shell
  syntax checks, and Python compilation checks; validation passes.
- Verified the Hugging Face model config URL resolves successfully and that
  `scripts/download.sh` is idempotent and free of `shared/` references.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can use
the vendored method and prior results, while from-scratch agents can rely on the
method-agnostic problem, data, evaluation, constraints, and direction files. The
main limitation is scale: the local benchmark is a small curated proxy rather
than the paper's broad GSM8K/MATH/code benchmark suite, so it is suitable for
`core_claim_plus` but not higher milestones.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: small curated benchmark with saturated answer accuracy; the
  useful competition signal is primarily decoding efficiency under fixed quality.
