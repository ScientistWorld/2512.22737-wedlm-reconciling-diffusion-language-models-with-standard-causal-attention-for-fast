# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with working WeDLM artifacts on the
curated arithmetic benchmark. The official method and one-position baseline are
present, `eval/` reads prediction artifacts rather than importing from
`method/`, and the current `scores.json` validates against `reference.json`.

## Issues Found

- **Minor:** The newly prepared GSM8K slice was listed as an active target in
  documentation and `reference.json`, but no GSM8K artifacts or scores had been
  produced.
- **Minor:** Paper wall-clock speedup metrics in `reference.json` had nonzero
  coefficients. They are useful context, but should not affect gym scoring
  because runtime depends on hardware.
- **Minor:** Root and package directories contained generated Python cache files.

## Fixes Applied

- Removed the unrun GSM8K experiment from the active scored target while leaving
  the data and scripts as an optional future extension.
- Aligned `scripts/run.sh` and `scripts/reproduce.sh` with the validated
  curated scoring surface.
- Set paper wall-clock speedup metric coefficients to `0.0`; local scored
  efficiency metrics are token/forward counters and decode-forward counts.
- Cleaned method-agnostic documentation so `problem.md`, `evaluation.md`, and
  `EXPERIMENTS.md` describe the task and scoring without exposing method
  internals.
- Removed generated Python cache files and re-ran lightweight validation.

## Final Judgment

The workspace is ready to serve as a research gym for the validated curated
quality-efficiency benchmark. Improve-mode agents can use the vendored method
and prior artifacts; from-scratch agents can use the problem, data, evaluator,
constraints, and direction files without depending on the paper implementation.
The main limitation is scale: answer accuracy is saturated on the curated slice,
so the strongest competition signal is hardware-independent decoding efficiency
under fixed answer quality.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: small curated benchmark with saturated answer accuracy.
