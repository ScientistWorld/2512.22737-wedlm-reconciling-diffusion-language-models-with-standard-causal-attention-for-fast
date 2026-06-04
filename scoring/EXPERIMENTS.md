# Experiment Overview

## curated_math_quality_efficiency

This experiment checks whether a method can answer short structured reasoning
questions while committing more than one generated token per decode forward. It
is intended as a small, fast proxy for the paper's quality-and-efficiency claim.

The experiment includes a sequential one-token-progress baseline and multiple
submitted operating points. This lets future agents compare answer quality and
decoding efficiency as a trade-off surface rather than a single number.

## gsm8k_small_quality_efficiency

This experiment uses a deterministic slice of public GSM8K word problems with
few-shot prompting. It checks whether answer quality holds on a less trivial
reasoning task while the generated artifacts show fewer decode forwards than a
one-position baseline.
