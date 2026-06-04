# Experiment Overview

## curated_math_quality_efficiency

This experiment checks whether a method can answer short structured reasoning
questions while committing more than one generated token per decode forward. It
is intended as a small, fast proxy for the paper's quality-and-efficiency claim.

The experiment includes a sequential one-token-progress baseline and multiple
submitted operating points. This lets future agents compare answer quality and
decoding efficiency as a trade-off surface rather than a single number.

No other experiments are part of the current validated `scores.json`. A
prepared GSM8K slice exists in `data/` for future expansion, but it remains
unscored until real method and baseline artifacts are generated.
