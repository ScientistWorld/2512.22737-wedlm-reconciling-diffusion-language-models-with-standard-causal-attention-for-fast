# Experiment Overview

## curated_math_quality_efficiency

This experiment checks whether a method can answer short structured reasoning
questions while committing more than one generated token per decode forward. It
is intended as a small, fast proxy for the paper's quality-and-efficiency claim.

The experiment includes a one-position-at-a-time baseline and two operating
points for the reproduced method. This lets future agents compare answer quality
and decoding efficiency as a trade-off surface rather than a single number.
