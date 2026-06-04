# Research Direction

## Research Problem

The benchmark studies cache-friendly parallel language decoding: how to generate
correct text answers while increasing the number of useful tokens committed per
decode forward.

## Core Contribution Scope

Future work should improve the same family of ideas as the paper: selection,
acceptance, masking, window management, or prefix-commit strategies for
causal-attention-compatible parallel decoding.

## In Bounds

Scientists may modify decoding thresholds, position penalties, window sizing,
confidence rules, or other mechanisms that affect how generated tokens are
accepted and committed, provided the method still emits the required artifacts
and respects the constraints.

## Out of Bounds

Do not switch to an unrelated solver for the curated math prompts, such as a
symbolic calculator, hardcoded answer table, retrieval lookup, or a larger model
whose improvement comes only from resource scaling. Improvements should come
from better text generation or decoding under the same artifact and evaluation
protocol.
