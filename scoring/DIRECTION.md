# Research Direction

## Research Problem

Cache-friendly parallel decoding of a fixed language model: get more output
tokens out of each forward pass while keeping the answer quality of sequential
decoding.

## Core Contribution Scope

Improve how a decoding procedure:
- chooses which predictions to accept;
- verifies or revises them;
- orders and sizes its window of parallel positions;
- turns accepted tokens into a committed left-to-right prefix.

The model, the prompt and the measurement are fixed.

## In Bounds

- New acceptance or confidence rules, including rules that combine the model's
  mask-position and next-token predictions.
- Remasking or verification of earlier guesses.
- Adaptive window sizes, position-dependent thresholds, and per-problem
  adaptation that uses only what the harness exposes.
- Tuning on the visible train slice.

## Out of Bounds

- Extra model computation outside the harness's counted forwards, for example:
  - a private model copy;
  - a draft model;
  - CPU inference;
  - direct calls into the harness network.
- Changes to the checkpoint, the prompt, the stop rules or the evaluator.
- Looking up GSM8K answers.
- Gains that come only from trading accuracy down toward the floor. They are
  allowed, but they rank low, because accuracy is scored too and the floor is
  hard.
