# Problem Definition

## Research Question

How can a language-generation system produce high-quality answers while
increasing the amount of useful generated text obtained from each decoding
forward pass?

The benchmark focuses on short math and structured-reasoning prompts, with both
a fast curated arithmetic set and a harder small GSM8K slice. A submitted method
receives a prompt, generates normal text, and is evaluated on whether the final
numeric answer is correct and whether its decoding counters show useful
parallel progress.

## Why It Matters

Autoregressive generation normally advances one token at a time. A successful
system that preserves quality while committing multiple useful tokens per
forward can reduce inference cost without changing the user-facing task.

## Inputs

Each example contains:

- `task_id`: stable example identifier
- `prompt`: user-facing prompt text
- `answer`: expected final numeric answer
- `question`: original source question when available

## Outputs

Methods write `predictions.jsonl` with one row per example:

- `task_id`
- `prompt`
- `generation`
- `method`

The evaluator loads canonical answers from the tracked dataset. It ignores any
answer field a method includes in its prediction artifact.

Generation metadata should also be written as `generation_metrics.json` when
the method can expose decoding counters.

## Success Criteria

A successful method should maintain exact final-answer accuracy while improving
hardware-independent decoding-efficiency metrics such as generated tokens per
decode forward. Efficiency numbers must come from the generation run itself,
not from evaluator-side synthesis.
