# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

<!-- What metrics are used? How are they computed? What does higher/lower mean? -->

## Baselines and Targets

<!-- What performance levels exist as reference points? Include the paper's reported numbers as targets, and any standard baselines. A scientist agent should know what "good" looks like. -->

## Evaluation Protocol

<!-- How should evaluation be run? What data split, what conditions? Any important details about how to compare fairly (e.g., fixed seeds, specific test sets, averaging over runs). -->
## Evaluation

The reusable evaluator reads generation artifacts under `outputs/` and never
imports from `method/`.

The curated reproduction experiment measures:

- `exact_answer_accuracy`: whether the final extracted number in the generated
  text matches the target answer.
- `tokens_per_forward`: generated decode tokens divided by decode forward
  passes, a hardware-independent proxy for parallel decoding efficiency.
- `prefix_cacheability`: generated decode tokens divided by estimated decode
  token-instances processed in the active windows. This is a bounded proxy for
  the paper's cache-hit probability definition.
- `decode_forwards`: the number of decode forward passes consumed by the run.

The paper also reports broad benchmark accuracy and wall-clock throughput.
Because raw wall-clock speed varies by GPU, this environment scores decoding
efficiency through token/forward counters where possible.
