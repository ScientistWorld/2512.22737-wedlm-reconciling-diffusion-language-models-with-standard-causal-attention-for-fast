# Experiment Overview

## gsm8k_parallel_decoding (weight 1.0)

This experiment asks whether a decoding procedure can get more than one useful
output token out of each forward pass of a fixed language model without losing
answer quality. The model and the task are fixed: the released WeDLM-7B-Instruct
checkpoint on GSM8K with a fixed 3-shot prompt.

It establishes two things at once:

- **Benefit (`tokens_per_forward`, coefficient 4).** How much output a decoding
  procedure produces per counted network forward. This is the paper's
  hardware-independent notion of speed: on modern accelerators a forward over a
  few dozen positions costs about as much as a forward over one position.
- **Constraint (`gsm8k_accuracy`, coefficient 1, plus a hard floor).** The
  procedure must not buy speed with quality. Runs below the floor fail outright.
  The floor is 0.87 on test and 0.89 on train, about 4 points under sequential
  decoding of the same checkpoint. Above the floor, accuracy still counts.

`prefix_cacheability`, the share of processed token instances that end up as
output, is reported for context and not ranked.

Comparisons on the same footing:
- `ar_decoding`, the sequential procedure everyone wants to beat on speed;
- `one_position_per_step`, the step-wise scheme used for the paper's quality
  tables;
- `blockwise_decoding`, a procedure that only finalizes complete blocks;
- `wedlm_streaming`, the reference.

The evaluator runs every procedure through the same harness on the same 3000
hidden problems, so differences are paired.
