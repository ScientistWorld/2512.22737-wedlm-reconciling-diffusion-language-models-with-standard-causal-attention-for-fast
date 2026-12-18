# Evaluation Targets

## gsm8k_parallel_decoding

The paper's claim: a fixed checkpoint decoded in parallel keeps the quality of
sequential decoding while producing several tokens per forward. Block-wise
stop-and-wait decoding produces fewer tokens per forward (paper Fig. 4(c)).

| metric | role | direction | coefficient | reference (test / train) |
|---|---|---|---|---|
| `tokens_per_forward` | benefit | higher | 4.0 | 1.862 / 1.889 |
| `gsm8k_accuracy` | constraint (floor 0.87 test, 0.89 train) and scored | higher | 1.0 | 0.8913 / 0.9200 |
| `prefix_cacheability` | reported only (paper Eq. 4) | higher | 0.0 | 0.104 / 0.106 |

The test rows come from an A100-80GB and the train rows from an H200. Rerunning on the other GPU type moves accuracy by about 0.2 points on test and up to about 1 point on the 400-problem train slice.

Primary metric (for `validate.py`): `gsm8k_accuracy`. The paper-side value is
WeDLM-7B-Instruct GSM8K 87.57 (Table 2).

Baselines on the hidden test:

| baseline | accuracy | tokens/forward |
|---|---|---|
| `ar_decoding` | 0.9123 | 1.000 |
| `one_position_per_step` | 0.9050 | 0.995 |
| `blockwise_decoding` | 0.8973 | 1.544 |

What counts as better: more tokens per forward at accuracy at or above the
reference's, or higher accuracy at the same tokens per forward. Paired
differences on the 3000 hidden problems resolve:
- about ±0.016 tokens/forward;
- about ±0.9 accuracy points (95% bootstrap interval).

Evaluate with `bash scripts/evaluate_train.sh` (train) and
`bash scripts/evaluate_test.sh` (hidden test).
