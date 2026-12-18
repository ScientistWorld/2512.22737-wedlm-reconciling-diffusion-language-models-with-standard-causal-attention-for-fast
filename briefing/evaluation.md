# Evaluation

## Protocol

`scripts/evaluate_train.sh` (visible train slice, 400 GSM8K-train problems in
`data/gsm8k_train_slice.jsonl`) and `scripts/evaluate_test.sh` (hidden slice,
3000 problems held only in `eval/test/`) take no arguments. Each script:

1. discovers every `outputs/*/submission.json`;
2. runs each submission in its own subprocess through the evaluator-owned
   decoding harness (`eval/<split>/harness.py`), with continuous batching over 96
   lanes on one GPU;
3. loads the answers only after decoding has finished, re-decodes the recorded
   token ids itself and recomputes every number;
4. writes `scoring/scores_train.json` / `scoring/scores_test.json`
   (`experiments.gsm8k_parallel_decoding.results.<name>`).

A run needs one GPU with at least about 30 GB free (an A100-80GB takes roughly
10 to 30 minutes per submission on the hidden slice). The harness reserves most
of the remaining GPU memory while a policy runs.

## Metrics (experiment `gsm8k_parallel_decoding`)

| metric | direction | coefficient | definition |
|---|---|---|---|
| `gsm8k_accuracy` | higher | 1.0 | fraction of problems whose final answer (first number after `####`, otherwise the last number) equals the gold answer |
| `tokens_per_forward` | higher | 4.0 | sum of generated tokens / sum of counted decode forwards (the prompt prefill is not counted) |
| `prefix_cacheability` | higher | 0.0 | sum of generated tokens / sum of token instances fed after prefill (reported only; sequential decoding sets it to 1.0) |

**Quality floor.** A run whose accuracy is below `accuracy_floor` in
`eval/<split>/config.json` fails: 0.87 on test and 0.89 on train, which is
sequential decoding of the same checkpoint minus about 4 points.

**Failed runs.** A run fails if any of these happens:
- it is below the floor;
- the policy raises an exception or breaks a harness rule;
- the network is invoked outside a counted forward;
- the records are missing, incomplete or impossible.

A failed run receives the worst value in every metric (0, 0, 0).

## Policy interface

```python
class MyPolicy:
    def __init__(self, **kwargs): ...
    def start(self, view) -> dict   # after the prompt prefill (not counted)
    def step(self, view) -> dict    # after every counted decode forward
```

**Window.** Each problem has a window of up to `MAX_WINDOW = 32` slots that
starts at the first uncommitted output position. A slot either holds a token or
is masked. In each counted forward, every window slot is one token instance:
- filled slots are fed as their token;
- masked slots are fed as the mask token.

The harness arranges the inputs so that every slot can attend to the committed
text and to every filled slot of the window. It does this under the model's
causal attention with the true positions.

**`view` attributes** (per problem, logical order):

| attribute | content |
|---|---|
| `slots` | window as processed (`-1` = masked) |
| `mask_token`, `mask_entropy`, `mask_prob`, `mask_prob2` | prediction for a masked slot's own position (`None` at filled slots) |
| `ar_token`, `ar_entropy`, `ar_prob`, `ar_prob2` | length `len(slots)+1`: next-token prediction for slot `i` from the input at slot `i-1`. For `i == 0` it comes from the last committed token. `None` where the previous input was a masked slot. |
| `mask_logits(i)`, `ar_logits(i)` | full float logits rows |
| `committed`, `n_forwards`, `uid` | committed tokens, forwards so far, opaque id |
| `max_window`, `max_new_tokens` | the limits |

**Action dict** (all keys optional):

| key | meaning |
|---|---|
| `commit` | number of leading filled slots to make final (≤ the number of leading slots that were filled in the forward just run). Committed tokens are final output. |
| `remask` | list of uncommitted filled slots to turn back into masks |
| `fill` | `{slot_index: "mask" or "ar"}`: put the argmax of that prediction into a masked slot of the next window |
| `window` | size of the next window, 1..32 (truncates, or appends masked slots) |

The evaluator only takes tokens through `fill` from its own predictions. A policy
cannot write arbitrary tokens, read the answers, or run extra forwards.
Generation ends at:
- a stop token, the stop strings, or 512 tokens;
- or 1024 forwards for one problem.

## Baselines (all through the same harness)

The evaluator owns the baselines. Both scripts always score these three names
with their own copy of the baseline code (`eval/<split>/baselines.py`) and
fixed settings, whatever `outputs/` holds under those names.

| submission | idea | test accuracy | test tokens/forward |
|---|---|---|---|
| `ar_decoding` | sequential next-token decoding (1 token per forward) | 0.9123 | 1.000 |
| `one_position_per_step` | one masked position resolved per forward | 0.9050 | 0.995 |
| `blockwise_decoding` | fixed blocks, a block is committed only once fully resolved | 0.8973 | 1.544 |
| `wedlm_streaming` | reference method | 0.8913 | 1.862 |

## Ranking

A submission is ranked by the sum over metrics of |coefficient| × (improvement
over `wedlm_streaming` in the metric's better direction) / spread of that metric
across ranked attempts. Only `results` in the two score files count.
