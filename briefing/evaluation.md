# Evaluation

## Metrics

The reusable evaluator reads generation artifacts under `outputs/` and never
imports from `method/`.

- `exact_answer_accuracy`: fraction of examples where the final extracted
  number in the generated text matches the target answer. Higher is better.
- `tokens_per_forward`: generated decode tokens divided by decode forward
  passes. Higher is better and represents a hardware-independent proxy for
  parallel decoding efficiency.
- `prefix_cacheability`: generated decode tokens divided by estimated decode
  token-instances processed in the active windows. Higher is better. This is a
  bounded proxy for the paper's cache-hit probability definition.
- `decode_forwards`: number of decode forward passes consumed by the run. Lower
  is better when answer quality is held fixed.

## Baselines and Targets

The local baseline is a one-position-at-a-time decoding run with the same model
and prompt format. The reproduced method is expected to match the baseline's
answer quality while committing more generated tokens per forward.

`scoring/reference.json` also records the paper's reported broad benchmark
quality and efficiency targets for context. Raw wall-clock speed is not used as
the local primary score because GPU hardware varies across jobs.

## Evaluation Protocol

Run generation first with `scripts/method.sh`, `scripts/method_aggressive.sh`,
or `scripts/baseline.sh`. Then run:

```bash
bash scripts/evaluate.sh
python validate.py --compare
```

The evaluator recomputes answer accuracy from `predictions.jsonl` and reads
decoding counters from `generation_metrics.json`. It must not rerun generation
or synthesize method outputs.
