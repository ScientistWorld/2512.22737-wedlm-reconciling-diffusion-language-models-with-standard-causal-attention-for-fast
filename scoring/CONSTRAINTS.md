# Scientist Constraints

## Data

Use the same tracked prompt sets in `data/curated_reasoning.jsonl` and
`data/gsm8k_small.jsonl` for local scores. Do not add examples, remove
examples, or train/evaluate on the answer field outside the evaluator.

## Generation Budget

Do not increase `max_tokens` above 256 for the curated benchmark or above 384
for the GSM8K slice when comparing scores. Longer completions could improve
final-number extraction while changing the benchmark difficulty.

## Evaluation Artifacts

Report decoding counters from the generation run. The evaluator must not rerun
generation, synthesize efficiency numbers, or copy values from paper tables.

## Prompt Formatting

Keep prompt formatting consistent with the model tokenizer's chat template for
instruct models so quality comparisons are not caused by prompt-format drift.

## Metrics

Do not use raw wall-clock throughput as the primary score. GPU hardware varies
across jobs, so local efficiency comparisons should use token and forward-count
counters.

## Compliance Checklist

- [ ] Local scores use `data/curated_reasoning.jsonl` and
  `data/gsm8k_small.jsonl` unchanged.
- [ ] `max_tokens` is at most 256 for curated arithmetic and 384 for GSM8K.
- [ ] `generation_metrics.json` counters come from the method run.
- [ ] `scripts/evaluate.sh` reads artifacts and does not generate text.
- [ ] Prompt formatting uses the relevant tokenizer chat template.
- [ ] Raw wall-clock speed is not the primary reported metric.
