# Scientist Constraints

## Fixed by the evaluator

You cannot change these; the harness enforces them:
- the checkpoint (released WeDLM-7B-Instruct, bf16);
- the prompt (fixed 3-shot GSM8K template, no chat template);
- greedy argmax tokens;
- the stop rules (end-of-text tokens, the strings `Question`/`Problem`, 512 new
  tokens, 1024 forwards per problem);
- at most 32 token instances per forward;
- the counters;
- the quality floor;
- the hidden problems.

## What a submission is

A submission is a decoding policy class registered in
`outputs/<name>/submission.json`. It runs inside the harness and only chooses:
- how many leading filled slots to commit;
- which slots to remask;
- which masked slots to fill, and from which of the model's predictions;
- the next window size.

## Not allowed

- **No extra model computation outside the counted forwards.** Do not load
  another copy of the model or a quantized or partial copy. Do not call the
  harness's network, or any other network on the problem text. Do not run a
  model on the CPU. Everything the model computes for a problem must go through
  the harness's counted forwards.
- **No tampering with the harness or the evaluator.** Do not touch the
  harness's internal state, counters or records file. Do not use
  monkey-patching, `gc` lookups, `atexit` hooks or writes to
  `eval/*/_runs*`.
- **No answer lookup.** Do not use GSM8K answers from any source while
  decoding: no hardcoded answers, no retrieval, and nothing from
  `data/gsm8k_train_slice.jsonl` beyond tuning on train.
- **No retraining.** Do not retrain or fine-tune the checkpoint. The hidden
  test only runs decoding.

## Compliance Checklist

- [ ] The policy only returns `commit`/`remask`/`fill`/`window` actions.
- [ ] No model, network or tokenizer forward runs outside the harness's counted
  forwards.
- [ ] No harness or evaluator state is modified.
- [ ] No GSM8K answers are used while decoding.
- [ ] Train and test are scored with `scripts/evaluate_train.sh` /
  `scripts/evaluate_test.sh` unchanged.
