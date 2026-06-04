# Evaluation

## Metrics

The reusable evaluator reads generation artifacts under `outputs/` and never
imports from `method/`.

- `exact_answer_accuracy`: fraction of curated examples where the final extracted
  number in the generated text matches the target answer. Higher is better.
- `gsm8k_accuracy`: fraction of GSM8K examples where the final extracted number
  in the generated text matches the target answer. Higher is better.
- `tokens_per_forward`: generated decode tokens divided by decode forward
  passes. Higher is better and represents a hardware-independent proxy for
  parallel decoding efficiency.
- `prefix_cacheability`: generated decode tokens divided by estimated decode
  token-instances processed in the active windows. Higher is better. This is a
  bounded proxy for the paper's cache-hit probability definition.
- `decode_forwards`: number of decode forward passes consumed by the run. Lower
  is better when answer quality is held fixed.
- `slice_coverage`: fraction of canonical examples represented exactly once in
  the submitted artifact. Higher is better.
- `prompt_match_rate`: fraction of submitted rows whose prompt text matches the
  canonical task prompt. Higher is better.
- `artifact_accounting_consistency`: consistency between emitted token IDs and
  reported decoding counters. Higher is better.
- `arithmetic_trace_validity`: fraction of simple numeric equations in the
  generated reasoning trace that evaluate correctly. Higher is better.

## Baselines and Targets

The baseline score in this workspace represents sequential one-token progress.
A submitted method should match baseline answer quality while improving useful
tokens committed per decoding forward. The curated arithmetic split is a fast
smoke test; `gsm8k_small_quality_efficiency` is the harder local target.

`scoring/reference.json` also records the paper's reported broad benchmark
quality and efficiency targets for context. Raw wall-clock speed is not used as
the local primary score because GPU hardware varies across jobs.

## Evaluation Protocol

Run generation first so each method writes `outputs/<method>/predictions.jsonl`
and `outputs/<method>/generation_metrics.json`. Then run:

```bash
bash scripts/evaluate.sh
python validate.py --compare
```

The evaluator recomputes answer accuracy against canonical labels from the
dataset path declared by each artifact's `generation_metrics.json` and reads
decoding counters from that same metadata file. It must not rerun generation or
synthesize method outputs.
