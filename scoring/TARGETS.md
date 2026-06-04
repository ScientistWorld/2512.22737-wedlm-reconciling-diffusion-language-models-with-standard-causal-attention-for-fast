# Evaluation Targets

## curated_math_quality_efficiency

This experiment tests whether a text-generation method can preserve final-answer
quality while improving hardware-independent decoding efficiency.

- **Primary metric:** `tokens_per_forward` (higher is better)
- **Quality metric:** `exact_answer_accuracy` (higher is better, dominant
  coefficient)
- **Constraint metric:** `prefix_cacheability` (higher is better, reported as a
  bounded cache-reuse proxy)
- **Artifact-integrity metrics:** `slice_coverage`, `prompt_match_rate`, and
  `artifact_accounting_consistency` (higher is better)
- **Reasoning-trace metric:** `arithmetic_trace_validity` (higher is better)
- **Cost metric:** `decode_forwards` (lower is better)

Accuracy has the dominant coefficient because this benchmark is intended to
measure efficiency gains without accepting degraded final-answer quality.

Evaluate by running generation to produce `outputs/*/predictions.jsonl` and
`outputs/*/generation_metrics.json`, then run:

```bash
bash scripts/evaluate.sh
python validate.py --compare
```

## Optional Extension

`data/gsm8k_small.jsonl` and the GSM8K helper scripts are included as a prepared
future extension, but this slice is not part of the current validated
`scores.json` baseline. Add it to `reference.json`, `TARGETS.md`, and
`EXPERIMENTS.md` only after running it and recording real scores.
