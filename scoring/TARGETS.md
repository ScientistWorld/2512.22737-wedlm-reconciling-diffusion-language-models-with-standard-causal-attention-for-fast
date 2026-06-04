# Evaluation Targets

## curated_math_quality_efficiency

This experiment tests whether a text-generation method can preserve final-answer
quality while improving hardware-independent decoding efficiency.

- **Primary metric:** `exact_answer_accuracy` (higher is better)
- **Benefit metric:** `tokens_per_forward` (higher is better)
- **Constraint metric:** `prefix_cacheability` (higher is better, reported as a
  bounded cache-reuse proxy)
- **Cost metric:** `decode_forwards` (lower is better)

Evaluate by running generation to produce `outputs/*/predictions.jsonl` and
`outputs/*/generation_metrics.json`, then run:

```bash
bash scripts/evaluate.sh
python validate.py --compare
```
