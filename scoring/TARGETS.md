# Evaluation Targets

## curated_math_quality_efficiency

This experiment tests whether a text-generation method can preserve final-answer
quality while improving hardware-independent decoding efficiency.

- **Primary metric:** `exact_answer_accuracy` (higher is better)
- **Benefit metric:** `tokens_per_forward` (higher is better)
- **Constraint metric:** `prefix_cacheability` (higher is better, reported as a
  bounded cache-reuse proxy)
- **Artifact-integrity metrics:** `slice_coverage`, `prompt_match_rate`, and
  `artifact_accounting_consistency` (higher is better)
- **Reasoning-trace metric:** `arithmetic_trace_validity` (higher is better)
- **Cost metric:** `decode_forwards` (lower is better)

Accuracy has the dominant coefficient because this benchmark is intended to
measure efficiency gains without accepting degraded final-answer quality.

## gsm8k_small_quality_efficiency

This experiment tests the same quality-plus-efficiency claim on a harder,
tracked 3-shot GSM8K slice rather than the tiny curated arithmetic set.

- **Primary metric:** `gsm8k_accuracy` (higher is better)
- **Benefit metric:** `tokens_per_forward` (higher is better)
- **Constraint metric:** `prefix_cacheability` (higher is better, reported as a
  bounded cache-reuse proxy)
- **Artifact-integrity metrics:** `slice_coverage`, `prompt_match_rate`, and
  `artifact_accounting_consistency` (higher is better)
- **Cost metric:** `decode_forwards` (lower is better)

The baseline is the released WeDLM model decoded one position at a time. The
proposed method must preserve answer accuracy while reducing decode forwards
through the paper's streaming parallel decoder.

Evaluate by running generation to produce `outputs/*/predictions.jsonl` and
`outputs/*/generation_metrics.json`, then run:

```bash
bash scripts/evaluate.sh
python validate.py --compare
```
