# Train/Test Evaluation Design Notes

## Checked

- Reviewed `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. They enumerate prediction artifact directories under `outputs/`, call the matching `eval/train/` or `eval/test/` evaluator, and write `scoring/scores_train.json` or `scoring/scores_test.json` respectively.
- Checked that neither wrapper hardcodes a method name; both discover methods from artifact directories.
- Checked `eval/train/` and `eval/test/` for cross-import leakage. The evaluators duplicate their logic and do not import from each other.
- Checked that the evaluators read method-produced artifacts (`predictions.jsonl` and `generation_metrics.json`) rather than regenerating method outputs inline.
- Checked `scoring/reference.json` for paper-agreement metric names and missing metric metadata.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs exist.

## Changed

- Added `prompt_match_rate` to both train and test evaluators. This scores whether each prediction preserves the canonical prompt text for the held task, making altered-task or answer-only artifacts easier to detect.
- Added `artifact_accounting_consistency` to both train and test evaluators. This compares reported `decode_tokens`, `decode_forwards`, `tokens_per_forward`, and token-instance accounting against the emitted `token_ids`, reducing the shortcut where a future method improves efficiency by editing metadata only.
- Added both new metrics to `scoring/reference.json` under `curated_math_quality_efficiency`.
- Added required `description` fields to all nonzero metrics in `scoring/reference.json`.

## Static Checks Run

- `bash -n scripts/evaluate_train.sh`
- `bash -n scripts/evaluate_test.sh`
- `python -m json.tool scoring/reference.json`
- `python validate.py --reference-only`
- `python -m py_compile eval/train/evaluate.py eval/test/evaluate.py`

## Runtime Concerns For Next Iteration

- The curated arithmetic split is still very small: three visible tasks and three held-out tasks. Exact-answer accuracy may saturate for many methods, so the new prompt and accounting checks are important but do not fully replace a larger or more diverse held-out set.
- The evaluation still depends on future methods producing `token_ids` if they want full `artifact_accounting_consistency`. Methods that produce correct generations but omit token IDs will be penalized on the accounting metric; this is intentional for efficiency claims, but the runner should confirm the artifact contract is clearly documented for future agents.
- The held-out test slice currently uses different task IDs from the same small curated dataset. It catches narrow train-task overfitting, but it is not a strong OOD split.
