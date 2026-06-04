# Progress

## What Works

- The official WeDLM code release is vendored in `method/WeDLM`.
- `method/run_wedlm_curated.py` runs the official WeDLM engine on a small curated reasoning benchmark and writes predictions plus decode counters.
- `baseline/run_one_by_one.py` runs the same model with one-position-at-a-time decoding for an efficiency baseline.
- `eval/evaluate_curated.py` evaluates generated artifacts without importing from `method/`.
- `python validate.py` passes for the current structure.
- Audit on 2026-06-02 confirmed the method uses the released WeDLM engine rather than a surrogate, and the evaluator reads only method artifacts.
- Final audit on 2026-06-04 confirmed the current validated milestone is `core_claim_plus`.
- Continuation audit on 2026-06-04 rechecked implementation, evaluation, deliverables, and scripts after the milestone reset and restored `core_claim_plus`.

## Results

- Job `2d7ca828-01b` ran the released WeDLM decoder and the one-position baseline on all 6 curated prompts.
- Initial WeDLM result before the scoring-contract fix: exact-answer accuracy 0.667, tokens per forward 2.836, decode forwards 225.
- Initial one-position baseline result: exact-answer accuracy 0.500, tokens per forward 1.000, decode forwards 629.
- The nonzero exit came from `validate.py --compare` because `scores.json` included undeclared bookkeeping metrics (`decode_tokens`, `num_examples`).
- Job `8a75d279-d47` completed successfully after the fix.
- Clean WeDLM result: exact-answer accuracy 1.000, tokens per forward 3.074, decode forwards 258.
- Clean one-position baseline result: exact-answer accuracy 1.000, tokens per forward 1.000, decode forwards 845.
- Job `49d3d2b4-179` completed successfully with the added aggressive operating point.
- Aggressive WeDLM result: exact-answer accuracy 1.000, tokens per forward 4.843, decode forwards 172.
- Job `5849058a-943` reran the standard WeDLM setting, aggressive WeDLM setting, one-position baseline, evaluator, and `python validate.py --compare` successfully after fixing the cacheability proxy.
- Final validated scores: standard WeDLM 1.000 exact-answer accuracy, 3.074 tokens/forward, 258 decode forwards; aggressive WeDLM 1.000 exact-answer accuracy, 4.843 tokens/forward, 172 decode forwards; one-position baseline 1.000 exact-answer accuracy, 1.000 token/forward, 845 decode forwards.
- Continuation audit reran `bash scripts/evaluate.sh` and `python validate.py --compare`; both passed using the existing method artifacts.
- Packaging audit reran `bash scripts/evaluate.sh`, `bash scripts/evaluate_train.sh`,
  `bash scripts/evaluate_test.sh`, and `python validate.py --compare` after
  tightening canonical-label and artifact-integrity scoring; all passed.

## Remaining

- Higher milestones would require broad benchmark reproduction on GSM8K/MATH/code tasks or more paper ablations. The current environment is packaged and validated for the core quality-efficiency claim and one additional operating point, so the justified stopping milestone is `core_claim_plus`.

## Issues

- The shared model directory is read-only in this session, so released weights are being downloaded directly into gitignored `data/downloads/`.
- Sub-agent spawning failed due to an unrelated image-generation tool configuration error; paper extraction continued locally.
- Fixed an audit issue where `TARGETS.md` and `EXPERIMENTS.md` listed reference-only experiments that the evaluator does not write to `scores.json`.
- Removed raw wall-clock throughput from the reference-only streaming ablation metric, retaining the paper's relative speedup instead.
- Fixed the evaluator to write only metrics declared for `curated_math_quality_efficiency`.
- Added a second WeDLM operating point to test the quality-efficiency trade-off beyond the minimum core-claim setting.
- Expanded run succeeded and validates the additional operating point.
- Continuing audit found that the local `prefix_cacheability` metric had been
  incorrectly set equal to `tokens_per_forward`. It now uses a bounded
  generated-token / active-window-token-instance proxy aligned with Eq. 4.
- Job `5849058a-943` reran the method, aggressive setting, one-position
  baseline, evaluator, and `python validate.py --compare` successfully after
  the cacheability fix, restoring `core_claim_plus`.
- Continuation audit on 2026-06-04 confirmed that the implementation is the
  official WeDLM algorithm rather than a surrogate, `scripts/evaluate.sh` works
  standalone, and validation passes after cleaning template text from the
  briefing and scoring docs.
- Fixed an evaluation contract issue where curated accuracy trusted the answer
  field emitted in method artifacts. The evaluator now loads canonical answers
  and prompts from `data/curated_reasoning.jsonl`.
- Added `arithmetic_trace_validity`, `slice_coverage`, `prompt_match_rate`, and
  `artifact_accounting_consistency` to the standalone curated evaluator and
  regenerated `scoring/scores.json`.
- Made `scripts/evaluate.sh` discover arbitrary output directories and expanded
  `scripts/reproduce.sh` to run train/test evaluators plus `validate.py
  --compare`.

## Deviations from Paper

- Paper scale: Qwen2.5-7B/Qwen3-8B continued pretraining on 100B tokens and SFT on 10K internal examples. Workspace scale: released `tencent/WeDLM-7B-Instruct` weights are used directly because retraining the full model is outside the available budget.
- Paper evaluation: broad ARC, HellaSwag, MMLU, GSM8K, MATH, GPQA, MBPP, and HumanEval suites with vLLM throughput comparisons. Workspace evaluation: a small curated arithmetic benchmark with exact-answer scoring and decode token/forward counters. This preserves the core quality-plus-cache-friendly-efficiency claim while fitting the first GPU job.
