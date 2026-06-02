# Progress

## What Works

- The official WeDLM code release is vendored in `method/WeDLM`.
- `method/run_wedlm_curated.py` runs the official WeDLM engine on a small curated reasoning benchmark and writes predictions plus decode counters.
- `baseline/run_one_by_one.py` runs the same model with one-position-at-a-time decoding for an efficiency baseline.
- `eval/evaluate_curated.py` evaluates generated artifacts without importing from `method/`.
- `python validate.py` passes for the current structure.
- Audit on 2026-06-02 confirmed the method uses the released WeDLM engine rather than a surrogate, and the evaluator reads only method artifacts.

## Results

- No model-generated scores yet. The next submitted job will run WeDLM-7B-Instruct and the one-by-one baseline on the curated benchmark.

## Remaining

- Submit a GPU job to run `scripts/run.sh`.
- Inspect `scoring/scores.json` after the job and iterate if answer accuracy or decode counters are implausible.
- If the curated core claim is supported, expand with a larger GSM8K subset or additional entropy settings.

## Issues

- The shared model directory is read-only in this session, so released weights are being downloaded directly into gitignored `data/downloads/`.
- Sub-agent spawning failed due to an unrelated image-generation tool configuration error; paper extraction continued locally.
- Fixed an audit issue where `TARGETS.md` and `EXPERIMENTS.md` listed reference-only experiments that the evaluator does not write to `scores.json`.
- Removed raw wall-clock throughput from the reference-only streaming ablation metric, retaining the paper's relative speedup instead.

## Deviations from Paper

- Paper scale: Qwen2.5-7B/Qwen3-8B continued pretraining on 100B tokens and SFT on 10K internal examples. Workspace scale: released `tencent/WeDLM-7B-Instruct` weights are used directly because retraining the full model is outside the available budget.
- Paper evaluation: broad ARC, HellaSwag, MMLU, GSM8K, MATH, GPQA, MBPP, and HumanEval suites with vLLM throughput comparisons. Workspace evaluation: a small curated arithmetic benchmark with exact-answer scoring and decode token/forward counters. This preserves the core quality-plus-cache-friendly-efficiency claim while fitting the first GPU job.
