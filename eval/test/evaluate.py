#!/usr/bin/env python3
"""Score the held-out test slice from pre-generated prediction artifacts."""

from __future__ import annotations

import argparse
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SLICE = "test"
EXPERIMENT = "curated_math_quality_efficiency"
TASK_IDS = ("arith_002", "arith_004", "arith_006")
ANSWER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_number(value: str) -> str:
    try:
        decimal = Decimal(value)
    except InvalidOperation:
        return value
    if decimal == decimal.to_integral_value():
        return str(int(decimal))
    return format(decimal.normalize(), "f")


def extract_numbers(text: str) -> list[str]:
    return [normalize_number(match.group(0)) for match in ANSWER_RE.finditer(text)]


def is_correct(generation: str, answer: str) -> bool:
    numbers = extract_numbers(generation)
    return bool(numbers) and numbers[-1] == str(answer)


def load_dataset() -> dict[str, dict]:
    rows = read_jsonl(ROOT / "data" / "curated_reasoning.jsonl")
    dataset = {str(row["task_id"]): row for row in rows}
    missing = [task_id for task_id in TASK_IDS if task_id not in dataset]
    if missing:
        raise ValueError(f"{SLICE} split task ids missing from dataset: {missing}")
    return dataset


def load_train_methods(path: Path) -> set[str]:
    if not path.exists():
        return set()
    data = load_json(path)
    experiment = data.get("experiments", {}).get(EXPERIMENT, {})
    results = experiment.get("results", {})
    if not isinstance(results, dict):
        raise ValueError(f"{path} does not contain experiments.{EXPERIMENT}.results")
    return {name for name in results if not str(name).startswith("_")}


def method_name(output_dir: Path, predictions: list[dict], generation_metrics: dict) -> str:
    return str(
        generation_metrics.get(
            "method",
            predictions[0].get("method", output_dir.name) if predictions else output_dir.name,
        )
    )


def efficiency_metrics(generation_metrics: dict) -> dict[str, float | int]:
    tokens_per_forward = float(generation_metrics.get("tokens_per_forward", 0.0))
    decode_forwards = int(generation_metrics.get("decode_forwards", 0))
    decode_tokens = int(generation_metrics.get("decode_tokens", 0))
    window_size = int(generation_metrics.get("window_size", 0))
    decode_token_instances = int(
        generation_metrics.get("decode_token_instances", decode_forwards * window_size)
    )
    prefix_cacheability = (
        min(decode_tokens / decode_token_instances, 1.0)
        if decode_token_instances > 0
        else float(generation_metrics.get("prefix_cacheability", 0.0))
    )
    return {
        "tokens_per_forward": tokens_per_forward,
        "prefix_cacheability": prefix_cacheability,
        "decode_forwards": decode_forwards,
    }


def accounting_consistency(predictions: list[dict], generation_metrics: dict) -> float:
    observed_tokens = sum(len(item.get("token_ids", [])) for item in predictions)
    reported_tokens = int(generation_metrics.get("decode_tokens", 0))
    reported_forwards = int(generation_metrics.get("decode_forwards", 0))
    reported_tokens_per_forward = float(generation_metrics.get("tokens_per_forward", 0.0))
    window_size = int(generation_metrics.get("window_size", 0))
    reported_instances = int(
        generation_metrics.get("decode_token_instances", reported_forwards * window_size)
    )

    token_score = 1.0 - (
        abs(reported_tokens - observed_tokens) / max(reported_tokens, observed_tokens, 1)
    )
    if reported_tokens > 0 and reported_forwards > 0:
        implied_tpf = reported_tokens / reported_forwards
        tpf_score = 1.0 - (
            abs(reported_tokens_per_forward - implied_tpf)
            / max(abs(reported_tokens_per_forward), abs(implied_tpf), 1.0)
        )
        instance_score = 1.0 if reported_instances >= reported_tokens else (
            reported_instances / reported_tokens
        )
    else:
        tpf_score = 1.0 if reported_tokens == 0 and reported_forwards == 0 else 0.0
        instance_score = tpf_score

    return max(0.0, min(1.0, (token_score + tpf_score + instance_score) / 3.0))


def evaluate_method(output_dir: Path, dataset: dict[str, dict]) -> tuple[str, dict]:
    predictions_path = output_dir / "predictions.jsonl"
    metrics_path = output_dir / "generation_metrics.json"
    predictions = read_jsonl(predictions_path)
    generation_metrics = load_json(metrics_path)
    method = method_name(output_dir, predictions, generation_metrics)

    by_task: dict[str, dict] = {}
    for item in predictions:
        task_id = str(item.get("task_id", ""))
        if task_id in TASK_IDS and task_id not in by_task:
            by_task[task_id] = item

    correct = 0
    prompt_matches = 0
    for task_id in TASK_IDS:
        item = by_task.get(task_id)
        if item and str(item.get("prompt", "")) == str(dataset[task_id]["prompt"]):
            prompt_matches += 1
        if item and is_correct(str(item.get("generation", "")), str(dataset[task_id]["answer"])):
            correct += 1

    metrics = {
        "exact_answer_accuracy": correct / len(TASK_IDS),
        "slice_coverage": len(by_task) / len(TASK_IDS),
        "prompt_match_rate": prompt_matches / len(TASK_IDS),
        "artifact_accounting_consistency": accounting_consistency(
            predictions, generation_metrics
        ),
        **efficiency_metrics(generation_metrics),
    }
    return method, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dirs",
        nargs="+",
        required=True,
        help="Directories containing predictions.jsonl and generation_metrics.json",
    )
    parser.add_argument("--scores", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    args = parser.parse_args()

    train_methods = load_train_methods(ROOT / args.train_scores)
    dataset = load_dataset()
    all_results = {}
    output_dirs = []
    for rel_dir in args.output_dirs:
        output_dir = ROOT / rel_dir
        if not (output_dir / "predictions.jsonl").exists():
            continue
        method, metrics = evaluate_method(output_dir, dataset)
        if method in all_results:
            raise ValueError(f"duplicate method name in prediction artifacts: {method}")
        all_results[method] = metrics
        output_dirs.append(str(output_dir.relative_to(ROOT)))

    if train_methods:
        missing = sorted(train_methods - set(all_results))
        if missing:
            raise ValueError(f"test artifacts missing methods scored on train: {missing}")
        results = {method: all_results[method] for method in sorted(train_methods)}
    else:
        results = dict(sorted(all_results.items()))

    if not results:
        raise ValueError("no prediction artifacts were scored")

    scores = {
        "_meta": {
            "slice": SLICE,
            "split": "deterministic_even_task_ids",
            "task_ids": list(TASK_IDS),
            "train_scores": args.train_scores,
            "output_dirs": output_dirs,
        },
        "experiments": {
            EXPERIMENT: {
                "_meta": {"slice": SLICE, "task_ids": list(TASK_IDS)},
                "results": results,
            }
        },
    }
    scores_path = ROOT / args.scores
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
