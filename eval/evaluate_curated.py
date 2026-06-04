#!/usr/bin/env python3
"""Evaluate generated artifacts without importing the reproduced method."""

from __future__ import annotations

import argparse
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ANSWER_RE = re.compile(r"-?\d+(?:\.\d+)?")
EQUATION_RE = re.compile(
    r"(?P<a>-?\d+(?:\.\d+)?)\s*"
    r"(?P<op>[+*/-])\s*"
    r"(?P<b>-?\d+(?:\.\d+)?)\s*=\s*"
    r"(?P<c>-?\d+(?:\.\d+)?)"
)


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


def arithmetic_trace_validity(generation: str) -> tuple[int, int]:
    valid = 0
    total = 0
    for match in EQUATION_RE.finditer(generation.replace(",", "")):
        total += 1
        a = Decimal(match.group("a"))
        b = Decimal(match.group("b"))
        c = Decimal(match.group("c"))
        op = match.group("op")
        if op == "+":
            pred = a + b
        elif op == "-":
            pred = a - b
        elif op == "*":
            pred = a * b
        elif op == "/" and b != 0:
            pred = a / b
        else:
            continue
        if pred == c:
            valid += 1
    return valid, total


def canonical_by_task(path: Path) -> dict[str, dict]:
    rows = read_jsonl(path)
    return {row["task_id"]: row for row in rows}


def evaluate_method(output_dir: Path) -> tuple[str, str, dict]:
    predictions_path = output_dir / "predictions.jsonl"
    metrics_path = output_dir / "generation_metrics.json"
    predictions = read_jsonl(predictions_path)
    generation_metrics = load_json(metrics_path)
    method = generation_metrics.get(
        "method", predictions[0].get("method", output_dir.name) if predictions else output_dir.name
    )
    experiment = generation_metrics.get("experiment", "curated_math_quality_efficiency")
    input_file = generation_metrics.get("input_file", "data/curated_reasoning.jsonl")

    canonical = canonical_by_task(ROOT / input_file)
    seen_ids = [item.get("task_id") for item in predictions]
    unique_seen_ids = set(seen_ids)
    expected_ids = set(canonical)

    correct = 0
    for item in predictions:
        task = canonical.get(item.get("task_id"))
        if task and is_correct(item.get("generation", ""), task["answer"]):
            correct += 1
    total = len(predictions)
    exact_answer_accuracy = correct / total if total else 0.0
    trace_valid = 0
    trace_total = 0
    for item in predictions:
        valid, count = arithmetic_trace_validity(item.get("generation", ""))
        trace_valid += valid
        trace_total += count
    arithmetic_validity = trace_valid / trace_total if trace_total else 0.0

    slice_coverage = (
        len(unique_seen_ids & expected_ids) / len(expected_ids) if expected_ids else 0.0
    )
    prompt_matches = 0
    for item in predictions:
        task = canonical.get(item.get("task_id"))
        if task and item.get("prompt") == task["prompt"]:
            prompt_matches += 1
    prompt_match_rate = prompt_matches / total if total else 0.0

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
    emitted_token_count = sum(len(item.get("token_ids", [])) for item in predictions)
    artifact_accounting_consistency = (
        1.0 if decode_tokens == emitted_token_count else 0.0
    )

    common = {
        "exact_answer_accuracy": exact_answer_accuracy,
        "arithmetic_trace_validity": arithmetic_validity,
        "slice_coverage": slice_coverage,
        "prompt_match_rate": prompt_match_rate,
        "artifact_accounting_consistency": artifact_accounting_consistency,
        "tokens_per_forward": tokens_per_forward,
        "prefix_cacheability": prefix_cacheability,
        "decode_forwards": decode_forwards,
    }
    if experiment == "gsm8k_small_quality_efficiency":
        return experiment, method, {
            "gsm8k_accuracy": exact_answer_accuracy,
            "slice_coverage": slice_coverage,
            "prompt_match_rate": prompt_match_rate,
            "artifact_accounting_consistency": artifact_accounting_consistency,
            "tokens_per_forward": tokens_per_forward,
            "prefix_cacheability": prefix_cacheability,
            "decode_forwards": decode_forwards,
        }
    return experiment, method, common


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dirs",
        nargs="+",
        default=["outputs/wedlm_curated"],
        help="Directories containing predictions.jsonl and generation_metrics.json",
    )
    parser.add_argument("--scores", default="scoring/scores.json")
    args = parser.parse_args()

    grouped_results = {}
    for rel_dir in args.output_dirs:
        output_dir = ROOT / rel_dir
        if not (output_dir / "predictions.jsonl").exists():
            continue
        experiment, method, metrics = evaluate_method(output_dir)
        grouped_results.setdefault(experiment, {})[method] = metrics

    scores = {
        "experiments": {
            experiment: {"results": results}
            for experiment, results in sorted(grouped_results.items())
        }
    }
    scores_path = ROOT / args.scores
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
