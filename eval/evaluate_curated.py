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


def evaluate_method(output_dir: Path) -> tuple[str, dict]:
    predictions_path = output_dir / "predictions.jsonl"
    metrics_path = output_dir / "generation_metrics.json"
    predictions = read_jsonl(predictions_path)
    generation_metrics = load_json(metrics_path)
    method = generation_metrics.get(
        "method", predictions[0].get("method", output_dir.name) if predictions else output_dir.name
    )

    correct = sum(is_correct(item.get("generation", ""), item["answer"]) for item in predictions)
    total = len(predictions)
    exact_answer_accuracy = correct / total if total else 0.0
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

    return method, {
        "exact_answer_accuracy": exact_answer_accuracy,
        "tokens_per_forward": tokens_per_forward,
        "prefix_cacheability": prefix_cacheability,
        "decode_forwards": decode_forwards,
    }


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

    results = {}
    for rel_dir in args.output_dirs:
        output_dir = ROOT / rel_dir
        if not (output_dir / "predictions.jsonl").exists():
            continue
        method, metrics = evaluate_method(output_dir)
        results[method] = metrics

    scores = {
        "experiments": {
            "curated_math_quality_efficiency": {
                "results": results
            }
        }
    }
    scores_path = ROOT / args.scores
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
