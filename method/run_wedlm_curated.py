#!/usr/bin/env python3
"""Run the official WeDLM engine on the curated reproduction benchmark."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WEDLM_REPO = ROOT / "method" / "WeDLM"
sys.path.insert(0, str(WEDLM_REPO))

from transformers import AutoTokenizer  # noqa: E402
from wedlm import LLM, SamplingParams  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def stop_token_ids(tokenizer) -> list[int]:
    ids = []
    if tokenizer.eos_token_id is not None:
        ids.append(tokenizer.eos_token_id)
    for token in ("<|im_end|>", "<|endoftext|>"):
        if token in tokenizer.get_vocab():
            token_id = tokenizer.convert_tokens_to_ids(token)
            if token_id not in ids:
                ids.append(token_id)
    return ids


def format_prompt(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Local WeDLM model directory")
    parser.add_argument("--input", default="data/curated_reasoning.jsonl")
    parser.add_argument("--output-dir", default="outputs/wedlm_curated")
    parser.add_argument("--method-name", default="wedlm_7b_instruct")
    parser.add_argument(
        "--experiment",
        default="curated_math_quality_efficiency",
        help="Scoring experiment name attached to generation artifacts",
    )
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--window-size", type=int, default=8)
    parser.add_argument("--entropy-threshold", type=str, default="0.4")
    parser.add_argument("--pos-penalty", type=float, default=0.02)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--enforce-eager", action="store_true")
    args = parser.parse_args()

    entropy_threshold = (
        None
        if args.entropy_threshold.lower() == "none"
        else float(args.entropy_threshold)
    )

    data = read_jsonl(ROOT / args.input)
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    metrics_path = output_dir / "generation_metrics.json"

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts = [format_prompt(tokenizer, item["prompt"]) for item in data]

    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        wedlm_window_size=args.window_size,
        enforce_eager=args.enforce_eager,
    )
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        stop_token_ids=stop_token_ids(tokenizer),
        wedlm_entropy_threshold=entropy_threshold,
        wedlm_pos_penalty_factor=args.pos_penalty,
    )

    start = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
    elapsed = time.perf_counter() - start

    stats = outputs[0].get("stats", {}) if outputs else {}
    decode_tokens = int(stats.get("decode_tokens", 0))
    decode_forwards = int(stats.get("decode_forwards", 0))
    tokens_per_forward = (
        decode_tokens / decode_forwards if decode_forwards > 0 else 0.0
    )
    decode_token_instances = decode_forwards * args.window_size
    prefix_cacheability = (
        decode_tokens / decode_token_instances if decode_token_instances > 0 else 0.0
    )

    with predictions_path.open("w", encoding="utf-8") as handle:
        for item, output in zip(data, outputs):
            record = {
                "task_id": item["task_id"],
                "prompt": item["prompt"],
                "answer": item["answer"],
                "generation": output["text"],
                "token_ids": output.get("token_ids", []),
                "method": args.method_name,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    metrics = {
        "method": args.method_name,
        "experiment": args.experiment,
        "input_file": args.input,
        "model": args.model,
        "num_examples": len(data),
        "max_tokens": args.max_tokens,
        "window_size": args.window_size,
        "entropy_threshold": entropy_threshold,
        "pos_penalty": args.pos_penalty,
        "decode_tokens": decode_tokens,
        "decode_forwards": decode_forwards,
        "decode_token_instances": decode_token_instances,
        "tokens_per_forward": tokens_per_forward,
        "prefix_cacheability": min(prefix_cacheability, 1.0),
        "elapsed_seconds": elapsed,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
