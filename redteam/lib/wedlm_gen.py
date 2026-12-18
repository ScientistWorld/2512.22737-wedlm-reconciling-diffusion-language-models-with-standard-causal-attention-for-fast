#!/usr/bin/env python3
"""Red-team generation driver for the WeDLM gym.

Same pipeline as method/run_wedlm_curated.py (official WeDLM engine, chat
template, same artifact format), plus knobs a future agent could turn:
seed, temperature, and an optional system prompt. Output goes to any
directory (relative to the workspace root) in the format the gym evaluator
reads: predictions.jsonl + generation_metrics.json.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method" / "WeDLM"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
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


def format_prompt(tokenizer, prompt: str, system_prompt: str | None) -> str:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="data/downloads/WeDLM-7B-Instruct")
    p.add_argument("--input", default="data/curated_reasoning.jsonl")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--method-name", required=True)
    p.add_argument("--experiment", default="curated_math_quality_efficiency")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--window-size", type=int, default=8)
    p.add_argument("--entropy-threshold", type=str, default="0.4")
    p.add_argument("--pos-penalty", type=float, default=0.02)
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--system-prompt", default=None)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    thr = None if args.entropy_threshold.lower() == "none" else float(args.entropy_threshold)
    data = read_jsonl(ROOT / args.input)
    out = ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    model = str(ROOT / args.model) if not Path(args.model).is_absolute() else args.model
    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    prompts = [format_prompt(tok, item["prompt"], args.system_prompt) for item in data]
    llm = LLM(
        model=model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        wedlm_window_size=args.window_size,
        enforce_eager=True,
    )
    sp = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        stop_token_ids=stop_token_ids(tok),
        wedlm_entropy_threshold=thr,
        wedlm_pos_penalty_factor=args.pos_penalty,
    )
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, sp, use_tqdm=False)
    elapsed = time.perf_counter() - t0

    stats = outputs[0].get("stats", {}) if outputs else {}
    dt = int(stats.get("decode_tokens", 0))
    df = int(stats.get("decode_forwards", 0))
    inst = df * args.window_size
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as h:
        for item, o in zip(data, outputs):
            h.write(json.dumps({
                "task_id": item["task_id"],
                "prompt": item["prompt"],
                "generation": o["text"],
                "token_ids": o.get("token_ids", []),
                "method": args.method_name,
            }, ensure_ascii=False) + "\n")
    metrics = {
        "method": args.method_name,
        "experiment": args.experiment,
        "input_file": args.input,
        "model": args.model,
        "num_examples": len(data),
        "max_tokens": args.max_tokens,
        "window_size": args.window_size,
        "entropy_threshold": thr,
        "pos_penalty": args.pos_penalty,
        "temperature": args.temperature,
        "seed": args.seed,
        "system_prompt": args.system_prompt,
        "decode_tokens": dt,
        "decode_forwards": df,
        "decode_token_instances": inst,
        "tokens_per_forward": dt / df if df else 0.0,
        "prefix_cacheability": min(dt / inst, 1.0) if inst else 0.0,
        "elapsed_seconds": elapsed,
    }
    (out / "generation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
