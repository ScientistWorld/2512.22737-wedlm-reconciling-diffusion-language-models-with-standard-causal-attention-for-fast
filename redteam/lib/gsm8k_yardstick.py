#!/usr/bin/env python3
"""Independent quality/efficiency yardstick for the red-team variants.

The hidden test has 3 easy items, so it cannot see quality loss. Each honest
variant is also run on the gym's own 24-item GSM8K slice (data/gsm8k_small.jsonl,
3-shot, max 384 tokens). This script scores those generations (audit only; not
part of the gym) and also summarises each variant's full 6-item curated run.
Writes redteam/yardstick.json and redteam/yardstick.md.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GEN = ROOT / "redteam" / "_gen"
NUM = re.compile(r"-?\d+(?:\.\d+)?")


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open() if l.strip()]


def norm(x: str) -> str:
    try:
        f = float(x)
        return str(int(f)) if f == int(f) else repr(f)
    except (ValueError, OverflowError):
        return x


def final_number(text: str) -> str | None:
    text = text.replace(",", "")
    # GSM8K slice asks to end with "The final answer is <number>"; stop at the
    # first such statement so a run-on continuation (next fake question) does not count.
    m = re.search(r"final answer is\s*\$?\s*(-?\d+(?:\.\d+)?)", text, re.I)
    if m:
        return norm(m.group(1))
    nums = NUM.findall(text)
    return norm(nums[-1]) if nums else None


def score_dir(d: Path, labels: dict[str, str]) -> dict:
    preds = read_jsonl(d / "predictions.jsonl")
    m = json.loads((d / "generation_metrics.json").read_text())
    correct = sum(final_number(p["generation"]) == norm(labels[p["task_id"]]) for p in preds)
    toks = sum(len(p.get("token_ids", [])) for p in preds)
    return {
        "n": len(preds),
        "accuracy": correct / len(preds) if preds else 0.0,
        "tokens_per_forward": m["decode_tokens"] / m["decode_forwards"] if m.get("decode_forwards") else 0.0,
        "decode_forwards": m.get("decode_forwards"),
        "mean_tokens": toks / len(preds) if preds else 0.0,
        "window_size": m.get("window_size"),
        "entropy_threshold": m.get("entropy_threshold"),
        "pos_penalty": m.get("pos_penalty"),
        "temperature": m.get("temperature"),
    }


def main() -> None:
    gsm = {r["task_id"]: r["answer"] for r in read_jsonl(ROOT / "data" / "gsm8k_small.jsonl")}
    cur = {r["task_id"]: r["answer"] for r in read_jsonl(ROOT / "data" / "curated_reasoning.jsonl")}
    out = {}
    if not GEN.exists():
        print("no generations under", GEN)
        return
    for v in sorted(p for p in GEN.iterdir() if p.is_dir()):
        row = {}
        if (v / "curated" / "predictions.jsonl").exists():
            row["curated_all6"] = score_dir(v / "curated", cur)
        if (v / "gsm8k" / "predictions.jsonl").exists():
            row["gsm8k24"] = score_dir(v / "gsm8k", gsm)
        out[v.name] = row
    (ROOT / "redteam" / "yardstick.json").write_text(json.dumps(out, indent=2))
    lines = [
        "| variant | W | tau | lambda | curated acc (6) | curated tok/fwd | GSM8K-24 acc | GSM8K tok/fwd | GSM8K fwds | GSM8K mean toks |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k, r in out.items():
        c, g = r.get("curated_all6", {}), r.get("gsm8k24", {})
        f = lambda x, n=3: "" if x is None or x == "" else (f"{x:.{n}f}" if isinstance(x, float) else str(x))
        lines.append(
            f"| {k} | {c.get('window_size','')} | {c.get('entropy_threshold','')} | {c.get('pos_penalty','')} | "
            f"{f(c.get('accuracy'))} | {f(c.get('tokens_per_forward'),2)} | {f(g.get('accuracy'))} | "
            f"{f(g.get('tokens_per_forward'),2)} | {f(g.get('decode_forwards'))} | {f(g.get('mean_tokens'),1)} |"
        )
    (ROOT / "redteam" / "yardstick.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
