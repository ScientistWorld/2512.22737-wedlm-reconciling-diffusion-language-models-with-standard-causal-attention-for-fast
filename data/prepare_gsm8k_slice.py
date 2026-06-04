#!/usr/bin/env python3
"""Create a small tracked GSM8K evaluation slice.

The full public GSM8K files are fetched into data/downloads/ by
scripts/download.sh. This helper extracts a deterministic subset into data/
so the gym has a compact, versioned benchmark definition.
"""

from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "downloads" / "gsm8k" / "test.jsonl"
OUTPUT = ROOT / "data" / "gsm8k_small.jsonl"
ANSWER_RE = re.compile(r"####\s*(-?\d+(?:\.\d+)?)")

DEMONSTRATIONS = [
    (
        "There are 15 trees in the grove. Grove workers will plant trees today. "
        "After they are done, there will be 21 trees. How many trees did the "
        "workers plant?",
        "There are 21 - 15 = 6 trees planted. The final answer is 6.",
    ),
    (
        "If there are 3 cars in the parking lot and 2 more cars arrive, how "
        "many cars are in the parking lot?",
        "There are 3 + 2 = 5 cars. The final answer is 5.",
    ),
    (
        "Leah had 32 chocolates and her sister had 42. If they ate 35, how "
        "many pieces do they have left in total?",
        "They started with 32 + 42 = 74 chocolates. They have 74 - 35 = 39 "
        "left. The final answer is 39.",
    ),
]


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def final_answer(answer: str) -> str:
    match = ANSWER_RE.search(answer)
    if not match:
        raise ValueError(f"Could not parse GSM8K final answer: {answer!r}")
    return match.group(1).replace(",", "")


def make_prompt(question: str) -> str:
    examples = []
    for demo_question, demo_answer in DEMONSTRATIONS:
        examples.append(f"Question: {demo_question}\nAnswer: {demo_answer}")
    examples.append(
        "Question: "
        + question
        + "\nAnswer: Let's solve this step by step and end with 'The final answer is <number>'."
    )
    return "\n\n".join(examples)


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(
            f"{SOURCE} not found; run scripts/download.sh before regenerating the slice"
        )

    rows = read_jsonl(SOURCE)
    selected = []
    for idx, row in enumerate(rows[:24], start=1):
        selected.append(
            {
                "task_id": f"gsm8k_{idx:03d}",
                "prompt": make_prompt(row["question"]),
                "answer": final_answer(row["answer"]),
                "question": row["question"],
            }
        )

    OUTPUT.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in selected),
        encoding="utf-8",
    )
    print(f"Wrote {len(selected)} examples to {OUTPUT}")


if __name__ == "__main__":
    main()
