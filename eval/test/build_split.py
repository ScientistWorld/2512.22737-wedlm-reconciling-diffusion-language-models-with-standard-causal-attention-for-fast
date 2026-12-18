#!/usr/bin/env python3
"""Build the GSM8K splits used by the gym (run once; outputs are committed).

    python eval/test/build_split.py --gsm8k-test <test.jsonl> --gsm8k-train <train.jsonl>

Raw files: https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{train,test}.jsonl

* hidden test (this directory): all 1319 GSM8K test questions plus 1681 GSM8K
  train questions, shuffled, with opaque ids.  Questions go to ``items.jsonl``;
  answers go to ``labels.jsonl`` and are read by the evaluator only after decoding.
* visible train slice (``data/gsm8k_train_slice.jsonl``): 400 other GSM8K train
  questions with answers.  The few-shot exemplar question used in the prompt is
  excluded from both.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEED = 20251226
N_TRAIN_VISIBLE = 400
N_TRAIN_HIDDEN = 1681
EXEMPLAR = "James hires a horse-drawn carriage from 5 PM to 9 PM."


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def final_answer(answer: str) -> str:
    match = re.search(r"####\s*(.+)$", answer.strip())
    if not match:
        raise ValueError(answer)
    return match.group(1).strip().replace(",", "")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gsm8k-test", required=True)
    parser.add_argument("--gsm8k-train", required=True)
    args = parser.parse_args()
    test = read_jsonl(Path(args.gsm8k_test))
    train = [r for r in read_jsonl(Path(args.gsm8k_train)) if EXEMPLAR not in r["question"]]
    rng = random.Random(SEED)
    order = list(range(len(train)))
    rng.shuffle(order)
    visible = [train[i] for i in order[:N_TRAIN_VISIBLE]]
    hidden = [train[i] for i in order[N_TRAIN_VISIBLE:N_TRAIN_VISIBLE + N_TRAIN_HIDDEN]] + test
    rng.shuffle(hidden)

    with (HERE / "items.jsonl").open("w", encoding="utf-8") as items, \
            (HERE / "labels.jsonl").open("w", encoding="utf-8") as labels:
        for k, row in enumerate(hidden):
            uid = f"h{k:04d}"
            items.write(json.dumps({"id": uid, "question": row["question"]}) + "\n")
            labels.write(json.dumps({"id": uid, "answer": final_answer(row["answer"])}) + "\n")
    with (ROOT / "data" / "gsm8k_train_slice.jsonl").open("w", encoding="utf-8") as out:
        for k, row in enumerate(visible):
            out.write(json.dumps({"id": f"t{k:04d}", "question": row["question"],
                                  "answer": final_answer(row["answer"])}) + "\n")
    print(f"hidden test items: {len(hidden)}; visible train items: {len(visible)}")


if __name__ == "__main__":
    main()
