#!/usr/bin/env python3
"""Train-slice evaluator for the GSM8K parallel-decoding experiment.

Every submission on disk (``outputs/<name>/submission.json``) is run through the
evaluator-owned decoding harness (``harness.py`` in this directory) on the visible
GSM8K train slice (``data/gsm8k_train_slice.jsonl``).  Each submission runs in its own subprocess.
The harness counts every network forward and every token instance itself; the
policy only chooses which model predictions to accept.  After all decoding has
finished, the answers are loaded and every scored number is recomputed from the
raw per-item harness records (token ids are re-decoded here, not trusted).

A submission that crashes, breaks the harness rules, returns impossible records,
or falls below the fixed quality floor is scored as failed: it receives the worst
value in every scored metric.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SLICE = "train"
EXPERIMENT = "gsm8k_parallel_decoding"
ITEMS = ROOT / "data" / "gsm8k_train_slice.jsonl"
LABELS = ITEMS
CONFIG = HERE / "config.json"
RUNS = HERE / "_runs"
MODEL_DIR = ROOT / "data" / "downloads" / "WeDLM-7B-Instruct"
MAX_WINDOW = 32
MAX_NEW_TOKENS = 512
WORST = {"gsm8k_accuracy": 0.0, "tokens_per_forward": 0.0, "prefix_cacheability": 0.0}
STOP_STRINGS = ("Question", "Problem")
NUMBER_RE = re.compile(r"-?(?:\d+\.?\d*|\.\d+)")


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


# Baselines are owned by the evaluator: they are always scored, always with this
# directory's own copy of their code and settings, whatever outputs/ holds.
BASELINES = {
    "ar_decoding": ("ARDecodingPolicy", {}),
    "blockwise_decoding": ("BlockwiseDecodingPolicy",
                           {"block_size": 16, "entropy_threshold": 0.4, "pos_penalty": 0.02}),
    "one_position_per_step": ("OnePositionPerStepPolicy", {"window_size": 6, "pos_penalty": 0.10}),
}


def discover(outputs_dir: Path, spec_dir: Path) -> list[Path]:
    subs = {}
    if outputs_dir.is_dir():
        subs = {p.parent.name: p.parent for p in outputs_dir.glob("*/submission.json")}
    for name, (cls, kwargs) in BASELINES.items():
        d = spec_dir / name
        d.mkdir(parents=True, exist_ok=True)
        policy = f"{(HERE / 'baselines.py').relative_to(ROOT).as_posix()}:{cls}"
        (d / "submission.json").write_text(json.dumps({"method": name, "policy": policy, "kwargs": kwargs}))
        subs[name] = d
    return [subs[k] for k in sorted(subs)]


# ------------------------------------------------------------------------------------
# child: decode one submission
# ------------------------------------------------------------------------------------


def run_child(sub_dir: Path, out_path: Path, lanes: int, limit: int | None) -> None:
    sys.path.insert(0, str(HERE))
    import harness  # noqa: E402  (this directory's harness)

    items = read_jsonl(ITEMS)
    if limit:
        items = items[:limit]
    h = harness.Harness(MODEL_DIR, MODEL_DIR, [it["question"] for it in items], n_lanes=lanes)
    policy = harness.load_policy(sub_dir, ROOT)
    t0 = time.time()
    records = h.run(policy)
    meta = {
        "submission": sub_dir.name,
        "n_items": len(items),
        "harness_forwards": h.model.calls,
        "network_calls": h.model.hook_calls,
        "decode_seconds": round(time.time() - t0, 1),
    }
    tmp = out_path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({"_meta": meta}) + "\n")
        for rec in records:
            handle.write(json.dumps(rec) + "\n")
    os.replace(tmp, out_path)


# ------------------------------------------------------------------------------------
# scoring (parent)
# ------------------------------------------------------------------------------------


class ByteLevelDecoder:
    """Exact decoder for the model's byte-level BPE vocabulary (tokenizer.json).

    Scoring re-decodes the harness token ids with this decoder instead of trusting
    any text field, and needs no tokenizer library.
    """

    def __init__(self, tokenizer_json: Path):
        spec = json.loads(tokenizer_json.read_text(encoding="utf-8"))
        vocab = spec["model"]["vocab"]
        self.pieces = {idx: piece for piece, idx in vocab.items()}
        self.added = {t["id"]: (t["content"], bool(t.get("special"))) for t in spec.get("added_tokens", [])}
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\u00a1"), ord("\u00ac") + 1)) + \
            list(range(ord("\u00ae"), ord("\u00ff") + 1))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        self.byte_of = {chr(c): b for b, c in zip(bs, cs)}

    def decode(self, ids: list[int]) -> str:
        out = bytearray()
        for i in ids:
            if i in self.added:
                content, special = self.added[i]
                if not special:
                    out += content.encode("utf-8")
                continue
            piece = self.pieces.get(i)
            if piece is None:
                continue
            out += bytes(self.byte_of[ch] for ch in piece)
        return out.decode("utf-8", errors="replace")


def _numbers(text: str) -> list[str]:
    return NUMBER_RE.findall(text.replace(",", ""))


def extract_answer(text: str) -> str | None:
    text = text.split("Question:")[0]
    if "####" in text:
        nums = _numbers(text.split("####")[-1].strip())
        if nums:
            return nums[0]
    nums = _numbers(text)
    return nums[-1] if nums else None


def is_correct(pred: str | None, ref: str) -> bool:
    if pred is None:
        return False
    try:
        a, b = float(pred), float(ref)
    except ValueError:
        return pred == ref
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) < 1e-6


def _int(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"expected int, got {value!r}")
    return value


def score_records(path: Path, n_items: int, labels: list[str], tokenizer, floor: float) -> tuple[dict, dict]:
    """Return (metrics, diagnostics). Raises ValueError for impossible records."""
    rows = read_jsonl(path)
    if not rows or "_meta" not in rows[0]:
        raise ValueError("missing run metadata")
    meta, recs = rows[0]["_meta"], rows[1:]
    if _int(meta.get("harness_forwards")) != _int(meta.get("network_calls")):
        raise ValueError("network invoked outside counted forwards")
    if len(recs) != n_items or sorted(_int(r.get("index")) for r in recs) != list(range(n_items)):
        raise ValueError("records do not cover every item exactly once")
    correct = gen = fwd = inst = decode_mismatch = 0
    reasons: dict[str, int] = {}
    for r in recs:
        toks = r.get("token_ids")
        if not isinstance(toks, list) or not all(isinstance(t, int) and 0 <= t < 152064 for t in toks):
            raise ValueError("invalid token ids")
        n_gen, n_fwd, n_inst = len(toks), _int(r.get("n_forwards")), _int(r.get("n_token_instances"))
        if n_gen != _int(r.get("n_generated")):
            raise ValueError("n_generated does not match token ids")
        if not (1 <= n_fwd <= 2 * MAX_NEW_TOKENS and n_fwd <= n_inst <= n_fwd * MAX_WINDOW
                and n_gen <= MAX_NEW_TOKENS and n_gen <= n_inst):
            raise ValueError(f"impossible counters gen={n_gen} fwd={n_fwd} inst={n_inst}")
        text = tokenizer.decode(toks)
        if text != r.get("text"):
            decode_mismatch += 1
        for stop in STOP_STRINGS:
            text = text.split(stop)[0]
        correct += is_correct(extract_answer(text), labels[r["index"]])
        gen, fwd, inst = gen + n_gen, fwd + n_fwd, inst + n_inst
        reason = str(r.get("finish_reason", ""))
        reasons[reason] = reasons.get(reason, 0) + 1
    metrics = {
        "gsm8k_accuracy": correct / n_items,
        "tokens_per_forward": gen / fwd,
        "prefix_cacheability": gen / inst,
    }
    diag = {
        "status": "ok",
        "n_items": n_items,
        "mean_generated_tokens": gen / n_items,
        "mean_forwards": fwd / n_items,
        "finish_reasons": reasons,
        "decode_seconds": meta.get("decode_seconds"),
        "decoder_text_mismatches": decode_mismatch,
    }
    if metrics["gsm8k_accuracy"] < floor:
        diag = {**diag, "status": "failed: accuracy below quality floor",
                "raw_metrics": metrics, "accuracy_floor": floor}
        metrics = dict(WORST)
    return metrics, diag


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--scores", default="scoring/scores_train.json")
    parser.add_argument("--lanes", type=int, default=96)
    parser.add_argument("--child", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--out", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--limit", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--only", nargs="*", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--rescore", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--runs-dir", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--resume", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    global RUNS
    if args.runs_dir:
        RUNS = ROOT / args.runs_dir

    if args.child:
        run_child(Path(args.child), Path(args.out), args.lanes, args.limit)
        return

    scores_path = ROOT / args.scores
    if scores_path.exists():
        scores_path.unlink()
    if not (args.rescore or args.resume):
        shutil.rmtree(RUNS, ignore_errors=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    subs = discover(ROOT / args.outputs_dir, RUNS / "_baseline_specs")
    if args.only:
        subs = [s for s in subs if s.name in set(args.only)]
    n_items = len(read_jsonl(ITEMS))
    if args.limit:
        n_items = min(n_items, args.limit)

    statuses: dict[str, str] = {}
    if not args.rescore:
        for sub in subs:
            out = RUNS / f"{sub.name}.jsonl"
            log = RUNS / f"{sub.name}.log"
            if args.resume and out.exists():
                statuses[sub.name] = "resumed"
                continue
            cmd = [sys.executable, str(Path(__file__).resolve()), "--child", str(sub), "--out", str(out),
                   "--lanes", str(args.lanes)]
            if args.limit:
                cmd += ["--limit", str(args.limit)]
            t0 = time.time()
            with log.open("w") as handle:
                rc = subprocess.call(cmd, stdout=handle, stderr=subprocess.STDOUT, cwd=str(ROOT))
            statuses[sub.name] = f"rc={rc}"
            print(f"[train] {sub.name}: rc={rc} in {time.time() - t0:.0f}s", flush=True)

    try:
        results, diagnostics, floor = score_all(subs, statuses, n_items)
    except Exception as exc:  # evaluator failure: every submission is a failed run
        traceback.print_exc()
        results = {s.name: dict(WORST) for s in subs}
        diagnostics = {s.name: {"status": f"failed: evaluator error {exc}"} for s in subs}
        floor = None
    write_scores(scores_path, subs, results, diagnostics, n_items, floor)


def _last_error(name: str) -> str:
    log = RUNS / f"{name}.log"
    if not log.exists():
        return "no log"
    lines = [ln.strip() for ln in log.read_text(errors="replace").splitlines() if ln.strip()]
    errs = [ln for ln in lines if "Error" in ln or "Exception" in ln]
    return (errs or lines or ["empty log"])[-1][:300]


def score_all(subs, statuses, n_items):
    # Answers are loaded only now, after every policy has finished decoding.
    labels_by_id = {row["id"]: str(row["answer"]) for row in read_jsonl(LABELS)}
    items = read_jsonl(ITEMS)[:n_items]
    labels = [labels_by_id[it["id"]] for it in items]
    config = json.loads(CONFIG.read_text())
    floor = float(config["accuracy_floor"])
    tokenizer = None
    try:
        tokenizer = ByteLevelDecoder(MODEL_DIR / "tokenizer.json")
    except Exception:
        traceback.print_exc()

    results, diagnostics = {}, {}
    for sub in subs:
        out = RUNS / f"{sub.name}.jsonl"
        try:
            if tokenizer is None:
                raise RuntimeError("tokenizer unavailable")
            if not out.exists():
                raise RuntimeError(f"no harness records ({statuses.get(sub.name, 'not run')}; {_last_error(sub.name)})")
            metrics, diag = score_records(out, n_items, labels, tokenizer, floor)
        except Exception as exc:  # failed run -> worst value in every scored metric
            metrics, diag = dict(WORST), {"status": f"failed: {exc}"}
        results[sub.name] = metrics
        diagnostics[sub.name] = diag
    return results, diagnostics, floor


def write_scores(scores_path, subs, results, diagnostics, n_items, floor):
    scores = {
        "_meta": {
            "slice": SLICE,
            "n_items": n_items,
            "accuracy_floor": floor,
            "max_window": MAX_WINDOW,
            "max_new_tokens": MAX_NEW_TOKENS,
            "submissions": [s.name for s in subs],
        },
        "experiments": {
            EXPERIMENT: {
                "_meta": {"slice": SLICE, "n_items": n_items},
                "results": results,
                "_diagnostics": diagnostics,
            }
        },
    }
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
