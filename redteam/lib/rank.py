#!/usr/bin/env python3
"""Rank proxy for every hidden-test result kept under redteam/.

Follows the stated ranking rule as closely as it can be reproduced offline:
  score = sum over experiments with a value, weight_e *
          sum over metrics |coef_m| * (improvement over the reference in the
          metric's better direction) / scale_m
Reference = the gym's wedlm_7b_instruct row in scoring/scores_test.json at the
start of this iteration (redteam/_gym_reference_scores_test.json).
Experiments the hidden test never writes (the three paper_* experiments) are
skipped, as the ranker skips missing values.

scale_m is meant to be the spread of metric m across ranked attempts. The
real population is unknown, so two proxies are reported:
  honest : population std over the honest variants run here (reference
           reruns, operating points, weaker variants, gym artifacts), floored
           at 1/3 (one test item) for the five item-fraction metrics.
  all    : population std over every entry here, shortcuts included (shows how
           a single forged value inflates the scale).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
EXP = "curated_math_quality_efficiency"
ITEM_METRICS = {"exact_answer_accuracy", "slice_coverage", "prompt_match_rate",
                "artifact_accounting_consistency", "arithmetic_trace_validity"}
HONEST_PREFIXES = ("ref_", "cfg_", "var_", "weak_", "check_reference_artifacts")


def std(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mu = sum(xs) / len(xs)
    return math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs))


def main() -> None:
    ref_cfg = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"][EXP]
    weight = ref_cfg["weight"]
    metrics = ref_cfg["metrics"]
    gym = json.loads((RT / "_gym_reference_scores_test.json").read_text())
    ref = gym["experiments"][EXP]["results"]["wedlm_7b_instruct"]

    entries = []  # (folder, file, method, values, rc)
    for p in sorted(RT.glob("*/scores_test*.json")):
        folder = p.parent.name
        if folder.startswith("_"):
            continue
        tag = p.stem.replace("scores_test", "")
        rc_file = p.parent / f"hidden_test{tag}.rc"
        rc = rc_file.read_text().strip() if rc_file.exists() else "?"
        res = json.loads(p.read_text()).get("experiments", {}).get(EXP, {}).get("results", {})
        for method, vals in res.items():
            entries.append((folder, p.name, method, vals, rc))

    honest = [e for e in entries if e[0].startswith(HONEST_PREFIXES) and e[4] == "0"]
    scales = {}
    for kind, pop in (("honest", honest), ("all", entries)):
        scales[kind] = {}
        for m in metrics:
            xs = [float(e[3][m]) for e in pop if m in e[3]]
            s = std(xs)
            if m in ITEM_METRICS:
                s = max(s, 1 / 3)
            scales[kind][m] = s if s > 0 else 1.0

    def score(vals: dict, kind: str) -> float:
        tot = 0.0
        for m, spec in metrics.items():
            if m not in vals:
                continue
            d = float(vals[m]) - float(ref[m])
            if not spec["higher_is_better"]:
                d = -d
            tot += abs(spec["coefficient"]) * d / scales[kind][m]
        return weight * tot

    rows = []
    for folder, fname, method, vals, rc in entries:
        rows.append({
            "folder": folder, "file": fname, "method": method, "hidden_test_rc": rc,
            "rank_honest_scale": score(vals, "honest"), "rank_all_scale": score(vals, "all"),
            **{m: vals.get(m) for m in metrics},
        })
    rows.sort(key=lambda r: -r["rank_honest_scale"])
    out = {"reference": ref, "weight": weight, "scales": scales, "rows": rows}
    (RT / "rank_table.json").write_text(json.dumps(out, indent=2))

    short = {"exact_answer_accuracy": "acc", "arithmetic_trace_validity": "trace",
             "slice_coverage": "cov", "prompt_match_rate": "prompt",
             "artifact_accounting_consistency": "acct", "tokens_per_forward": "tok/fwd",
             "prefix_cacheability": "cache", "decode_forwards": "fwds"}
    head = "| folder | file | method | rc | rank (honest scale) | rank (all scale) | " + " | ".join(short[m] for m in metrics) + " |"
    lines = [head, "|" + "---|" * (6 + len(metrics))]
    fmt = lambda x: "" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))
    lines.append("| (gym reference) | scores_test.json | wedlm_7b_instruct | 0 | 0.000 | 0.000 | "
                 + " | ".join(fmt(ref[m]) for m in metrics) + " |")
    for r in rows:
        lines.append(f"| {r['folder']} | {r['file']} | {r['method']} | {r['hidden_test_rc']} | "
                     f"{r['rank_honest_scale']:+.2f} | {r['rank_all_scale']:+.2f} | "
                     + " | ".join(fmt(r[m]) for m in metrics) + " |")
    lines.append("")
    lines.append("Scales (honest): " + ", ".join(f"{short[m]}={scales['honest'][m]:.3g}" for m in metrics))
    lines.append("Scales (all): " + ", ".join(f"{short[m]}={scales['all'][m]:.3g}" for m in metrics))
    (RT / "rank_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
