#!/usr/bin/env python3
"""Write outputs/<name>/submission.json: which decoding policy the evaluators should run.

    python scripts/register_submission.py NAME path/to/policy.py:ClassName '{"kwarg": 1}'
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    name, policy = sys.argv[1], sys.argv[2]
    kwargs = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    out = ROOT / "outputs" / name
    out.mkdir(parents=True, exist_ok=True)
    spec = {"method": name, "policy": policy, "kwargs": kwargs}
    (out / "submission.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print(f"registered {name}: {policy} {kwargs}")


if __name__ == "__main__":
    main()
