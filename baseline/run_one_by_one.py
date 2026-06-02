#!/usr/bin/env python3
"""One-position-at-a-time WeDLM baseline for the curated benchmark."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    cmd = [
        sys.executable,
        str(ROOT / "method" / "run_wedlm_curated.py"),
        "--method-name",
        "wedlm_one_by_one",
        "--output-dir",
        "outputs/wedlm_one_by_one",
        "--window-size",
        "1",
        "--entropy-threshold",
        "None",
    ]
    cmd.extend(sys.argv[1:])
    raise SystemExit(subprocess.call(cmd, cwd=ROOT))


if __name__ == "__main__":
    main()
