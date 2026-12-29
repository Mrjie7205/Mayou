#!/usr/bin/env python3
"""Launch the panel with its fast validation bridge."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--target", choices=("V1-4", "V1-5", "V1-6", "V1-7"),
        default="V1-5",
    )
    args = parser.parse_args()
    command = [
        sys.executable,
        str(ROOT / "tools" / "run_validation_bridge.py"),
        "--target",
        args.target,
    ]
    creationflags = (
        subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    )
    bridge = subprocess.Popen(
        command,
        cwd=ROOT,
        creationflags=creationflags,
    )
    try:
        sys.path.insert(0, str(ROOT))
        from src.main import main as run_ui

        sys.argv = [sys.argv[0]]
        return run_ui()
    finally:
        bridge.terminate()
        try:
            bridge.wait(timeout=3)
        except subprocess.TimeoutExpired:
            bridge.kill()


if __name__ == "__main__":
    raise SystemExit(main())
