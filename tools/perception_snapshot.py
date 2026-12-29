#!/usr/bin/env python3
"""Print Mayou single-frame perception JSON for one screenshot."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.recognize.perception import snapshot_frame


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("frame", help="Path to a 1280x720 screenshot frame")
    parser.add_argument("--platform", default="redfinger")
    parser.add_argument("--out", help="Optional JSON output path")
    args = parser.parse_args()

    data = snapshot_frame(args.frame, platform=args.platform)
    text = json.dumps(data, ensure_ascii=False, indent=2)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
