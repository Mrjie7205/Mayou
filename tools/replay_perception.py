#!/usr/bin/env python3
"""Replay stored game frames through the current perception pipeline."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.recognize.perception import snapshot_frame


def replay(source: Path) -> dict:
    device_tokens = ("v1-4", "v1-5", "v1-6", "v1-7")
    frames = sorted(
        path for path in source.rglob("*.png")
        if "montage" not in path.name.lower()
        and any(token in path.name.lower() for token in device_tokens)
    )
    rows = []
    errors = []
    for frame in frames:
        try:
            data = snapshot_frame(frame)
        except Exception as exc:
            errors.append({"frame": str(frame), "error": str(exc)})
            continue
        hand = data["hand"]
        quality = data["quality"]
        rows.append({
            "frame": str(frame.relative_to(source)),
            "screen": data["screen"],
            "hand_count": hand["count"],
            "recognized_count": hand["recognized_count"],
            "unknown_count": hand["unknown_count"],
            "coverage": quality["hand_recognition_coverage"],
            "average_confidence": quality["hand_avg_confidence"],
            "top_occluded": quality["hand_top_occluded"],
            "active_actions": [
                name for name, value in data["actions"].items() if value
            ],
            "self_meld_columns": data["self_meld_layout"]["column_count"],
        })

    hand_rows = [row for row in rows if row["hand_count"] > 0]
    avg_conf = (
        sum(row["average_confidence"] for row in hand_rows) / len(hand_rows)
        if hand_rows else 0.0
    )
    avg_coverage = (
        sum(row["coverage"] for row in hand_rows) / len(hand_rows)
        if hand_rows else 0.0
    )
    return {
        "schema": "mayou.perception-replay.v1",
        "source": str(source),
        "frame_count": len(frames),
        "processed_count": len(rows),
        "error_count": len(errors),
        "hand_frame_count": len(hand_rows),
        "hand_count_distribution": dict(sorted(Counter(
            row["hand_count"] for row in hand_rows
        ).items())),
        "average_hand_confidence": round(avg_conf, 4),
        "average_recognition_coverage": round(avg_coverage, 4),
        "occluded_hand_frames": sum(row["top_occluded"] for row in hand_rows),
        "rows": rows,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    report = replay(args.source)
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
