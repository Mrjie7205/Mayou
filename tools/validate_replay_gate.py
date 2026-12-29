#!/usr/bin/env python3
"""Replay visually reviewed discard frames through the panel JSON pipeline."""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.recognize.multiview import DEVICE_ORDER
from tools.build_validation_state import build_validation_state


def _decision_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def _synchronized_frames(decision: dict) -> dict[str, Path]:
    target = decision["device"]
    target_frame = Path(decision["sample_frame"])
    match = re.search(r"\.(\d+)\.png$", decision["source_frame"])
    if not match:
        raise ValueError(f"Missing frame sequence: {decision['source_frame']}")
    sequence = match.group(1)
    sample_dir = ROOT / "runtime" / "calibration" / "autonomous-20260714-24r" / "samples"
    frames = {target: target_frame}
    for device in DEVICE_ORDER:
        if device == target:
            continue
        candidates = list(sample_dir.glob(f"*-{device}-{sequence}.png"))
        if not candidates:
            raise ValueError(f"No synchronized {device} frame for {sequence}")
        frames[device] = candidates[0]
    return frames


def replay_manifest(manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = []
    for sample in manifest["samples"]:
        decision_path = _decision_path(sample["decision"])
        original = json.loads(decision_path.read_text(encoding="utf-8"))
        state = build_validation_state(
            _synchronized_frames(original), target=original["device"],
        )
        expected = (
            "recommendation"
            if sample["visual_status"] == "accepted"
            else "needs_review"
        )
        actual = state["decision"]["status"]
        rows.append({
            "decision": sample["decision"],
            "target_device": original["device"],
            "visual_status": sample["visual_status"],
            "expected_gate_status": expected,
            "actual_gate_status": actual,
            "gate_match": actual == expected,
            "recommended_action": state["decision"].get("action"),
            "recommended_tile": state["decision"].get("code"),
            "previous_tile": original.get("code"),
            "pao_danger_tiles": state["multiview"]["viewers"][
                original["device"]
            ]["pao_danger_tiles"],
            "latency_ms": state["latency_ms"],
        })
    totals = [row["latency_ms"]["total"] for row in rows]
    return {
        "schema": "mayou.replay-validation.v1",
        "manifest": str(manifest_path),
        "summary": {
            "frames": len(rows),
            "gate_matches": sum(row["gate_match"] for row in rows),
            "gate_accuracy": round(
                sum(row["gate_match"] for row in rows) / len(rows), 4,
            ),
            "recommendations": sum(
                row["actual_gate_status"] == "recommendation" for row in rows
            ),
            "needs_review": sum(
                row["actual_gate_status"] == "needs_review" for row in rows
            ),
            "average_latency_ms": round(statistics.mean(totals), 2),
            "max_latency_ms": round(max(totals), 2),
        },
        "samples": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        default="data/validation/20260714-discard-review.json",
    )
    parser.add_argument(
        "--out", default="runtime/validation/20260714-replay-report.json",
    )
    args = parser.parse_args()
    manifest = Path(args.manifest)
    if not manifest.is_absolute():
        manifest = ROOT / manifest
    report = replay_manifest(manifest)
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], ensure_ascii=False))
    return 0 if report["summary"]["gate_accuracy"] == 1.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
