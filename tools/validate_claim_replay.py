#!/usr/bin/env python3
"""Replay reviewed chi/peng frames through the conservative response gate."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.adb.auto_player import choose_chi_response, choose_peng_response


def _path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def replay_manifest(manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = []
    for sample in manifest["samples"]:
        original = json.loads(
            _path(sample["decision"]).read_text(encoding="utf-8")
        )
        image = cv2.imread(original["sample_frame"])
        if image is None:
            raise ValueError(f"Cannot read {original['sample_frame']}")
        started = time.perf_counter()
        if original["action"] == "chi":
            decision = choose_chi_response(image, sample["offered_code"])
        else:
            decision = choose_peng_response(image, sample["offered_code"])
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        status = decision.get("status", "recommendation")
        if status == "needs_review":
            action = None
        elif decision.get("take"):
            action = original["action"]
        else:
            action = "pass"
        matched = (
            status == sample["expected_status"]
            and action == sample["expected_action"]
        )
        rows.append({
            "decision": sample["decision"],
            "device": original["device"],
            "claim": original["action"],
            "offered_code": sample["offered_code"],
            "expected_status": sample["expected_status"],
            "actual_status": status,
            "expected_action": sample["expected_action"],
            "actual_action": action,
            "matched": matched,
            "latency_ms": latency_ms,
            "hand_quality": decision.get("hand_quality"),
            "reason": decision.get("reason"),
        })
    latencies = [row["latency_ms"] for row in rows]
    return {
        "schema": "mayou.claim-replay-validation.v1",
        "manifest": str(manifest_path),
        "summary": {
            "frames": len(rows),
            "matches": sum(row["matched"] for row in rows),
            "accuracy": round(
                sum(row["matched"] for row in rows) / len(rows), 4,
            ),
            "recommended_peng": sum(
                row["actual_action"] == "peng" for row in rows
            ),
            "recommended_pass": sum(
                row["actual_action"] == "pass" for row in rows
            ),
            "needs_review": sum(
                row["actual_status"] == "needs_review" for row in rows
            ),
            "average_latency_ms": round(statistics.mean(latencies), 2),
            "max_latency_ms": round(max(latencies), 2),
        },
        "samples": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest", default="data/validation/20260714-claim-review.json",
    )
    parser.add_argument(
        "--out", default="runtime/validation/20260714-claim-report.json",
    )
    args = parser.parse_args()
    manifest = _path(args.manifest)
    report = replay_manifest(manifest)
    out = _path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], ensure_ascii=False))
    return 0 if report["summary"]["accuracy"] == 1.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
