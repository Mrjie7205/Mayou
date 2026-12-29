#!/usr/bin/env python3
"""Build a compact JSON report from a Mayou autonomous calibration run."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def parse_time(value: str) -> datetime:
    for pattern in ("%Y%m%d-%H%M%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(value, pattern)
        except ValueError:
            continue
    raise ValueError(value)


def settlement_clusters(rows: list[dict], max_gap_seconds: float = 90.0) -> list[list[dict]]:
    settlements = sorted(
        (row for row in rows if row.get("screen") == "round_settlement"),
        key=lambda row: row.get("ts", ""),
    )
    clusters: list[list[dict]] = []
    for row in settlements:
        if not clusters:
            clusters.append([row])
            continue
        gap = (parse_time(row["ts"]) - parse_time(clusters[-1][-1]["ts"])).total_seconds()
        if gap > max_gap_seconds:
            clusters.append([row])
        else:
            clusters[-1].append(row)
    return clusters


def load_decisions(folder: Path) -> list[dict]:
    decisions = []
    for path in folder.glob("*-decision.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        payload["_file"] = str(path)
        decisions.append(payload)
    return sorted(decisions, key=lambda row: row.get("created_at", ""))


def duplicate_discard_candidates(decisions: list[dict]) -> list[dict]:
    duplicates = []
    previous: dict[tuple, dict] = {}
    for decision in decisions:
        if decision.get("action") != "discard":
            continue
        key = (
            decision.get("device"),
            decision.get("code"),
            tuple(decision.get("point") or ()),
        )
        prior = previous.get(key)
        if prior:
            delta = (
                parse_time(decision["created_at"]) - parse_time(prior["created_at"])
            ).total_seconds()
            if 0 <= delta <= 30:
                duplicates.append({
                    "device": decision.get("device"),
                    "code": decision.get("code"),
                    "point": decision.get("point"),
                    "first_at": prior.get("created_at"),
                    "second_at": decision.get("created_at"),
                    "gap_seconds": delta,
                })
        previous[key] = decision
    return duplicates


def pile_summary(rows: list[dict], root: Path) -> dict:
    type_counts = Counter()
    max_groups = Counter()
    danger_tiles = Counter()
    frames = 0
    for row in rows:
        json_path = Path(row.get("json", ""))
        if not json_path.is_absolute():
            json_path = root / json_path
        try:
            snapshot = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        layouts = snapshot.get("meld_pile_layouts")
        if not layouts:
            continue
        frames += 1
        for seat, layout in layouts.items():
            max_groups[seat] = max(max_groups[seat], layout.get("column_count", 0))
            for column in layout.get("columns", []):
                type_counts[column.get("type_hint", "unknown")] += 1
        for code in snapshot.get("strategy_signals", {}).get("pao_danger_tiles", []):
            danger_tiles[code] += 1
    return {
        "snapshot_count": frames,
        "observed_type_counts": dict(type_counts),
        "max_groups_by_relative_seat": dict(max_groups),
        "pao_danger_tile_observations": dict(danger_tiles),
    }


def build_report(run_dir: Path, decisions_dir: Path, *, since: str = "") -> dict:
    rows = load_jsonl(run_dir / "summary.jsonl")
    if since:
        threshold = parse_time(since)
        rows = [
            row for row in rows
            if row.get("ts") and parse_time(row["ts"]) >= threshold
        ]
    in_game = [
        row for row in rows
        if (
            row.get("screen") == "in_game"
            and 0 < row.get("hand_count", 0) <= 21
            and not (
                "submit_selected" in (row.get("actions") or [])
                and "discard_guide" not in (row.get("actions") or [])
            )
        )
    ]
    confidences = [float(row.get("hand_avg_confidence", 0.0)) for row in in_game]
    decisions = load_decisions(decisions_dir)
    if since:
        decisions = [
            decision for decision in decisions
            if parse_time(decision["created_at"]) >= threshold
        ]
    clusters = settlement_clusters(rows)
    return {
        "schema": "mayou.calibration-report.v1",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": str(run_dir),
        "since": since or None,
        "samples": {
            "total": len(rows),
            "by_screen": dict(Counter(row.get("screen", "unknown") for row in rows)),
            "by_device": dict(Counter(row.get("device", "unknown") for row in rows)),
            "in_game_with_hand": len(in_game),
            "implausible_hand_count_frames": sum(
                row.get("screen") == "in_game"
                and row.get("hand_count", 0) > 21
                for row in rows
            ),
            "reveal_like_frames": sum(
                row.get("screen") == "in_game"
                and "submit_selected" in (row.get("actions") or [])
                and "discard_guide" not in (row.get("actions") or [])
                for row in rows
            ),
            "action_frames": sum(bool(row.get("actions")) for row in in_game),
        },
        "hand_recognition": {
            "average_confidence": round(mean(confidences), 4) if confidences else 0.0,
            "minimum_frame_average": round(min(confidences), 4) if confidences else 0.0,
            "frames_below_0_80": sum(value < 0.80 for value in confidences),
            "template_kind_count": 20,
        },
        "rounds": {
            "settlement_count": len(clusters),
            "settlement_windows": [
                {
                    "first": cluster[0]["ts"],
                    "last": cluster[-1]["ts"],
                    "sample_count": len(cluster),
                }
                for cluster in clusters
            ],
        },
        "decisions": {
            "total": len(decisions),
            "by_action": dict(Counter(row.get("action", "unknown") for row in decisions)),
            "duplicate_discard_candidates": duplicate_discard_candidates(decisions),
        },
        "meld_piles": pile_summary(rows, Path.cwd()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument(
        "--decisions",
        type=Path,
        default=Path("runtime/collections/auto_player"),
    )
    parser.add_argument("--since", default="")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = build_report(args.run_dir, args.decisions, since=args.since)
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
