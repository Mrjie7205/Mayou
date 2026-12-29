#!/usr/bin/env python3
"""Evaluate a completed Mayou long-run summary against explicit gates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

QUALITY_TARGETS = {
    "hand_unknown_percent": 2.0,
    "public_unknown_percent_latest_per_round": 30.0,
    "right_meld_unknown_percent_latest_per_round": 42.0,
    "all_meld_unknown_percent_latest_per_round": 38.0,
    "validation_total_p95": 2200.0,
    "strategy_p95": 1300.0,
    "follower_end_to_end_p95": 3000.0,
    "baseline_strict_discard_percent": 97.0,
}

RECOGNITION_METRIC_KEYS = {
    "hand_unknown_percent": ("hand_unknown_percent",),
    "public_unknown_percent_latest_per_round": (
        "public_visual_identity_unknown_percent_boundary",
        "public_unknown_percent_latest_per_round",
    ),
    "right_meld_unknown_percent_latest_per_round": (
        "right_meld_semantic_unknown_percent_boundary",
        "right_meld_unknown_percent_latest_per_round",
    ),
    "all_meld_unknown_percent_latest_per_round": (
        "all_meld_semantic_unknown_percent_boundary",
        "all_meld_unknown_percent_latest_per_round",
    ),
}


def _read_number(payload: dict[str, Any], key: str) -> float | None:
    value = payload.get(key)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _read_first_number(
    payload: dict[str, Any],
    keys: tuple[str, ...],
) -> tuple[float | None, str | None]:
    for key in keys:
        value = _read_number(payload, key)
        if value is not None:
            return value, key
    return None, None


def _fraction_passes(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    left, separator, right = value.partition("/")
    if not separator:
        return False
    try:
        return int(left) > 0 and int(left) == int(right)
    except ValueError:
        return False


def evaluate_acceptance(
    summary: dict[str, Any],
    *,
    expected_rooms: int = 10,
    rounds_per_room: int = 8,
) -> dict[str, Any]:
    """Separate correctness blockers from measurable optimization targets."""
    checks: list[dict[str, Any]] = []

    def exact(name: str, actual: Any, expected: Any) -> None:
        checks.append({
            "name": name,
            "class": "blocker",
            "status": "pass" if actual == expected else "error",
            "actual": actual,
            "expected": expected,
        })

    def at_least(
        name: str,
        actual: float | None,
        expected: float,
        *,
        check_class: str = "blocker",
    ) -> None:
        status = (
            "pass"
            if actual is not None and actual >= expected
            else "error"
            if check_class == "blocker"
            else "warning"
        )
        checks.append({
            "name": name,
            "class": check_class,
            "status": status,
            "actual": actual,
            "expected": f">={expected}",
        })

    def at_most(
        name: str,
        actual: float | None,
        expected: float,
        *,
        check_class: str = "blocker",
    ) -> None:
        status = (
            "pass"
            if actual is not None and actual <= expected
            else "error"
            if check_class == "blocker"
            else "warning"
        )
        checks.append({
            "name": name,
            "class": check_class,
            "status": status,
            "actual": actual,
            "expected": f"<={expected}",
        })

    run = summary.get("run") or {}
    integrity = summary.get("integrity") or {}
    results = summary.get("results") or {}
    recognition = summary.get("recognition") or {}
    latency = summary.get("latency_ms") or {}
    strategy = summary.get("strategy") or {}
    gates = summary.get("gates") or {}

    exact(
        "formal_rooms_completed",
        run.get("formal_rooms_completed"),
        expected_rooms,
    )
    exact("room_manager_stage", run.get("room_manager_stage"), "complete")
    exact("rounds_per_room", run.get("rounds_per_room"), rounds_per_room)
    exact(
        "strategy_target_device",
        run.get("strategy_target_device"),
        "V1-5",
    )
    exact("strategy_target_account", run.get("strategy_target_account"), "MAX")
    exact(
        "canonical_account_mapping",
        run.get("account_mapping"),
        {
            "V1-4": "Maxie",
            "V1-5": "MAX",
            "V1-6": "Jensen",
            "V1-7": "ZOE",
        },
    )
    exact("score_conservation", results.get("score_conservation"), 0)
    for key in (
        "revision_coherence_failures",
        "tile_conservation_failures",
        "replayed_missing_round_ids",
        "follower_exact_duplicate_executions",
        "baseline_exact_duplicate_executions",
        "follower_lifecycle_failures",
        "follower_uncommitted_ledger_actions",
    ):
        exact(key, integrity.get(key), 0)
    at_least(
        "formal_round_settlements",
        _read_number(integrity, "formal_round_settlements"),
        expected_rooms * rounds_per_room,
    )
    executed_discards = _read_number(integrity, "executed_discards")
    at_least("executed_discards", executed_discards, 1)
    exact(
        "executed_discards_with_verified_ledger",
        integrity.get("executed_discards_with_verified_ledger"),
        integrity.get("executed_discards"),
    )
    replay_samples = _read_number(
        strategy, "formal_discard_replay_samples",
    )
    at_least("formal_discard_replay_samples", replay_samples, 1)
    exact(
        "formal_discard_replay_matches",
        strategy.get("formal_discard_replay_matches"),
        strategy.get("formal_discard_replay_samples"),
    )
    exact(
        "formal_discard_replay_accuracy",
        strategy.get("formal_discard_replay_accuracy"),
        1.0,
    )
    at_least(
        "baseline_formal_discards",
        _read_number(strategy, "baseline_formal_discards"),
        1,
    )
    at_least(
        "baseline_strict_discard_blocker",
        _read_number(strategy, "baseline_strict_discard_percent"),
        95.0,
    )
    for key in (
        "discard_visual_gate",
        "claim_response_gate",
        "perception_regression_frames",
    ):
        exact(key, _fraction_passes(gates.get(key)), True)
    exact("perception_regression_errors", gates.get(
        "perception_regression_errors",
    ), 0)

    for key in (
        "hand_unknown_percent",
        "public_unknown_percent_latest_per_round",
        "right_meld_unknown_percent_latest_per_round",
        "all_meld_unknown_percent_latest_per_round",
    ):
        actual, source_key = _read_first_number(
            recognition,
            RECOGNITION_METRIC_KEYS[key],
        )
        at_most(
            key,
            actual,
            QUALITY_TARGETS[key],
            check_class="quality",
        )
        checks[-1]["source_key"] = source_key
    for key in (
        "validation_total_p95",
        "strategy_p95",
        "follower_end_to_end_p95",
    ):
        at_most(
            key,
            _read_number(latency, key),
            QUALITY_TARGETS[key],
            check_class="quality",
        )
    at_least(
        "baseline_strict_discard_target",
        _read_number(strategy, "baseline_strict_discard_percent"),
        QUALITY_TARGETS["baseline_strict_discard_percent"],
        check_class="quality",
    )

    blocker_failures = [
        item for item in checks if item["status"] == "error"
    ]
    quality_warnings = [
        item for item in checks if item["status"] == "warning"
    ]
    status = (
        "failed"
        if blocker_failures
        else "needs_optimization"
        if quality_warnings
        else "accepted"
    )
    return {
        "schema": "mayou.long-run-acceptance-gate.v1",
        "status": status,
        "expected_rooms": expected_rooms,
        "rounds_per_room": rounds_per_room,
        "blocker_failures": len(blocker_failures),
        "quality_warnings": len(quality_warnings),
        "quality_targets": dict(QUALITY_TARGETS),
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("summary")
    parser.add_argument("--expected-rooms", type=int, default=10)
    parser.add_argument("--rounds-per-room", type=int, default=8)
    parser.add_argument("--out")
    args = parser.parse_args()
    summary_path = Path(args.summary)
    if not summary_path.is_absolute():
        summary_path = ROOT / summary_path
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    report = evaluate_acceptance(
        summary,
        expected_rooms=args.expected_rooms,
        rounds_per_room=args.rounds_per_room,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        out = Path(args.out)
        if not out.is_absolute():
            out = ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report["status"] == "accepted" else (
        1 if report["status"] == "needs_optimization" else 2
    )


if __name__ == "__main__":
    raise SystemExit(main())
