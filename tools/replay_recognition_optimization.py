#!/usr/bin/env python3
"""Replay meld identity improvements against archived validation states."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import sys
from typing import Any

import cv2


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.engine.tiles import ALL_KINDS
from src.recognize import hand_reader
from src.recognize.perception import (
    _resolve_face_up_quad,
    _resolve_legal_exposed_group,
    detect_meld_pile_layouts,
    temporal_legal_exposed_group_candidate,
)
from src.state.round_ledger import RoundLedger
from tools.build_validation_state import apply_known_self_melds
from tools.run_validation_bridge import update_known_self_melds


ACTIONABLE_SCREENS = {"in_game", "chi_choice", "bi_choice"}
RESET_SCREENS = {
    "final_score",
    "ready",
    "round_reveal",
    "round_settlement",
}
VALID_TILE_CODES = {tile.code for tile in ALL_KINDS}
TARGETS = {
    "public_visual_identity_unknown_percent": 30.0,
    "right_meld_semantic_unknown_percent": 42.0,
    "all_meld_semantic_unknown_percent": 38.0,
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_states(
    history_dir: Path,
    *,
    target: str,
) -> list[tuple[Path, dict[str, Any]]]:
    rows = []
    for path in history_dir.glob(f"*-{target}.json"):
        try:
            state = read_json(path)
        except (OSError, ValueError, TypeError):
            continue
        rows.append((path, state))
    return sorted(
        rows,
        key=lambda item: int(item[0].stem.split("-", 1)[0]),
    )


def occupied_slots(column: dict[str, Any]) -> int:
    count = max(0, int(column.get("visible_slots", 0)))
    if count:
        return count
    return sum(
        1
        for slot in column.get("slots") or []
        if slot.get("state") not in (None, "empty")
    )


def valid_visible_tiles(column: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        tile
        for tile in column.get("visible_tiles") or []
        if tile.get("code") in VALID_TILE_CODES
    ]


def recognized_meld_slots(
    column: dict[str, Any],
    *,
    semantic: bool,
) -> int:
    occupied = occupied_slots(column)
    visible = valid_visible_tiles(column)
    raw = min(occupied, len(visible))
    if not semantic or not occupied or not visible:
        return raw
    if column.get("same_tile_group"):
        return occupied
    resolution_codes = [
        code
        for code in (column.get("identity_resolution") or {}).get(
            "codes", []
        )
        if code in VALID_TILE_CODES
    ]
    if len(resolution_codes) == occupied:
        return occupied
    return raw


def meld_counts(
    perception: dict[str, Any],
    *,
    seats: set[str] | None = None,
) -> dict[str, int]:
    groups = occupied = raw = semantic = 0
    layouts = perception.get("meld_pile_layouts") or {}
    for seat, layout in layouts.items():
        if seats is not None and seat not in seats:
            continue
        for column in (layout or {}).get("columns") or []:
            groups += 1
            occupied += occupied_slots(column)
            raw += recognized_meld_slots(column, semantic=False)
            semantic += recognized_meld_slots(column, semantic=True)
    return {
        "groups": groups,
        "occupied": occupied,
        "raw_recognized": raw,
        "semantic_recognized": semantic,
    }


def _resolved_tiles(resolution: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "code": code,
            "confidence": round(float(confidence), 2),
            "ambiguous": False,
            "resolution_source": resolution["source"],
        }
        for code, confidence in zip(
            resolution["codes"],
            resolution["confidences"],
        )
    ]


def enhance_detector_fields(
    perception: dict[str, Any],
) -> list[dict[str, Any]]:
    """Apply the new detector post-processing to archived candidate beams."""
    changes = []
    layouts = perception.get("meld_pile_layouts") or {}
    for seat, layout in layouts.items():
        for column in (layout or {}).get("columns") or []:
            occupied = occupied_slots(column)
            slots = [
                slot
                for slot in column.get("slots") or []
                if slot.get("state") != "empty"
            ]
            face_count = int(
                column.get(
                    "face_count",
                    sum(slot.get("state") == "face" for slot in slots),
                )
            )
            identity_candidates = (
                column.get("identity_candidates") or []
            )
            before_codes = [
                tile.get("code")
                for tile in valid_visible_tiles(column)
            ]
            change_location = {
                "key": column.get("key"),
                "group_axis": column.get("group_axis", "x"),
                "x": column.get("x"),
                "y": column.get("y"),
            }

            if occupied == 4 and face_count == 4:
                resolution = _resolve_face_up_quad(identity_candidates)
                if resolution is not None:
                    column["visible_tiles"] = _resolved_tiles(resolution)
                    column["identity_resolution"] = resolution
                    column["same_tile_group"] = True
                    changes.append({
                        "seat": seat,
                        **change_location,
                        "kind": "face_up_quad_consensus",
                        "codes": list(resolution["codes"]),
                    })
                continue

            if occupied != 3 or face_count != 3:
                continue
            resolution = _resolve_legal_exposed_group(
                identity_candidates,
            )
            if resolution is not None:
                column["visible_tiles"] = _resolved_tiles(resolution)
                column["identity_resolution"] = resolution
                column["same_tile_group"] = (
                    len(set(resolution["codes"])) == 1
                )
                if before_codes != resolution["codes"]:
                    changes.append({
                        "seat": seat,
                        **change_location,
                        "kind": "strong_legal_resolution",
                        "codes": list(resolution["codes"]),
                    })
                continue

            candidate = temporal_legal_exposed_group_candidate(
                identity_candidates,
            )
            if candidate is not None:
                column["identity_resolution_candidate"] = candidate
                changes.append({
                    "seat": seat,
                    **change_location,
                    "kind": "temporal_legal_candidate",
                    "codes": list(candidate["codes"]),
                })

            accepted = [
                item
                for item in identity_candidates
                if (
                    item.get("code") in VALID_TILE_CODES
                    and float(item.get("confidence", 0.0)) >= 0.60
                    and not item.get("ambiguous", False)
                )
            ]
            if 0 < len(accepted) < 3:
                column["visible_tiles"] = [
                    {
                        "code": item["code"],
                        "confidence": round(
                            float(item["confidence"]), 2,
                        ),
                        "ambiguous": False,
                    }
                    for item in accepted
                ]
                changes.append({
                    "seat": seat,
                    **change_location,
                    "kind": "partial_clear_faces",
                    "codes": [item["code"] for item in accepted],
                })
    return changes


def _sum_latest(
    values: dict[str, dict[str, int]],
) -> dict[str, int | float]:
    populated = [
        value for value in values.values() if value["occupied"] > 0
    ]
    groups = sum(value["groups"] for value in populated)
    occupied = sum(value["occupied"] for value in populated)
    raw = sum(value["raw_recognized"] for value in populated)
    semantic = sum(
        value["semantic_recognized"] for value in populated
    )
    return {
        "rounds": len(populated),
        "groups": groups,
        "occupied": occupied,
        "raw_recognized": raw,
        "raw_unknown": occupied - raw,
        "raw_unknown_percent": percent(occupied - raw, occupied),
        "semantic_recognized": semantic,
        "semantic_unknown": occupied - semantic,
        "semantic_unknown_percent": percent(
            occupied - semantic, occupied,
        ),
    }


def percent(numerator: int, denominator: int) -> float:
    return round(
        100.0 * numerator / denominator if denominator else 0.0,
        3,
    )


def _public_summary(
    latest: dict[str, dict[str, int]],
) -> dict[str, int | float]:
    observed = sum(item["observed"] for item in latest.values())
    conservative = sum(
        item["conservative_unknown"] for item in latest.values()
    )
    visual = sum(
        item["visual_identity_unknown"] for item in latest.values()
    )
    return {
        "rounds": len(latest),
        "observed": observed,
        "conservative_unknown": conservative,
        "conservative_unknown_percent": percent(
            conservative, observed,
        ),
        "visual_identity_unknown": visual,
        "visual_identity_unknown_percent": percent(visual, observed),
        "non_identity_uncertainty": max(0, conservative - visual),
    }


def replay_states(
    rows: list[tuple[Path, dict[str, Any]]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    known_melds: dict[str, dict[str, Any]] = {}
    active_round = None
    source_confirmations: Counter[str] = Counter()
    source_confirmation_slots: Counter[str] = Counter()
    detector_changes: Counter[str] = Counter()
    carry_recoveries: Counter[str] = Counter()
    candidate_frames = []

    baseline_public = {}
    optimized_public = {}
    baseline_right = {}
    optimized_right = {}
    baseline_all = {}
    optimized_all = {}
    boundary_baseline_public = {}
    boundary_optimized_public = {}
    boundary_baseline_right = {}
    boundary_optimized_right = {}
    boundary_baseline_all = {}
    boundary_optimized_all = {}
    pending_boundary = None
    boundary_index = 0

    for path, state in rows:
        screen = str((state.get("perception") or {}).get("screen") or "")
        round_id = str((state.get("ledger") or {}).get("round_id") or "")
        if round_id and round_id != active_round:
            known_melds.clear()
            active_round = round_id
        if screen in RESET_SCREENS:
            known_melds.clear()

        baseline = state.get("perception") or {}
        optimized = copy.deepcopy(baseline)
        changes = enhance_detector_fields(optimized)
        for change in changes:
            detector_changes[change["kind"]] += 1
        if changes:
            candidate_frames.append({
                "history_path": str(path),
                "frame_path": (
                    (state.get("input") or {}).get("frames") or {}
                ).get(state.get("target_device") or "V1-5"),
                "changes": changes,
            })

        before_semantic = {
            seat: meld_counts(optimized, seats={seat})[
                "semantic_recognized"
            ]
            for seat in ("self", "left", "top", "right")
        }
        apply_known_self_melds(optimized, known_melds)
        after_semantic = {
            seat: meld_counts(optimized, seats={seat})[
                "semantic_recognized"
            ]
            for seat in ("self", "left", "top", "right")
        }
        for seat in before_semantic:
            recovered = after_semantic[seat] - before_semantic[seat]
            if recovered > 0:
                carry_recoveries[seat] += recovered

        confirmed_before = {
            (
                key,
                repr(item.get("candidate_signature")),
            )
            for key, item in known_melds.items()
            if item.get("confirmed")
        }
        update_known_self_melds(
            known_melds,
            {"perception": optimized},
        )
        for key, item in known_melds.items():
            identity = (key, repr(item.get("candidate_signature")))
            if item.get("confirmed") and identity not in confirmed_before:
                source = str(item.get("source") or "unknown")
                source_confirmations[source] += 1
                source_confirmation_slots[source] += int(
                    item.get("visible_slots", 0)
                )

        if screen == "round_settlement":
            if pending_boundary is not None:
                boundary_index += 1
                key = str(boundary_index)
                if pending_boundary["baseline_public"] is not None:
                    boundary_baseline_public[key] = (
                        pending_boundary["baseline_public"]
                    )
                    boundary_optimized_public[key] = (
                        pending_boundary["optimized_public"]
                    )
                boundary_baseline_right[key] = (
                    pending_boundary["baseline_right"]
                )
                boundary_optimized_right[key] = (
                    pending_boundary["optimized_right"]
                )
                boundary_baseline_all[key] = (
                    pending_boundary["baseline_all"]
                )
                boundary_optimized_all[key] = (
                    pending_boundary["optimized_all"]
                )
            pending_boundary = None
        if screen not in ACTIONABLE_SCREENS:
            continue

        observed = int(
            (state.get("ledger") or {}).get(
                "observed_public_slots", 0,
            )
        )
        conservative = int(
            (state.get("ledger") or {}).get(
                "unknown_public_slots", 0,
            )
        )
        baseline_public_sample = (
            {
                "observed": observed,
                "conservative_unknown": conservative,
                "visual_identity_unknown": (
                    RoundLedger._unknown_public_slots(baseline)
                ),
            }
            if observed else None
        )
        optimized_public_sample = (
            {
                "observed": observed,
                "conservative_unknown": conservative,
                "visual_identity_unknown": (
                    RoundLedger._unknown_public_slots(optimized)
                ),
            }
            if observed else None
        )
        baseline_right_sample = meld_counts(
            baseline, seats={"right"},
        )
        optimized_right_sample = meld_counts(
            optimized, seats={"right"},
        )
        baseline_all_sample = meld_counts(baseline)
        optimized_all_sample = meld_counts(optimized)
        pending_boundary = {
            "baseline_public": baseline_public_sample,
            "optimized_public": optimized_public_sample,
            "baseline_right": baseline_right_sample,
            "optimized_right": optimized_right_sample,
            "baseline_all": baseline_all_sample,
            "optimized_all": optimized_all_sample,
        }

        if not round_id:
            continue
        if baseline_public_sample is not None:
            baseline_public[round_id] = baseline_public_sample
            optimized_public[round_id] = optimized_public_sample
        baseline_right[round_id] = baseline_right_sample
        optimized_right[round_id] = optimized_right_sample
        baseline_all[round_id] = baseline_all_sample
        optimized_all[round_id] = optimized_all_sample

    report = {
        "states": len(rows),
        "rounds_seen": len({
            str((state.get("ledger") or {}).get("round_id") or "")
            for _path, state in rows
            if (state.get("ledger") or {}).get("round_id")
        }),
        "baseline": {
            "public": _public_summary(baseline_public),
            "right_meld": _sum_latest(baseline_right),
            "all_meld": _sum_latest(baseline_all),
        },
        "optimized": {
            "public": _public_summary(optimized_public),
            "right_meld": _sum_latest(optimized_right),
            "all_meld": _sum_latest(optimized_all),
        },
        "boundary_aware": {
            "settlement_samples": boundary_index,
            "definition": (
                "last actionable state before each observed round "
                "settlement; post-ready states cannot overwrite the "
                "previous round"
            ),
            "baseline": {
                "public": _public_summary(
                    boundary_baseline_public,
                ),
                "right_meld": _sum_latest(
                    boundary_baseline_right,
                ),
                "all_meld": _sum_latest(boundary_baseline_all),
            },
            "optimized": {
                "public": _public_summary(
                    boundary_optimized_public,
                ),
                "right_meld": _sum_latest(
                    boundary_optimized_right,
                ),
                "all_meld": _sum_latest(boundary_optimized_all),
            },
        },
        "recovery_evidence": {
            "detector_changes": dict(sorted(detector_changes.items())),
            "confirmed_groups_by_source": dict(
                sorted(source_confirmations.items())
            ),
            "confirmed_slots_by_source": dict(
                sorted(source_confirmation_slots.items())
            ),
            "carried_semantic_slots_by_seat": dict(
                sorted(carry_recoveries.items())
            ),
        },
    }
    optimized = report["boundary_aware"]["optimized"]
    projected = {
        "public_visual_identity_unknown_percent": (
            optimized["public"]["visual_identity_unknown_percent"]
        ),
        "right_meld_semantic_unknown_percent": (
            optimized["right_meld"]["semantic_unknown_percent"]
        ),
        "all_meld_semantic_unknown_percent": (
            optimized["all_meld"]["semantic_unknown_percent"]
        ),
    }
    report["offline_targets"] = {
        "targets": TARGETS,
        "measured": projected,
        "passed": {
            key: projected[key] <= threshold
            for key, threshold in TARGETS.items()
        },
    }
    report["offline_targets"]["all_passed"] = all(
        report["offline_targets"]["passed"].values()
    )
    report["metric_contract"] = {
        "public_quality_metric": (
            "visual tile-identity unknown rate; conservative physical "
            "overlap and conservation uncertainty remain separate safety "
            "signals"
        ),
        "meld_quality_metric": (
            "semantic unknown slots; a proven same-tile identity covers "
            "the complete three- or four-slot group"
        ),
        "round_attribution": report["boundary_aware"]["definition"],
        "legacy_ledger_latest_retained": True,
    }
    return report, candidate_frames


def _exact_check_codes(
    column: dict[str, Any] | None,
    *,
    kind: str,
) -> list[str] | None:
    if column is None:
        return None
    if kind == "face_up_quad_consensus":
        resolutions = (column.get("identity_resolution"),)
    else:
        resolutions = (
            column.get("identity_resolution_candidate"),
            column.get("identity_resolution"),
        )
    for resolution in resolutions:
        codes = (resolution or {}).get("codes")
        if codes:
            return list(codes)
    return None


def verify_candidate_frames(
    candidates: list[dict[str, Any]],
    *,
    limit: int,
) -> dict[str, Any]:
    templates = None
    rows = []
    checked_keys = set()
    for item in candidates:
        if len(rows) >= limit:
            break
        frame_path = Path(str(item.get("frame_path") or ""))
        relevant = [
            change
            for change in item["changes"]
            if change["kind"] in {
                "face_up_quad_consensus",
                "temporal_legal_candidate",
            }
        ]
        for change in relevant:
            if not frame_path.is_file():
                continue
            key = (
                str(frame_path),
                change["seat"],
                change.get("key"),
                change.get("x"),
                change.get("y"),
                change["kind"],
            )
            if key in checked_keys or len(rows) >= limit:
                continue
            checked_keys.add(key)
            if templates is None:
                templates = hand_reader.load_templates()
            image = cv2.imread(str(frame_path))
            if image is None:
                continue
            layouts = detect_meld_pile_layouts(image, templates)
            column = next(
                (
                    candidate
                    for candidate in layouts[change["seat"]]["columns"]
                    if (
                        change.get("key") is not None
                        and candidate.get("key") == change["key"]
                    )
                    or (
                        change.get("key") is None
                        and change.get("group_axis", "x") == "y"
                        and candidate.get("y") == change.get("y")
                    )
                    or (
                        change.get("key") is None
                        and change.get("group_axis", "x") == "x"
                        and candidate.get("x") == change.get("x")
                    )
                ),
                None,
            )
            actual = _exact_check_codes(column, kind=change["kind"])
            rows.append({
                "frame_path": str(frame_path),
                "seat": change["seat"],
                "key": change.get("key"),
                "x": change.get("x"),
                "y": change.get("y"),
                "kind": change["kind"],
                "expected_codes": change["codes"],
                "actual_codes": actual,
                "matched": actual == change["codes"],
            })
    return {
        "requested_limit": limit,
        "checked": len(rows),
        "matched": sum(item["matched"] for item in rows),
        "all_matched": bool(rows) and all(
            item["matched"] for item in rows
        ),
        "rows": rows,
    }


def boundary_frame_paths(
    rows: list[tuple[Path, dict[str, Any]]],
    *,
    target: str,
) -> list[Path]:
    """Select one current-detector frame per completed round boundary."""
    selected = []
    pending = None
    for _path, state in rows:
        perception = state.get("perception") or {}
        screen = str(perception.get("screen") or "")
        frame_raw = (
            ((state.get("input") or {}).get("frames") or {}).get(target)
        )
        if screen in ACTIONABLE_SCREENS and frame_raw:
            pending = Path(str(frame_raw))
        if screen == "round_settlement" and pending is not None:
            selected.append(pending)
            pending = None
    if pending is not None:
        selected.append(pending)
    return list(dict.fromkeys(selected))


def replay_current_boundary_geometry(
    rows: list[tuple[Path, dict[str, Any]]],
    *,
    target: str,
) -> dict[str, Any]:
    """Re-run current geometry and live temporal carry in frame order."""
    templates = hand_reader.load_templates()
    known_melds: dict[str, dict[str, Any]] = {}
    active_round = None
    pending = None
    boundary_rows = []
    actionable_processed = 0
    temporal_applied = 0
    seen_frames = set()
    errors = []

    def retain_pending(kind: str) -> None:
        nonlocal pending
        if pending is not None:
            boundary_rows.append({**pending, "boundary_kind": kind})
            pending = None

    for _history_path, state in rows:
        perception = state.get("perception") or {}
        screen = str(perception.get("screen") or "")
        round_id = str((state.get("ledger") or {}).get("round_id") or "")
        if round_id and active_round and round_id != active_round:
            retain_pending("round_transition_without_settlement")
            known_melds.clear()
        if round_id:
            active_round = round_id
        if screen == "round_settlement":
            retain_pending("round_settlement")
            known_melds.clear()
            continue
        if screen in RESET_SCREENS:
            known_melds.clear()
            pending = None
            continue
        if screen not in ACTIONABLE_SCREENS:
            continue
        frame_raw = (
            ((state.get("input") or {}).get("frames") or {}).get(target)
        )
        if not frame_raw:
            continue
        frame_path = Path(str(frame_raw))
        frame_key = (round_id, str(frame_path))
        if frame_key in seen_frames:
            continue
        seen_frames.add(frame_key)
        image = cv2.imread(str(frame_path))
        if image is None:
            errors.append({
                "frame_path": str(frame_path),
                "error": "frame_unreadable",
            })
            continue
        try:
            layouts = detect_meld_pile_layouts(image, templates)
        except Exception as exc:
            errors.append({
                "frame_path": str(frame_path),
                "error": str(exc),
            })
            continue
        current = {
            "meld_pile_layouts": layouts,
            "discard_piles": perception.get("discard_piles") or {},
        }
        temporal_applied += apply_known_self_melds(current, known_melds)
        update_known_self_melds(known_melds, {"perception": current})
        actionable_processed += 1
        pending = {
            "frame_path": str(frame_path),
            "round_id": round_id,
            "right": meld_counts(current, seats={"right"}),
            "all_meld": meld_counts(current),
            "right_group_keys": [
                column.get("key")
                for column in layouts["right"]["columns"]
            ],
            "right_group_axes": sorted({
                column.get("group_axis")
                for column in layouts["right"]["columns"]
            }),
            "temporal_groups_applied": int(
                (current.get("quality") or {}).get(
                    "temporal_meld_identities", 0,
                )
            ),
        }
    retain_pending("final_incomplete_round")

    right = {}
    all_seats = {}
    for index, row in enumerate(boundary_rows, start=1):
        key = str(index)
        right[key] = row["right"]
        all_seats[key] = row["all_meld"]
    return {
        "definition": (
            "current detector and live temporal confirmation replayed in "
            "frame order; metrics use the last actionable frame before "
            "each settlement, plus the final incomplete round"
        ),
        "requested_frames": len(boundary_frame_paths(rows, target=target)),
        "processed_frames": len(boundary_rows),
        "processed_actionable_frames": actionable_processed,
        "temporal_groups_applied": temporal_applied,
        "error_count": len(errors),
        "right_meld": _sum_latest(right),
        "all_meld": _sum_latest(all_seats),
        "rows": boundary_rows,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history-dir", type=Path, required=True)
    parser.add_argument("--target", default="V1-5")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-check-limit", type=int, default=24)
    args = parser.parse_args()

    rows = load_states(args.history_dir, target=args.target)
    report, candidates = replay_states(rows)
    current_geometry = replay_current_boundary_geometry(
        rows,
        target=args.target,
    )
    measured = report["offline_targets"]["measured"]
    if current_geometry["right_meld"]["occupied"]:
        measured["right_meld_semantic_unknown_percent"] = (
            current_geometry["right_meld"]["semantic_unknown_percent"]
        )
    if current_geometry["all_meld"]["occupied"]:
        measured["all_meld_semantic_unknown_percent"] = (
            current_geometry["all_meld"]["semantic_unknown_percent"]
        )
    report["offline_targets"]["passed"] = {
        key: measured[key] <= threshold
        for key, threshold in TARGETS.items()
    }
    report["offline_targets"]["all_passed"] = all(
        report["offline_targets"]["passed"].values()
    )
    report["offline_targets"]["measurement_sources"] = {
        "public_visual_identity_unknown_percent": (
            "archived_boundary_replay_with_current_identity_resolver"
        ),
        "right_meld_semantic_unknown_percent": (
            "current_boundary_frame_geometry_replay"
        ),
        "all_meld_semantic_unknown_percent": (
            "current_boundary_frame_geometry_replay"
        ),
    }
    report = {
        "schema": "mayou.recognition-optimization-replay.v1",
        "history_dir": str(args.history_dir.resolve()),
        "target": args.target,
        **report,
        "current_geometry_boundary_replay": current_geometry,
        "exact_frame_checks": verify_candidate_frames(
            candidates,
            limit=max(0, args.image_check_limit),
        ),
        "interpretation": (
            "Offline replay validates recognition behavior only. "
            "A new same-revision ten-room run remains required."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
