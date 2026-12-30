#!/usr/bin/env python3
"""Summarize one Mayou live-history window and audit discard strategy."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from datetime import datetime
import json
from pathlib import Path
from statistics import mean, median
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.engine.action_policy import (
    evaluate_chi_claim,
    evaluate_peng_claim,
    rank_discard_codes,
)
from src.engine.live_strategy import (
    LIVE_STRATEGY_SIMULATIONS,
    recommend_live_discard,
)
from src.engine.shanten import clear_shanten_cache
from src.recognize.perception import pile_strategy_signals


TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


def parse_time(value: str) -> datetime:
    return datetime.strptime(value, TIME_FORMAT)


def load_states(
    history_dir: Path,
    *,
    target: str,
    since: datetime | None = None,
    until: datetime | None = None,
) -> list[dict[str, Any]]:
    states = []
    for path in history_dir.glob(f"*-{target}.json"):
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
            created = parse_time(state["created_at"])
        except (OSError, KeyError, ValueError, json.JSONDecodeError):
            continue
        if since and created < since:
            continue
        if until and created > until:
            continue
        state["_history_path"] = str(path)
        states.append(state)
    return sorted(states, key=lambda item: item["created_at"])


def _round(value: float) -> float:
    return round(float(value), 4)


def _percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return _round(
        ordered[lower] * (1.0 - fraction)
        + ordered[upper] * fraction
    )


def validation_frame_key(state: dict[str, Any]) -> tuple[Any, ...]:
    """Identify one captured target frame across full/light history writes."""
    bridge = state.get("bridge") or {}
    input_state = state.get("input") or {}
    frame_id = input_state.get("target_frame_id")
    if frame_id is None:
        revision = (state.get("decision") or {}).get("state_revision")
        if isinstance(revision, str) and revision:
            frame_id = revision.split(":", 1)[0]
    if frame_id is None:
        frame_id = bridge.get("decision_sequence")
    return (
        state.get("target_device"),
        bridge.get("controller_epoch") or input_state.get("controller_epoch"),
        frame_id,
    )


def _state_information_score(state: dict[str, Any]) -> tuple[int, int]:
    perception = state.get("perception") or {}
    return (
        int(bool(perception.get("meld_pile_layouts")))
        + int(bool(perception.get("hand")))
        + int(bool(state.get("ledger")))
        + int(bool((state.get("decision") or {}).get("strategy"))),
        len(json.dumps(state, ensure_ascii=False, default=str)),
    )


def deduplicate_states(
    states: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Keep the richest history payload for each physical target frame."""
    by_frame: dict[tuple[Any, ...], dict[str, Any]] = {}
    for index, state in enumerate(states):
        key = validation_frame_key(state)
        if key[-1] is None:
            key = (*key, state.get("created_at"), index)
        current = by_frame.get(key)
        if (
            current is None
            or _state_information_score(state) > _state_information_score(current)
        ):
            by_frame[key] = state
    unique = sorted(by_frame.values(), key=lambda item: item.get("created_at", ""))
    return unique, {
        "raw_records": len(states),
        "unique_target_frames": len(unique),
        "duplicates_removed": len(states) - len(unique),
        "deduplication_key": (
            "target_device + controller_epoch + target_frame_id"
        ),
    }


def _recognition_quality(states: list[dict[str, Any]]) -> dict[str, Any]:
    hand_detected = 0
    hand_recognized = 0
    hand_unknown = 0
    right_face_slots = 0
    right_identity_tiles = 0
    right_visible_groups = 0
    right_unknown_groups = 0
    for state in states:
        perception = state.get("perception") or {}
        hand = perception.get("hand") or {}
        detected = int(hand.get("count", hand.get("detected_count", 0)) or 0)
        unknown = int(hand.get("unknown_count", 0) or 0)
        recognized = int(
            hand.get("recognized_count", max(0, detected - unknown)) or 0
        )
        hand_detected += detected
        hand_recognized += min(detected, recognized)
        hand_unknown += min(detected, unknown)
        right = (
            (perception.get("meld_pile_layouts") or {}).get("right") or {}
        )
        for group in right.get("columns") or []:
            faces = int(group.get("face_count", 0) or 0)
            if faces <= 0:
                continue
            right_visible_groups += 1
            right_face_slots += faces
            identities = [
                tile for tile in group.get("visible_tiles") or []
                if tile.get("code") not in {None, "?"}
            ]
            right_identity_tiles += min(faces, len(identities))
            if len(identities) < faces:
                right_unknown_groups += 1
    return {
        "measurement_scope": "deduplicated_target_frames",
        "precision": {
            "value": None,
            "status": "requires_human_labeled_fixtures",
            "note": (
                "unlabeled live history can measure coverage and stability, "
                "not false-positive precision"
            ),
        },
        "hand": {
            "detected_tiles": hand_detected,
            "recognized_tiles": hand_recognized,
            "unknown_tiles": hand_unknown,
            "recognition_coverage": _round(
                hand_recognized / hand_detected
            ) if hand_detected else None,
            "unknown_rate": _round(
                hand_unknown / hand_detected
            ) if hand_detected else None,
        },
        "right_meld": {
            "visible_groups": right_visible_groups,
            "face_slots": right_face_slots,
            "recognized_identity_tiles": right_identity_tiles,
            "identity_coverage": _round(
                right_identity_tiles / right_face_slots
            ) if right_face_slots else None,
            "semantic_unknown_groups": right_unknown_groups,
            "semantic_unknown_rate": _round(
                right_unknown_groups / right_visible_groups
            ) if right_visible_groups else None,
        },
    }


def _discard_audit(
    state: dict[str, Any], *, simulations: int,
) -> dict[str, Any] | None:
    decision = state.get("decision") or {}
    perception = state.get("perception") or {}
    multiview = state.get("multiview") or {}
    target = state.get("target_device")
    viewer = (multiview.get("viewers") or {}).get(target)
    if (
        decision.get("action") != "discard"
        or decision.get("status") != "recommendation"
        or not decision.get("strategy_ready")
        or not (decision.get("hand_quality") or {}).get("strategy_ready")
        or not perception
        or not viewer
    ):
        return None
    ledger_public_counts = (
        decision.get("ledger_public_counts")
        if "ledger_public_counts" in decision
        else (state.get("ledger") or {}).get("public_counts")
    )
    replay_snapshot = copy.deepcopy(perception)
    strategy_metadata = decision.get("strategy") or {}
    recorded_full = strategy_metadata.get("full") or {}
    input_contract = recorded_full.get("input_contract") or {}
    decision_codes = [
        str(code)
        for code in (
            input_contract.get("hand_codes")
            or decision.get("hand_codes", [])
        )
        if isinstance(code, str)
    ]
    visual_codes = [
        str(item["code"])
        for item in (replay_snapshot.get("hand") or {}).get("tiles", [])
        if item.get("code") and item.get("code") != "?"
    ]
    hand_reconstructed = bool(
        decision_codes and Counter(decision_codes) != Counter(visual_codes)
    )
    if hand_reconstructed:
        replay_hand = replay_snapshot.setdefault("hand", {})
        replay_hand.update({
            "tiles": [
                {
                    "code": code,
                    "confidence": 1.0,
                    "source": "recorded_decision_hand",
                }
                for code in decision_codes
            ],
            "count": len(decision_codes),
            "recognized_count": len(decision_codes),
            "unknown_count": 0,
            "count_is_lower_bound": False,
            "temporal_carried": False,
        })
    candidate_evaluation = (
        strategy_metadata.get("candidate_evaluation") or {}
    )
    replay_candidate_codes = (
        input_contract.get("requested_candidate_codes")
        if input_contract
        else candidate_evaluation.get("candidate_codes")
    )
    if not isinstance(replay_candidate_codes, list):
        replay_candidate_codes = None
    replay_variant = recorded_full.get("strategy_variant") or (
        "legacy_v1" if recorded_full else None
    )
    replay_seed = int(input_contract.get("seed", 20260714))
    position = (recorded_full.get("strategy_context") or {}).get("score_position")
    exact_replay = bool(input_contract) and (
        input_contract.get("requested_simulations", simulations) == simulations
    )
    replay_public_counts = (
        input_contract.get("visible_public_counts")
        if input_contract
        else ledger_public_counts
    )
    replay_started = time.perf_counter()
    full = recommend_live_discard(
        replay_snapshot,
        viewer,
        simulations=simulations,
        visible_public_counts=replay_public_counts,
        candidate_codes=replay_candidate_codes,
        strategy_variant=replay_variant,
        seed=replay_seed,
        score_position=position,
    )
    if full.get("evaluation_version"):
        exact_replay &= (
            recorded_full.get("evaluation_version") == full["evaluation_version"]
            and recorded_full.get("strategy_variant") == full["strategy_variant"]
            and input_contract == full["input_contract"]
            and recorded_full.get("public_evidence") == full["public_evidence"]
            # The in-memory context has tuples. Archived JSON has lists.
            and json.dumps(recorded_full.get("strategy_context"), sort_keys=True)
            == json.dumps(full["strategy_context"], sort_keys=True)
        )
    replay_latency_ms = (
        time.perf_counter() - replay_started
    ) * 1000.0
    executed_code = decision.get("code")
    fast_code = strategy_metadata.get("fast_code") or executed_code
    full_code = full.get("best_code")
    signals = pile_strategy_signals(
        perception["meld_pile_layouts"], perception["discard_piles"],
    )
    meld_types = [
        column.get("type_hint", "unknown")
        for column in perception["meld_pile_layouts"]["self"].get(
            "columns", []
        )
    ]
    candidate_ranked = rank_discard_codes(
        decision.get("hand_codes", []),
        [item["code"] for item in perception["hand"].get("bottom", [])],
        pao_danger_codes=set(viewer.get("pao_danger_tiles", [])),
        visible_discard_counts=signals["visible_discard_counts"],
        visible_public_counts=signals["visible_public_counts"],
        meld_types=meld_types,
    )
    candidate_code = candidate_ranked[0]["code"] if candidate_ranked else None
    options = {
        option["code"]: option for option in full.get("ranked_options", [])
    }
    executed_option = options.get(executed_code) or {}
    fast_option = options.get(fast_code) or {}
    full_option = options.get(full_code) or {}
    executed_net = float((executed_option.get("ev") or {}).get("net", 0.0))
    fast_net = float((fast_option.get("ev") or {}).get("net", 0.0))
    full_net = float((full_option.get("ev") or {}).get("net", 0.0))
    recorded_full_code = strategy_metadata.get("full_code")
    selection_policy = str(strategy_metadata.get("selection_policy") or "")
    recorded_reference_code = (
        executed_code
        if (
            selection_policy
            and (
                recorded_full_code is None
                or selection_policy.endswith("_full_ev_unavailable")
            )
        )
        else recorded_full_code or full_code
    )
    return {
        "created_at": state.get("created_at"),
        "history_path": state.get("_history_path"),
        "executed_code": executed_code,
        "fast_code": fast_code,
        "candidate_fast_code": candidate_code,
        "candidate_changed": bool(
            candidate_code and candidate_code != executed_code
        ),
        "candidate_full_agrees": bool(candidate_code and candidate_code == full_code),
        "full_code": full_code,
        "recorded_full_code": recorded_full_code,
        "recorded_reference_code": recorded_reference_code,
        "recorded_full_agrees": (
            None
            if recorded_full_code is None or not exact_replay
            else recorded_full_code == full_code
        ),
        "partial_replay_disagrees": bool(
            not exact_replay
            and recorded_full_code
            and recorded_full_code != full_code
        ),
        "disagrees": bool(
            recorded_reference_code
            and executed_code != recorded_reference_code
        ),
        "fast_disagrees": bool(
            recorded_reference_code
            and fast_code != recorded_reference_code
        ),
        "exact_replay": exact_replay,
        "replay_seed": replay_seed,
        "replay_variant": full.get("strategy_variant"),
        "replay_disagrees": (
            bool(full_code and executed_code != full_code)
            if exact_replay else None
        ),
        "fast_rank": executed_option.get("rank"),
        "ev_gap": _round(max(0.0, full_net - executed_net)),
        "fast_ev_gap": _round(max(0.0, full_net - fast_net)),
        "executed_net": _round(executed_net),
        "fast_net": _round(fast_net),
        "full_net": _round(full_net),
        "fast_shanten": (executed_option.get("attack") or {}).get(
            "shanten_after"
        ),
        "full_shanten": (full_option.get("attack") or {}).get(
            "shanten_after"
        ),
        "known_visible_tile_count": full.get("known_visible_tile_count", 0),
        "hand_codes": decision.get("hand_codes", []),
        "hand_reconstructed": hand_reconstructed,
        "replay_candidate_codes": replay_candidate_codes,
        "replay_latency_ms": _round(replay_latency_ms),
        "pao_danger_tiles": sorted(
            set((viewer or {}).get("pao_danger_tiles", []))
        ),
    }


def _response_audit(
    state: dict[str, Any],
) -> dict[str, Any] | None:
    decision = state.get("decision") or {}
    action = decision.get("action")
    recorded = decision.get("response_decision") or {}
    input_contract = decision.get("response_input_contract") or {}
    hand_codes = [
        str(code)
        for code in (
            input_contract.get("hand_codes")
            or decision.get("hand_codes")
            or []
        )
        if isinstance(code, str) and code != "?"
    ]
    offered_code = (
        input_contract.get("offered_code")
        if "offered_code" in input_contract
        else decision.get("code")
    )
    if (
        decision.get("status") != "recommendation"
        or action not in {"chi", "peng"}
        or not recorded
        or not hand_codes
        or not isinstance(offered_code, str)
    ):
        return None
    perception = state.get("perception") or {}
    self_layout = (
        (perception.get("meld_pile_layouts") or {}).get("self")
        or {}
    )
    meld_types = (
        [
            str(meld_type)
            for meld_type in input_contract.get("meld_types") or []
        ]
        if "meld_types" in input_contract
        else [
            str(column.get("type_hint") or "group_unknown")
            for column in self_layout.get("columns") or []
        ]
    )
    signals = perception.get("strategy_signals") or {}
    kwargs = {
        "pao_danger_codes": set(
            input_contract.get("pao_danger_codes")
            if "pao_danger_codes" in input_contract
            else signals.get("pao_danger_tiles") or []
        ),
        "visible_discard_counts": (
            input_contract.get("visible_discard_counts")
            if "visible_discard_counts" in input_contract
            else signals.get("visible_discard_counts") or {}
        ),
    }
    public_counts = (
        input_contract.get("visible_public_counts")
        if "visible_public_counts" in input_contract
        else (
            decision.get("ledger_public_counts")
            if "ledger_public_counts" in decision
            else (state.get("ledger") or {}).get("public_counts") or {}
        )
    )
    started = time.perf_counter()
    if action == "chi":
        replayed = evaluate_chi_claim(
            hand_codes,
            offered_code,
            meld_types,
            public_counts,
            **kwargs,
        )
        control_keys = (
            "take",
            "offered_tile",
            "support_tiles",
            "meld_type",
            "option_count",
            "shanten_before",
            "shanten_after",
            "post_claim_discard",
            "post_discard_shanten",
        )
    else:
        replayed = evaluate_peng_claim(
            hand_codes,
            offered_code,
            meld_types,
            public_counts,
            **kwargs,
        )
        control_keys = (
            "take",
            "tile",
            "shanten_before",
            "shanten_after",
            "post_claim_discard",
            "post_discard_shanten",
        )
    latency_ms = (time.perf_counter() - started) * 1000.0
    telemetry_keys = ("remaining_improving_draws",)
    control_mismatches = {
        key: {
            "recorded": recorded.get(key),
            "replayed": replayed.get(key),
        }
        for key in control_keys
        if recorded.get(key) != replayed.get(key)
    }
    telemetry_mismatches = {
        key: {
            "recorded": recorded.get(key),
            "replayed": replayed.get(key),
        }
        for key in telemetry_keys
        if recorded.get(key) != replayed.get(key)
    }
    mismatches = {**control_mismatches, **telemetry_mismatches}
    return {
        "created_at": state.get("created_at"),
        "history_path": state.get("_history_path"),
        "action": action,
        "latency_ms": _round(latency_ms),
        "input_contract_source": (
            "recorded"
            if input_contract
            else "legacy_attached_ledger"
        ),
        "control_matched": not control_mismatches,
        "telemetry_matched": not telemetry_mismatches,
        "matched": not mismatches,
        "control_mismatches": control_mismatches,
        "telemetry_mismatches": telemetry_mismatches,
        "mismatches": mismatches,
    }


def analyze_states(
    states: list[dict[str, Any]],
    *,
    simulations: int = LIVE_STRATEGY_SIMULATIONS,
    deduplicate: bool = True,
) -> dict[str, Any]:
    raw_states = list(states)
    if deduplicate:
        states, sample_accounting = deduplicate_states(raw_states)
    else:
        sample_accounting = {
            "raw_records": len(raw_states),
            "unique_target_frames": len(raw_states),
            "duplicates_removed": 0,
            "deduplication_key": None,
        }
    statuses = Counter()
    actions = Counter()
    reasons = Counter()
    latencies = []
    hand_coverages = []
    response_rows = []
    response_replay_rows = []
    discard_rows = []
    clear_shanten_cache()
    for state in states:
        decision = state.get("decision") or {}
        status = decision.get("status", "unknown")
        action = decision.get("action") or "none"
        statuses[status] += 1
        if status == "recommendation":
            actions[action] += 1
        reason = decision.get("reason")
        if reason:
            reasons[reason] += 1
        latency = float((state.get("latency_ms") or {}).get("total", 0.0))
        if latency > 0:
            latencies.append(latency)
        quality = (state.get("perception") or {}).get("quality") or {}
        if "hand_recognition_coverage" in quality:
            hand_coverages.append(
                float(quality.get("hand_recognition_coverage", 0.0))
            )
        if action in {"pass", "chi", "peng", "hu"}:
            candidates = decision.get("response_candidates") or []
            response_rows.append({
                "created_at": state.get("created_at"),
                "action": action,
                "candidate_actions": [name for name, _item in candidates],
                "reason": reason,
            })
        response_audit = _response_audit(state)
        if response_audit:
            response_replay_rows.append(response_audit)
        audit = _discard_audit(state, simulations=simulations)
        if audit:
            discard_rows.append(audit)

    disagreements = [row for row in discard_rows if row["disagrees"]]
    fast_disagreements = [
        row for row in discard_rows if row["fast_disagrees"]
    ]
    recorded_full_mismatches = [
        row for row in discard_rows
        if row["recorded_full_agrees"] is False
    ]
    partial_replay_mismatches = [
        row for row in discard_rows if row["partial_replay_disagrees"]
    ]
    exact_replays = [row for row in discard_rows if row["exact_replay"]]
    exact_replay_disagreements = [
        row for row in exact_replays if row["replay_disagrees"]
    ]
    candidate_agreements = [
        row for row in discard_rows if row["candidate_full_agrees"]
    ]
    gaps = [row["ev_gap"] for row in disagreements]
    meaningful = [
        row for row in disagreements
        if row["ev_gap"] >= 1.0 or (row.get("fast_rank") or 1) >= 3
    ]
    response_latencies = [
        row["latency_ms"] for row in response_replay_rows
    ]
    discard_latencies = [
        row["replay_latency_ms"] for row in discard_rows
    ]
    return {
        "schema": "mayou.validation-history-audit.v1",
        "generated_at": datetime.now().strftime(TIME_FORMAT),
        "window": {
            "first": states[0]["created_at"] if states else None,
            "last": states[-1]["created_at"] if states else None,
            "records": len(states),
        },
        "sample_accounting": sample_accounting,
        "recognition_quality": _recognition_quality(states),
        "decisions": {
            "by_status": dict(statuses),
            "by_action": dict(actions),
            "top_reasons": [
                {"reason": reason, "count": count}
                for reason, count in reasons.most_common(12)
            ],
        },
        "quality": {
            "average_latency_ms": _round(mean(latencies)) if latencies else 0.0,
            "median_latency_ms": _round(median(latencies)) if latencies else 0.0,
            "max_latency_ms": _round(max(latencies)) if latencies else 0.0,
            "average_hand_coverage": (
                _round(mean(hand_coverages)) if hand_coverages else 0.0
            ),
            "incomplete_hand_frames": sum(
                coverage < 1.0 for coverage in hand_coverages
            ),
        },
        "responses": {
            "count": len(response_rows),
            "by_action": dict(Counter(row["action"] for row in response_rows)),
            "passes_with_claim_candidates": sum(
                row["action"] == "pass" and bool(row["candidate_actions"])
                for row in response_rows
            ),
            "rows": response_rows,
        },
        "response_replay": {
            "count": len(response_replay_rows),
            "control_matched": sum(
                row["control_matched"] for row in response_replay_rows
            ),
            "all_control_matched": bool(response_replay_rows) and all(
                row["control_matched"] for row in response_replay_rows
            ),
            "telemetry_matched": sum(
                row["telemetry_matched"] for row in response_replay_rows
            ),
            "all_telemetry_matched": bool(response_replay_rows) and all(
                row["telemetry_matched"] for row in response_replay_rows
            ),
            "matched": sum(
                row["matched"] for row in response_replay_rows
            ),
            "all_matched": bool(response_replay_rows) and all(
                row["matched"] for row in response_replay_rows
            ),
            "latency_ms": {
                "p50": _percentile(response_latencies, 0.50),
                "p95": _percentile(response_latencies, 0.95),
                "max": _round(max(response_latencies))
                if response_latencies else 0.0,
            },
            "by_action": dict(Counter(
                row["action"] for row in response_replay_rows
            )),
            "input_contract_sources": dict(Counter(
                row["input_contract_source"]
                for row in response_replay_rows
            )),
            "control_mismatches": [
                row for row in response_replay_rows
                if not row["control_matched"]
            ],
            "telemetry_mismatches": [
                row for row in response_replay_rows
                if not row["telemetry_matched"]
            ],
            "mismatches": [
                row for row in response_replay_rows
                if not row["matched"]
            ],
        },
        "discard_audit": {
            "count": len(discard_rows),
            "agreement_count": len(discard_rows) - len(disagreements),
            "agreement_rate": (
                _round((len(discard_rows) - len(disagreements)) / len(discard_rows))
                if discard_rows else 0.0
            ),
            "disagreement_count": len(disagreements),
            "fast_full_disagreement_count": len(fast_disagreements),
            "recorded_full_replay_mismatch_count": len(
                recorded_full_mismatches
            ),
            "partial_input_recompute_mismatch_count": len(
                partial_replay_mismatches
            ),
            "exact_replay_count": len(exact_replays),
            "exact_replay_disagreement_count": len(
                exact_replay_disagreements
            ),
            "exact_replay_agreement_rate": (
                _round(
                    (
                        len(exact_replays)
                        - len(exact_replay_disagreements)
                    ) / len(exact_replays)
                )
                if exact_replays else None
            ),
            "candidate_change_count": sum(
                row["candidate_changed"] for row in discard_rows
            ),
            "candidate_full_agreement_count": len(candidate_agreements),
            "candidate_full_agreement_rate": (
                _round(len(candidate_agreements) / len(discard_rows))
                if discard_rows else 0.0
            ),
            "average_disagreement_ev_gap": _round(mean(gaps)) if gaps else 0.0,
            "max_disagreement_ev_gap": _round(max(gaps)) if gaps else 0.0,
            "meaningful_disagreements": meaningful,
            "replay_latency_ms": {
                "p50": _percentile(discard_latencies, 0.50),
                "p95": _percentile(discard_latencies, 0.95),
                "max": _round(max(discard_latencies))
                if discard_latencies else 0.0,
            },
            "rows": discard_rows,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--history-dir", type=Path, nargs="+",
        default=[Path("runtime/validation/live-history")],
    )
    parser.add_argument("--target", default="V1-5")
    parser.add_argument("--since")
    parser.add_argument("--until")
    parser.add_argument(
        "--simulations",
        type=int,
        default=LIVE_STRATEGY_SIMULATIONS,
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--no-deduplicate", action="store_true")
    args = parser.parse_args()
    if args.simulations <= 0:
        parser.error("--simulations must be positive")
    states = []
    for value in args.history_dir:
        history_dir = value if value.is_absolute() else ROOT / value
        states.extend(load_states(
            history_dir,
            target=args.target,
            since=parse_time(args.since) if args.since else None,
            until=parse_time(args.until) if args.until else None,
        ))
    states.sort(key=lambda item: item["created_at"])
    report = analyze_states(
        states,
        simulations=args.simulations,
        deduplicate=not args.no_deduplicate,
    )
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        out = args.out if args.out.is_absolute() else ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
