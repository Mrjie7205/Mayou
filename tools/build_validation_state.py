#!/usr/bin/env python3
"""Build the machine-readable state consumed by the recommendation panel."""
from __future__ import annotations

import argparse
import copy
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.engine.live_strategy import (
    LIVE_STRATEGY_SIMULATIONS,
    recommend_live_discard,
)
from src.engine.action_policy import (
    MIN_STRATEGY_TILE_CONFIDENCE,
    choose_chi_response_state,
    choose_peng_response_state,
    choose_strategy_discard_state,
    evaluate_bi_choice_options,
    evaluate_chi_claim,
    evaluate_chi_choice_options,
)
from src.engine.tiles import parse
from src.recognize.multiview import DEVICE_ORDER, fuse_multiview_snapshots
from src.recognize.perception import pile_strategy_signals, snapshot_frame


def _normalize_tile_code(code: Any) -> str | None:
    if not code:
        return None
    try:
        return parse(str(code)).code
    except (TypeError, ValueError):
        return None


def latest_frames() -> dict[str, Path]:
    frames = {}
    frame_dir = ROOT / "runtime" / "frames"
    for device in DEVICE_ORDER:
        candidates = sorted(
            frame_dir.glob(f"{device}.*.png"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            frames[device] = candidates[0]
    return frames


def _freeze_frame_paths(
    frame_paths: dict[str, Path],
    snapshot_dir: Path,
) -> dict[str, Path]:
    """Copy one synchronized frame set before recognition starts."""
    frozen = {}
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    for device, source in frame_paths.items():
        source = Path(source)
        payload = source.read_bytes()
        if not payload:
            raise ValueError(f"Frame is empty: {source}")
        destination = snapshot_dir / f"{device}{source.suffix or '.png'}"
        destination.write_bytes(payload)
        frozen[device] = destination
    return frozen


def _target_perception(snapshot: dict[str, Any]) -> dict[str, Any]:
    return {
        "screen": snapshot["screen"],
        "actions": snapshot["actions"],
        "chi_choice": snapshot.get("chi_choice"),
        "bi_choice": snapshot.get("bi_choice"),
        "response_offered_tile": snapshot.get("response_offered_tile"),
        "hand": snapshot["hand"],
        "meld_pile_layouts": snapshot["meld_pile_layouts"],
        "discard_piles": snapshot["discard_piles"],
        "strategy_signals": snapshot["strategy_signals"],
        "quality": snapshot["quality"],
    }


def _reader_hand(snapshot: dict[str, Any]) -> dict[str, Any]:
    hand = snapshot["hand"]
    top = [
        (item["code"], float(item.get("confidence", 0.0)))
        for item in hand["top"]
    ]
    bottom = [
        (item["code"], float(item.get("confidence", 0.0)))
        for item in hand["bottom"]
    ]
    missing = max(0, int(hand["count"]) - len(top) - len(bottom))
    top.extend([("?", 0.0)] * missing)
    return {
        "top": top,
        "bottom": bottom,
        "codes": [code for code, _confidence in top + bottom],
        "detected_count": hand["count"],
        "count_is_lower_bound": bool(hand.get("count_is_lower_bound")),
        "top_occluded": bool(
            (snapshot.get("quality") or {}).get("hand_top_occluded")
        ),
        "positions": hand["positions"],
    }


def apply_known_self_melds(
    snapshot: dict[str, Any],
    known_self_melds: dict[str, dict[str, Any]] | None,
) -> int:
    """Carry proven single-view meld identities through later occlusion."""
    if not known_self_melds:
        return 0
    layouts = snapshot.get("meld_pile_layouts") or {}
    applied = 0
    for seat, layout in layouts.items():
        for column in (layout or {}).get("columns", []):
            group_key = column.get("key")
            key = (
                str(group_key or column.get("x"))
                if seat == "self"
                else f"{seat}:{group_key or column.get('x')}"
            )
            known = known_self_melds.get(key)
            if not known or known.get("confirmed") is not True:
                continue
            visible_slots = int(column.get("visible_slots", 0))
            if visible_slots not in (3, 4):
                continue
            current_codes = [
                str(tile.get("code"))
                for tile in column.get("visible_tiles", [])
                if tile.get("code") and tile.get("code") != "?"
            ]
            occupied_states = [
                slot.get("state")
                for slot in column.get("slots", [])
                if slot.get("state") != "empty"
            ]
            same_tile_types = {
                "kan",
                "kan_or_wei",
                "pao",
                "peng",
                "quad_unknown",
                "ti_or_pao",
                "triplet_occluded",
                "triplet_unknown",
                "wei",
            }
            structural_same_tile = bool(
                column.get("same_tile_group")
                or column.get("type_hint") in same_tile_types
                or (
                    occupied_states
                    and all(state == "back" for state in occupied_states)
                )
                or (
                    visible_slots in (3, 4)
                    and occupied_states.count("face") == 1
                    and occupied_states.count("back")
                    == visible_slots - 1
                )
            )
            current_complete = bool(
                len(current_codes) >= visible_slots
                or (
                    column.get("same_tile_group")
                    and len(set(current_codes)) == 1
                    and current_codes
                )
            )
            if current_complete:
                continue

            known_same_tile = bool(
                known.get("same_tile")
                or (
                    known.get("code")
                    and not known.get("codes")
                )
            )
            known_codes = [
                str(code)
                for code in known.get("codes") or []
                if code and code != "?"
            ]
            if known_same_tile:
                known_code = str(
                    known.get("code")
                    or (known_codes[0] if known_codes else "")
                )
                if not known_code:
                    continue
                if (
                    not structural_same_tile
                    or any(code != known_code for code in current_codes)
                ):
                    continue
                resolved_codes = [known_code]
            else:
                known_slots = int(known.get("visible_slots", 0))
                if (
                    structural_same_tile
                    or known_slots != visible_slots
                    or len(known_codes) != visible_slots
                ):
                    continue
                current_counts = Counter(current_codes)
                known_counts = Counter(known_codes)
                if any(
                    count > known_counts.get(code, 0)
                    for code, count in current_counts.items()
                ):
                    continue
                resolved_codes = known_codes

            source = (
                "temporal_carry" if seat == "self" else "temporal_group"
            )
            column["visible_tiles"] = [
                {
                    "code": code,
                    "confidence": float(known["confidence"]),
                    "source": source,
                }
                for code in resolved_codes
            ]
            column["identity_source"] = source
            column["same_tile_group"] = known_same_tile
            column["group_size"] = max(
                visible_slots,
                int(known.get("visible_slots", 0)),
            )
            if (
                not known_same_tile
                and column.get("type_hint") in {
                    "exposed_group_unknown",
                    "group_unknown",
                }
                and known.get("type_hint")
            ):
                column["type_hint"] = known["type_hint"]
            applied += 1
    if not applied:
        return 0
    for layout in layouts.values():
        layout["tile_identity_pending"] = any(
            column.get("back_count", 0) > 0
            and not column.get("visible_tiles")
            for column in layout.get("columns", [])
        )
    snapshot["self_meld_layout"] = layouts.get("self") or {}
    snapshot["strategy_signals"] = pile_strategy_signals(
        layouts,
        snapshot.get("discard_piles") or {},
    )
    snapshot.setdefault("quality", {})["temporal_meld_identities"] = applied
    return applied


def apply_known_self_columns(
    snapshot: dict[str, Any],
    known_self_columns: dict[str, dict[str, Any]] | None,
) -> int:
    """Restore confirmed exposed columns hidden by the tutorial pointer."""
    if not known_self_columns:
        return 0
    hand_codes = [
        tile.get("code")
        for tile in (snapshot.get("hand") or {}).get("tiles", [])
        if tile.get("code")
    ]
    hand_signature = tuple(sorted(hand_codes))
    layouts = snapshot.get("meld_pile_layouts") or {}
    self_layout = layouts.get("self") or {}
    current = {
        str(column.get("x")): column
        for column in self_layout.get("columns", [])
    }
    applied = 0
    for key, known in known_self_columns.items():
        if (
            known.get("confirmed") is not True
            or tuple(known.get("hand_signature") or ()) != hand_signature
        ):
            continue
        known_column = known.get("column") or {}
        column = current.get(key)
        current_codes = [
            tile.get("code")
            for tile in (column or {}).get("visible_tiles", [])
            if tile.get("code")
        ]
        current_complete = bool(
            column
            and int(column.get("visible_slots", 0)) == 3
            and int(column.get("face_count", 0)) == 3
            and len(current_codes) == 3
            and all(
                float(tile.get("confidence", 0.0)) >= 0.85
                for tile in column.get("visible_tiles", [])
            )
        )
        known_codes = [
            tile.get("code")
            for tile in known_column.get("visible_tiles", [])
            if tile.get("code")
        ]
        if current_complete and current_codes == known_codes:
            continue
        restored = copy.deepcopy(known_column)
        restored["identity_source"] = "temporal_column"
        for tile in restored.get("visible_tiles", []):
            tile["source"] = "temporal_column"
        current[key] = restored
        applied += 1
    if not applied:
        return 0
    self_layout["columns"] = sorted(
        current.values(),
        key=lambda column: int(column.get("x", 0)),
    )
    self_layout["column_count"] = len(self_layout["columns"])
    self_layout["tile_identity_pending"] = any(
        column.get("back_count", 0) > 0 and not column.get("visible_tiles")
        for column in self_layout["columns"]
    )
    snapshot["self_meld_layout"] = self_layout
    snapshot["strategy_signals"] = pile_strategy_signals(
        layouts,
        snapshot.get("discard_piles") or {},
    )
    snapshot.setdefault("quality", {})["temporal_meld_columns"] = applied
    return applied


def apply_confirmed_self_claims(
    snapshot: dict[str, Any],
    known_self_claims: dict[str, dict[str, Any]] | None,
) -> int:
    """Prefer an accepted claim over ambiguous vertical meld OCR."""
    if not known_self_claims:
        return 0
    layouts = snapshot.get("meld_pile_layouts") or {}
    self_layout = layouts.get("self") or {}
    columns = sorted(
        self_layout.get("columns", []),
        key=lambda column: int(column.get("x", 0)),
    )
    applied = 0
    for raw_index, known in known_self_claims.items():
        if known.get("confirmed") is not True:
            continue
        try:
            index = int(raw_index)
        except (TypeError, ValueError):
            continue
        if not 0 <= index < len(columns):
            continue
        codes = [
            code for code in known.get("codes", [])
            if isinstance(code, str) and code not in {"", "?"}
        ]
        if len(codes) != 3:
            continue
        column = columns[index]
        visible_slots = int(column.get("visible_slots", 0))
        occupied_states = [
            slot.get("state")
            for slot in column.get("slots", [])
            if slot.get("state") != "empty"
        ]
        pointer_covered_triplet = (
            visible_slots == 4 and "occluded" in occupied_states
        )
        if visible_slots != 3 and not pointer_covered_triplet:
            continue
        if pointer_covered_triplet:
            # A moving guide/tenpai overlay can make the empty slot above a
            # confirmed three-tile claim look like a fourth back tile.  The
            # accepted claim transaction is exact evidence for three tiles;
            # a partially occluded frame is not sufficient evidence of a
            # later quad upgrade.  Preserve the raw visual structure for
            # audit, but expose the confirmed three-slot structure to every
            # downstream counter and strategy consumer.  A genuinely upgraded
            # four-tile group will be accepted once it is visible without the
            # occlusion and therefore bypasses this recovery branch.
            occupied_slots = [
                copy.deepcopy(slot)
                for slot in column.get("slots", [])
                if slot.get("state") != "empty"
            ]
            column["occluded_visual_structure"] = {
                "visible_slots": visible_slots,
                "group_size": int(
                    column.get("group_size", visible_slots)
                ),
                "type_hint": column.get("type_hint"),
                "back_count": int(column.get("back_count", 0)),
                "face_count": int(column.get("face_count", 0)),
                "slot_states": occupied_states,
            }
            recovered_slots = occupied_slots[-3:]
            while len(recovered_slots) < 3:
                recovered_slots.insert(0, {})
            for slot in recovered_slots:
                slot["visual_state"] = slot.get("state")
                slot["state"] = "face"
                slot["source"] = "confirmed_claim_structure"
            column.update({
                "visible_slots": 3,
                "group_size": 3,
                "face_count": 3,
                "back_count": 0,
                "slots": recovered_slots,
                "structure_source": "confirmed_claim_occlusion_recovery",
                "structure_recovered_from_occlusion": True,
            })
        column["visible_tiles"] = [{
            "code": code,
            "confidence": 1.0,
            "source": "confirmed_claim",
        } for code in codes]
        column["type_hint"] = known.get("action", "chi")
        column["claim_meld_type"] = known.get("meld_type")
        column["identity_source"] = "confirmed_claim"
        column["same_tile_group"] = bool(
            len(set(codes)) == 1
            and known.get("action") in {"peng", "pao", "ti"}
        )
        applied += 1
    if not applied:
        return 0
    self_layout["columns"] = columns
    self_layout["column_count"] = len(columns)
    self_layout["tile_identity_pending"] = any(
        column.get("back_count", 0) > 0 and not column.get("visible_tiles")
        for column in columns
    )
    snapshot["self_meld_layout"] = self_layout
    snapshot["strategy_signals"] = pile_strategy_signals(
        layouts,
        snapshot.get("discard_piles") or {},
    )
    snapshot.setdefault("quality", {})["confirmed_claim_identities"] = applied
    return applied


def apply_known_hand(
    snapshot: dict[str, Any],
    known_hand: dict[str, Any] | None,
) -> bool:
    """Fill a transiently occluded hand from two matching stable readings."""
    if not known_hand or known_hand.get("confirmed") is not True:
        return False
    hand = snapshot.get("hand") or {}
    detected_count = int(hand.get("count", 0))
    recognized = [
        item.get("code")
        for item in hand.get("tiles", [])
        if item.get("code")
    ]
    known_tiles = known_hand.get("tiles") or []
    known_codes = [
        item.get("code") for item in known_tiles if item.get("code")
    ]
    unknown_count = int(hand.get("unknown_count", 0))
    count_is_lower_bound = bool(hand.get("count_is_lower_bound"))
    actions = snapshot.get("actions") or {}
    overlay_occlusion = bool(
        actions.get("action_bar")
        or actions.get("chi_choice_popup")
        or actions.get("bi_choice_popup")
    )
    missing_count = len(known_codes) - detected_count
    fills_unknown = (
        detected_count == len(known_codes)
        and unknown_count >= 1
        and not count_is_lower_bound
    )
    fills_overlay_occlusion = (
        count_is_lower_bound
        and unknown_count == 0
        and overlay_occlusion
        and 1 <= missing_count <= 2
    )
    fills_discard_guide_occlusion = (
        count_is_lower_bound
        and unknown_count >= 1
        and bool(actions.get("discard_guide"))
        and detected_count == len(known_codes)
    )
    if not (
        fills_unknown
        or fills_overlay_occlusion
        or fills_discard_guide_occlusion
    ):
        return False
    recognized_counts = Counter(recognized)
    known_counts = Counter(known_codes)
    if any(
        count > known_counts.get(code, 0)
        for code, count in recognized_counts.items()
    ):
        return False
    hand.update({
        "tiles": copy.deepcopy(known_tiles),
        "top": copy.deepcopy(known_hand.get("top") or []),
        "bottom": copy.deepcopy(known_hand.get("bottom") or []),
        "observations": copy.deepcopy(
            known_hand.get("observations") or [],
        ),
        "count": len(known_codes),
        "recognized_count": len(known_codes),
        "unknown_count": 0,
        "count_is_lower_bound": False,
        "temporal_carried": True,
    })
    quality = snapshot.setdefault("quality", {})
    quality.update({
        "hand_min_confidence": float(known_hand["min_confidence"]),
        "hand_avg_confidence": float(known_hand["avg_confidence"]),
        "hand_low_confidence": False,
        "hand_recognition_coverage": 1.0,
        "hand_top_occluded": False,
        "temporal_hand_identity": True,
    })
    return True


def ledger_verified_response_hand(
    snapshot: dict[str, Any],
    ledger_snapshot: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Recover an occluded response hand from the verified round ledger.

    The response bar can cover one or two closed tiles. A prior conservation
    repair may also leave the same low-confidence visual alias in later frames.
    Only a verified ledger, a subset-compatible frame, and an explicit repair
    event may override such an alias.
    """
    actions = snapshot.get("actions") or {}
    ledger_health = (ledger_snapshot or {}).get("health") or {}
    ledger_hand = (ledger_snapshot or {}).get("self_hand") or {}
    if not (
        actions.get("action_bar")
        and ledger_snapshot
        and ledger_snapshot.get("phase") == "active"
        and ledger_health.get("strategy_safe")
        and ledger_hand.get("confirmed")
    ):
        return None, None

    ledger_codes = [
        str(code) for code in ledger_hand.get("codes") or []
        if isinstance(code, str) and code != "?"
    ]
    hand = snapshot.get("hand") or {}
    tiles = [
        tile for tile in hand.get("tiles") or []
        if isinstance(tile, dict)
        and isinstance(tile.get("code"), str)
        and tile.get("code") != "?"
    ]
    if not ledger_codes or not tiles:
        return None, None

    expected = Counter(ledger_codes)
    normalized = Counter(str(tile["code"]) for tile in tiles)
    public_counts = Counter(
        (ledger_snapshot or {}).get("public_counts") or {},
    )
    repairs = [
        event for event in reversed((ledger_snapshot or {}).get("events") or [])
        if event.get("type") == "self_hand_conservation_reconciled"
        and isinstance(event.get("stale_code"), str)
        and isinstance(event.get("replacement_code"), str)
    ]
    applied_repairs = []
    for repair in repairs:
        stale = str(repair["stale_code"])
        replacement = str(repair["replacement_code"])
        excess = normalized[stale] - expected[stale]
        deficit = expected[replacement] - normalized[replacement]
        low_confidence_aliases = sum(
            str(tile.get("code")) == stale
            and float(tile.get("confidence", 0.0))
            < MIN_STRATEGY_TILE_CONFIDENCE
            for tile in tiles
        )
        proven_count = int(repair.get("proven_public_count", 0))
        replace_count = min(excess, deficit, low_confidence_aliases)
        if (
            replace_count <= 0
            or proven_count != 4
            or public_counts[stale] < proven_count
        ):
            continue
        normalized[stale] -= replace_count
        normalized[replacement] += replace_count
        applied_repairs.append({
            "stale_code": stale,
            "replacement_code": replacement,
            "count": replace_count,
            "controller_event_id": repair.get("controller_event_id"),
        })

    applied_candidate_aliases = []
    excess = normalized - expected
    deficit = expected - normalized
    unresolved_count = len(ledger_codes) - len(tiles)
    if (
        0 <= unresolved_count <= 2
        and sum(excess.values()) == 1
        and sum(deficit.values()) == unresolved_count + 1
    ):
        visual_code = next(iter(excess))
        ledger_code = next(iter(deficit))
        observations = hand.get("observations") or tiles
        viable = []
        for observation in observations:
            if str(observation.get("code")) != visual_code:
                continue
            candidates = {
                str(candidate.get("code")): float(
                    candidate.get("confidence", 0.0),
                )
                for candidate in observation.get("candidates") or []
                if isinstance(candidate, dict) and candidate.get("code")
            }
            if observation.get("runner_up_code") == ledger_code:
                candidates.setdefault(
                    ledger_code,
                    float(observation.get("runner_up_confidence", 0.0)),
                )
            candidate_confidence = candidates.get(ledger_code, 0.0)
            visual_confidence = float(observation.get("confidence", 0.0))
            same_rank_alias = bool(
                len(visual_code) >= 2
                and len(ledger_code) >= 2
                and visual_code[0] != ledger_code[0]
                and visual_code[1:] == ledger_code[1:]
            )
            if (
                same_rank_alias
                and candidate_confidence >= 0.75
                and visual_confidence - candidate_confidence <= 0.20
            ):
                viable.append((
                    candidate_confidence,
                    observation,
                    visual_confidence,
                ))
        if len(viable) == 1:
            candidate_confidence, observation, visual_confidence = viable[0]
            normalized[visual_code] -= 1
            normalized[ledger_code] += 1
            applied_candidate_aliases.append({
                "position_key": observation.get("position_key"),
                "visual_code": visual_code,
                "ledger_code": ledger_code,
                "visual_confidence": round(visual_confidence, 4),
                "candidate_confidence": round(candidate_confidence, 4),
                "margin": round(
                    visual_confidence - candidate_confidence,
                    4,
                ),
            })

    missing_count = len(ledger_codes) - len(tiles)
    frame_is_occluded = bool(
        hand.get("count_is_lower_bound")
        or hand.get("top_occluded")
        or (snapshot.get("quality") or {}).get("hand_top_occluded")
    )
    if (
        missing_count < 0
        or missing_count > 2
        or any(count > expected[code] for code, count in normalized.items())
        or not (
            frame_is_occluded
            or applied_repairs
            or applied_candidate_aliases
        )
    ):
        return None, None

    reader_hand = {
        "top": [(code, 1.0) for code in ledger_codes],
        "bottom": [],
        "codes": list(ledger_codes),
        "detected_count": len(ledger_codes),
        "count_is_lower_bound": False,
        "top_occluded": False,
    }
    proof = {
        "source": "round_ledger",
        "ledger_revision": ledger_snapshot.get("revision"),
        "ledger_round_id": ledger_snapshot.get("round_id"),
        "observed_codes": [
            str(tile["code"]) for tile in tiles
        ],
        "normalized_observed_counts": dict(sorted(normalized.items())),
        "missing_count": missing_count,
        "frame_occluded": frame_is_occluded,
        "applied_conservation_repairs": applied_repairs,
        "applied_candidate_aliases": applied_candidate_aliases,
    }
    return reader_hand, proof


def _complete_pending_chi_options(
    options: list[dict[str, Any]],
    pending_self_claim: dict[str, Any] | None,
    hand_codes: list[str],
) -> tuple[list[dict[str, Any]], str | None]:
    """Complete an occluded chi-choice row from already-proven state.

    The client hides the offered tile beneath the choice overlay. The pending
    claim is the accepted response from the immediately preceding state, while
    exact hand membership can safely lift a borderline support glyph only to
    the engine's normal threshold.
    """
    completed = copy.deepcopy(options)
    pending_codes = list((pending_self_claim or {}).get("codes") or [])
    if (
        (pending_self_claim or {}).get("action") != "chi"
        or len(pending_codes) != 3
        or any(
            not isinstance(code, str) or code in {"", "?"}
            for code in pending_codes
        )
    ):
        return completed, None

    offered_code = pending_codes[0]
    recovered = False
    for option in completed:
        tiles = option.get("tiles") or []
        if len(tiles) != 3:
            continue
        offered = tiles[0]
        visual_code = offered.get("code")
        visual_confidence = float(offered.get("confidence", 0.0))
        if (
            visual_code not in {None, "", "?", offered_code}
            and visual_confidence >= 0.75
        ):
            option["pending_claim_conflict"] = {
                "visual_code": visual_code,
                "visual_confidence": visual_confidence,
                "pending_code": offered_code,
            }
            continue
        offered.update({
            "code": offered_code,
            "confidence": 1.0,
            "confidence_source": "pending_self_claim",
            "visual_code": visual_code,
            "visual_confidence": visual_confidence,
        })

        available = Counter(code for code in hand_codes if code != "?")
        for support in tiles[1:]:
            code = support.get("code")
            confidence = float(support.get("confidence", 0.0))
            if (
                not isinstance(code, str)
                or code in {"", "?"}
                or confidence < 0.60
            ):
                continue
            alternate = (
                ("U" if code.startswith("L") else "L") + code[1:]
                if code[:1] in {"L", "U"} and len(code) > 1
                else None
            )
            proven_code = (
                code if available[code] > 0
                else alternate
                if alternate and available[alternate] > 0
                else None
            )
            if proven_code is None:
                continue
            available[proven_code] -= 1
            if confidence < MIN_STRATEGY_TILE_CONFIDENCE:
                support.update({
                    "confidence": MIN_STRATEGY_TILE_CONFIDENCE,
                    "confidence_source": "verified_hand_membership",
                    "visual_confidence": confidence,
                    "verified_hand_code": proven_code,
                })
        recovered = True

    # A selector can obscure one or both support glyphs. Match every visible
    # option against the complete legal support-pair set from the verified
    # hand. We only fill the glyphs when the best one-to-one assignment is
    # unique and has at least one supporting visual observation.
    legal_pairs = []
    try:
        claim = evaluate_chi_claim(hand_codes, offered_code)
    except (TypeError, ValueError):
        claim = {}
    for evaluation in claim.get("option_evaluations") or []:
        pair = tuple(evaluation.get("support_tiles") or [])
        if len(pair) == 2 and pair not in legal_pairs:
            legal_pairs.append(pair)

    def option_pair_match(
        option: dict[str, Any],
        pair: tuple[str, str],
    ) -> tuple[int, tuple[str, str]] | None:
        supports = (option.get("tiles") or [])[1:]
        if len(supports) != 2:
            return None
        best = None
        for order_index, ordered_pair in enumerate((pair, (pair[1], pair[0]))):
            # Selector supports are rendered in canonical tile order. Keep the
            # reverse order as OCR tolerance, but do not let an occluded glyph
            # erase this deterministic layout evidence when visual scores tie.
            score = -order_index
            valid = True
            for observed, candidate in zip(supports, ordered_pair):
                code = _normalize_tile_code(observed.get("code"))
                confidence = float(observed.get("confidence", 0.0))
                if code is None or confidence < 0.60:
                    continue
                if code == candidate:
                    score += 4
                elif code[1:] == candidate[1:]:
                    score += 2
                elif confidence >= 0.75:
                    valid = False
                    break
            if valid and (best is None or score > best[0]):
                best = (score, ordered_pair)
        return best

    assignments = []
    if completed and len(legal_pairs) >= len(completed):
        for assigned_pairs in permutations(legal_pairs, len(completed)):
            score = 0
            oriented_pairs = []
            for option, pair in zip(completed, assigned_pairs):
                match = option_pair_match(option, pair)
                if match is None:
                    break
                score += match[0]
                oriented_pairs.append(match[1])
            else:
                assignments.append((score, assigned_pairs, oriented_pairs))
    if assignments:
        best_score = max(item[0] for item in assignments)
        best_assignments = [
            item for item in assignments if item[0] == best_score
        ]
        unique_mappings = {
            tuple(tuple(sorted(pair)) for pair in item[1])
            for item in best_assignments
        }
        if best_score > 0 and len(unique_mappings) == 1:
            _, assigned_pairs, oriented_pairs = best_assignments[0]
            for option, pair, oriented_pair in zip(
                completed, assigned_pairs, oriented_pairs,
            ):
                for support, inferred_code in zip(
                    (option.get("tiles") or [])[1:], oriented_pair,
                ):
                    visual_code = support.get("code")
                    visual_confidence = float(
                        support.get("confidence", 0.0),
                    )
                    support.update({
                        "code": inferred_code,
                        "confidence": 1.0,
                        "confidence_source": "unique_legal_option_assignment",
                        "visual_code": visual_code,
                        "visual_confidence": visual_confidence,
                    })
                option["legal_assignment_inference"] = {
                    "offered_code": offered_code,
                    "support_tiles": list(pair),
                    "assignment_score": best_score,
                }
            recovered = True
    return (
        completed,
        "pending_self_claim" if recovered else None,
    )


def _recommend_action(
    snapshot: dict[str, Any],
    image,
    multiview: dict[str, Any],
    target: str,
    offered_code: str | None,
    *,
    include_full_strategy: bool = False,
    full_strategy_simulations: int = LIVE_STRATEGY_SIMULATIONS,
    pending_self_claim: dict[str, Any] | None = None,
    ledger_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    actions = snapshot["actions"]
    if actions.get("android_home"):
        return {
            "status": "recommendation",
            "action": "launch_game",
            "reason": "the game closed to the cloud-phone launcher",
        }
    if actions.get("room_released"):
        return {
            "status": "terminal",
            "action": None,
            "reason": "room ended",
        }
    if actions.get("final_score"):
        return {
            "status": "recommendation",
            "action": "final_back",
            "reason": "the completed room score is visible; return to lobby",
        }
    if actions.get("center_popup_confirm"):
        return {
            "status": "recommendation",
            "action": "confirm",
            "reason": "a recoverable center notice is blocking the table",
        }
    if actions.get("baojing_confirm"):
        return {
            "status": "recommendation",
            "action": "confirm_baojing",
            "reason": "four exposed melds opened the 五福报警 confirmation",
        }
    if actions.get("player_info_popup"):
        return {
            "status": "recommendation",
            "action": "close_player_info",
            "reason": "player information is covering the table",
        }
    if actions.get("beans_popup"):
        return {
            "status": "recommendation",
            "action": "close_beans",
            "reason": "the beans notice is covering the table",
        }
    if actions.get("welfare_popup"):
        return {
            "status": "recommendation",
            "action": "close_welfare",
            "reason": "the welfare dialog is covering the table",
        }
    if actions.get("permission_dialog"):
        return {
            "status": "recommendation",
            "action": "deny_permission",
            "reason": "dismiss the optional Android permission request",
        }
    if actions.get("room_not_found_popup"):
        return {
            "status": "recommendation",
            "action": "confirm_room_error",
            "reason": "dismiss the friend-room lookup failure",
        }
    if actions.get("permission_guidance"):
        return {
            "status": "recommendation",
            "action": "confirm_permission_guidance",
            "reason": "open app settings to clear the permission guidance",
        }
    if actions.get("announcement_popup"):
        return {
            "status": "recommendation",
            "action": "close_announcement",
            "reason": "close the game hall announcement",
        }
    if actions.get("promotion_popup"):
        return {
            "status": "recommendation",
            "action": "close_promotion",
            "reason": "close the optional game hall promotion",
        }
    if (
        actions.get("system_settings")
        and not actions.get("pregame_room")
    ):
        return {
            "status": "recommendation",
            "action": "back",
            "reason": "return to the game after the system settings detour",
        }
    if actions.get("bi_choice_popup"):
        self_layout = snapshot.get("meld_pile_layouts", {}).get("self", {})
        meld_types = [
            column.get("type_hint")
            for column in self_layout.get("columns", [])
            if column.get("type_hint")
        ]
        choice = evaluate_bi_choice_options(
            _reader_hand(snapshot)["codes"],
            (snapshot.get("bi_choice") or {}).get("options", []),
            meld_types,
            (pending_self_claim or {}).get("codes") or [],
            (ledger_snapshot or {}).get("public_counts") or {},
            popup_visible=True,
        )
        return {
            "status": choice.get("status", "needs_review"),
            "action": "choose_bi_option" if choice.get("point") else None,
            "code": choice.get("offered_tile"),
            "point": choice.get("point"),
            "option_index": choice.get("selected_index"),
            "support_tiles": choice.get("support_tiles", []),
            "bi_choice_decision": choice,
            "reason": (
                "select the required bi group with the best shanten and draw capacity"
                if choice.get("point") else choice.get("reason")
            ),
        }
    if (
        actions.get("chi_choice_popup")
        and (pending_self_claim or {}).get("bi_choice_seen")
    ):
        return {
            "status": "needs_review",
            "action": None,
            "reason": (
                "the mandatory bi selector was already observed for this "
                "claim; ignore a transient lower chi-selector frame"
            ),
            "choice_lifecycle_guard": "bi_seen_lower_selector_suppressed",
        }
    if actions.get("chi_choice_popup"):
        self_layout = snapshot.get("meld_pile_layouts", {}).get("self", {})
        meld_types = [
            column.get("type_hint")
            for column in self_layout.get("columns", [])
            if column.get("type_hint")
        ]
        reader_codes = _reader_hand(snapshot)["codes"]
        ledger_hand = (ledger_snapshot or {}).get("self_hand") or {}
        ledger_health = (ledger_snapshot or {}).get("health") or {}
        choice_hand_codes = reader_codes
        choice_hand_source = "visual_hand"
        if (
            (ledger_snapshot or {}).get("phase") == "active"
            and ledger_hand.get("confirmed")
            and ledger_health.get("strategy_safe")
            and ledger_hand.get("codes")
        ):
            choice_hand_codes = list(ledger_hand["codes"])
            choice_hand_source = "round_ledger"
        options, offered_tile_source = _complete_pending_chi_options(
            (snapshot.get("chi_choice") or {}).get("options", []),
            pending_self_claim,
            choice_hand_codes,
        )
        choice = evaluate_chi_choice_options(
            choice_hand_codes,
            options,
            meld_types,
            (),
            (ledger_snapshot or {}).get("public_counts") or {},
        )
        return {
            "status": choice.get("status", "needs_review"),
            "action": "choose_chi_option" if choice.get("point") else None,
            "code": choice.get("offered_tile"),
            "point": choice.get("point"),
            "option_index": choice.get("selected_index"),
            "support_tiles": choice.get("support_tiles", []),
            "chi_choice_decision": choice,
            "choice_hand_source": choice_hand_source,
            "offered_tile_source": offered_tile_source,
            "reason": choice.get("reason"),
        }
    if actions.get("ready"):
        return {
            "status": "recommendation",
            "action": "ready",
            "reason": "the round-start ready control is visible",
        }
    if actions.get("confirm_button") or actions.get("round_reveal_confirm"):
        return {
            "status": "recommendation",
            "action": "confirm",
            "reason": "the round transition confirmation is visible",
        }
    if not actions.get("game_table"):
        return {
            "status": "not_actionable",
            "action": None,
            "reason": "target frame is not a verified game table",
        }
    if actions.get("submit_selected") and actions.get("discard_guide"):
        return {
            "status": "recommendation",
            "action": "submit",
            "reason": "a selected discard is waiting for confirmation",
        }
    if actions.get("discard_guide"):
        danger = set(
            multiview["viewers"][target].get("pao_danger_tiles", [])
        )
        reader_hand = _reader_hand(snapshot)
        decision = choose_strategy_discard_state(
            reader_hand,
            snapshot["meld_pile_layouts"],
            snapshot["discard_piles"],
            additional_pao_danger_codes=danger,
            ledger_public_counts=(
                (ledger_snapshot or {}).get("public_counts")
            ),
        )
        strict_quality = bool(
            (decision.get("hand_quality") or {}).get("strategy_ready")
        )
        if (
            decision.get("strategy_ready")
            and strict_quality
            and include_full_strategy
        ):
            fast_options = decision.get("ranked_options") or []
            threshold = float(
                (decision.get("hand_quality") or {}).get("threshold", 0.65)
            )
            safe_candidate_codes = list(dict.fromkeys(
                code
                for code, confidence in reader_hand["bottom"]
                if confidence >= threshold
            ))
            full_strategy = recommend_live_discard(
                snapshot,
                multiview["viewers"][target],
                simulations=full_strategy_simulations,
                visible_public_counts=(
                    (ledger_snapshot or {}).get("public_counts")
                ),
                candidate_codes=safe_candidate_codes,
            )
            full_code = full_strategy.get("best_code")
            fast_code = decision.get("code")
            full_candidates = [
                (index, confidence, position)
                for index, ((code, confidence), position) in enumerate(zip(
                    reader_hand["bottom"],
                    reader_hand["positions"]["bottom"],
                ))
                if code == full_code and confidence >= threshold
            ]
            if full_candidates:
                index, confidence, position = max(
                    full_candidates, key=lambda row: row[1],
                )
                point = (
                    int(position["x"] + position["w"] / 2),
                    int(position["y"] + position["h"] / 2),
                )
                recognition = position.get("recognition") or {}
                decision.update({
                    "code": full_code,
                    "point": point,
                    "confidence": round(float(confidence), 2),
                    "selected_tile_evidence": {
                        "position_key": position.get("position_key"),
                        "point": point,
                        "code": full_code,
                        "confidence": round(float(confidence), 4),
                        "best_code": recognition.get("best_code"),
                        "runner_up_code": recognition.get(
                            "runner_up_code"
                        ),
                        "runner_up_confidence": recognition.get(
                            "runner_up_confidence"
                        ),
                        "margin": recognition.get("margin"),
                        "ambiguous": bool(
                            recognition.get("ambiguous", False)
                        ),
                    },
                    "bottom_index": index,
                    "decision_mode": "strict_full_ev",
                    "reason": (
                        "strict hand passed; preserve minimum shanten, then "
                        "select the highest deterministic full-EV discard"
                    ),
                })
            if full_strategy.get("unavailable_reason") == "unverified_quad_turn":
                decision["reason"] = "跑提后共 16 张，保留基础建议，暂不估算胡牌收益"
            elif full_candidates and full_strategy.get("strategy_variant") == "rules_v1":
                selected = next(
                    (row for row in full_strategy["ranked_options"] if row["code"] == full_code),
                    {},
                )
                attack = selected.get("attack") or {}
                detail = (
                    f"可胡 {attack['live_wait_count']} 张"
                    if attack.get("live_wait_count")
                    else f"可改善牌形 {attack.get('improving_count', 0)} 张"
                )
                decision["reason"] = f"按公开牌和送跑风险选牌，{detail}"
            decision["strategy"] = {
                "selection_policy": (
                    "strict_shanten_guarded_full_ev"
                    if full_candidates
                    else "fast_stable_primary_full_ev_unavailable"
                ),
                "fast_code": fast_code,
                "full_code": full_code,
                "raw_full_code": full_strategy.get("raw_best_code"),
                "shanten_guard_applied": bool(
                    full_strategy.get("shanten_guard_applied")
                ),
                "disagrees": bool(full_code and full_code != fast_code),
                "candidate_evaluation": {
                    "mode": (
                        "expanded_for_dead_wait_or_run"
                        if full_strategy.get("frontier_expanded") else
                        "minimum_shanten_clickable_candidates"
                        if full_strategy.get("shanten_prefilter_applied")
                        else "all_clickable_candidates"
                    ),
                    "candidate_codes": safe_candidate_codes,
                    "candidate_count_before": len(fast_options),
                    "candidate_count_evaluated": (
                        full_strategy.get("candidate_count_evaluated")
                    ),
                },
                "full": full_strategy,
            }
        elif decision.get("strategy_ready"):
            decision["strategy"] = {
                "selection_policy": "fast_stable_primary",
                "fast_code": decision.get("code"),
                "full_ev_status": "deferred_to_audit",
            }
        return {
            "action": "discard" if decision.get("strategy_ready") else None,
            **decision,
        }
    if actions.get("hu_button"):
        return {
            "status": "recommendation",
            "action": "hu",
            "reason": "game client exposes a legal hu action",
        }
    if actions.get("action_bar"):
        visual_offered = snapshot.get("response_offered_tile") or {}
        raw_visual_code = visual_offered.get("code")
        audited_offered = _normalize_tile_code(offered_code)
        visual_code = _normalize_tile_code(raw_visual_code)
        visual_ambiguous = bool(
            visual_offered.get("visible")
            and visual_offered.get("ambiguous")
        )
        claim_controls = bool(
            actions.get("chi_button") or actions.get("peng_button")
        )
        rank_disagrees = bool(
            audited_offered
            and visual_code
            and audited_offered[1:] != visual_code[1:]
        )
        case_disagrees = bool(
            audited_offered
            and visual_code
            and audited_offered[1:] == visual_code[1:]
            and audited_offered != visual_code
        )
        if rank_disagrees:
            offered_code = visual_code
            offered_source = "response_overlay_rank_guard"
        elif case_disagrees:
            offered_code = None
            offered_source = "response_tile_case_conflict"
        elif visual_ambiguous:
            offered_code = None
            offered_source = "ambiguous_response_overlay"
        elif audited_offered is not None:
            offered_code = audited_offered
            offered_source = "audited_discard"
        else:
            offered_code = visual_code
            offered_source = (
                "response_overlay"
                if visual_code else "unresolved_response_overlay"
            )
        offered_resolution = {
            "code": offered_code,
            "source": offered_source,
            "audited_code": audited_offered,
            "visual_code": (
                visual_code
                or raw_visual_code
                or visual_offered.get("best_code")
            ),
            "visual_confidence": visual_offered.get("confidence"),
            "visual_disagrees": bool(
                audited_offered
                and visual_code
                and visual_code != audited_offered
            ),
        }
        if visual_ambiguous:
            offered_resolution["visual_ambiguous"] = True
            offered_resolution["visual_candidates"] = copy.deepcopy(
                visual_offered.get("candidates") or [],
            )
        if case_disagrees:
            offered_resolution["case_conflict"] = True
        reader_hand = _reader_hand(snapshot)
        response_hand_source = "current_frame"
        response_hand_proof = None
        ledger_hand, ledger_proof = ledger_verified_response_hand(
            snapshot, ledger_snapshot,
        )
        if ledger_hand is not None:
            reader_hand = ledger_hand
            response_hand_source = "round_ledger"
            response_hand_proof = ledger_proof
        self_layout = snapshot["meld_pile_layouts"]["self"]
        response_context = {
            "response_hand_source": response_hand_source,
            "response_hand_proof": response_hand_proof,
            "hand_codes": list(reader_hand["codes"]),
        }
        if claim_controls and offered_code is None:
            if visual_offered.get("visible"):
                return {
                    "status": "recommendation",
                    "action": "pass",
                    "confidence": "conservative_fallback",
                    "reason": (
                        "response tile is visible but unreadable; pass instead "
                        "of evaluating a claim with an unknown tile"
                    ),
                    "response_offered_tile": visual_offered,
                    "offered_tile_resolution": offered_resolution,
                    **response_context,
                }
            return {
                "status": "observing",
                "action": None,
                "reason": "wait for the current response tile animation to settle",
                "response_offered_tile": visual_offered,
                "offered_tile_resolution": offered_resolution,
                **response_context,
            }
        response_candidates = []
        response_signals = snapshot.get("strategy_signals") or {}
        response_danger = set(
            response_signals.get("pao_danger_tiles") or []
        )
        response_discard_counts = (
            response_signals.get("visible_discard_counts") or {}
        )
        response_public_counts = (
            (ledger_snapshot or {}).get("public_counts") or {}
        )
        response_context["response_input_contract"] = {
            "schema": "mayou.response-input.v1",
            "hand_codes": list(reader_hand["codes"]),
            "offered_code": offered_code,
            "meld_types": [
                column["type_hint"]
                for column in self_layout.get("columns", [])
            ],
            "visible_public_counts": copy.deepcopy(response_public_counts),
            "pao_danger_codes": sorted(response_danger),
            "visible_discard_counts": copy.deepcopy(
                response_discard_counts
            ),
        }
        if actions.get("peng_button"):
            response_candidates.append(
                (
                    "peng",
                    choose_peng_response_state(
                        reader_hand,
                        self_layout,
                        offered_code,
                        response_public_counts,
                        pao_danger_codes=response_danger,
                        visible_discard_counts=response_discard_counts,
                    ),
                )
            )
        if actions.get("chi_button"):
            response_candidates.append(
                (
                    "chi",
                    choose_chi_response_state(
                        reader_hand,
                        self_layout,
                        offered_code,
                        response_public_counts,
                        pao_danger_codes=response_danger,
                        visible_discard_counts=response_discard_counts,
                    ),
                )
            )
        needs_review = [
            decision for _action, decision in response_candidates
            if decision.get("status") == "needs_review"
        ]
        if needs_review:
            return {
                "status": "recommendation",
                "action": "pass",
                "confidence": "conservative_fallback",
                "reason": (
                    "response hand is incomplete or occluded; pass instead "
                    "of making an unproven claim"
                ),
                "response_candidates": response_candidates,
                "offered_tile_resolution": offered_resolution,
                **response_context,
            }
        for action, decision in response_candidates:
            if decision.get("take"):
                return {
                    "status": "recommendation",
                    "action": action,
                    "code": (
                        decision.get("offered_tile")
                        or decision.get("tile")
                    ),
                    "response_decision": decision,
                    "offered_tile_resolution": offered_resolution,
                    **response_context,
                }
        return {
            "status": "recommendation",
            "action": "pass",
            "reason": "no legal improving hu, peng, or chi was proven",
            "response_candidates": response_candidates,
            "offered_tile_resolution": offered_resolution,
            **response_context,
        }
    return {
        "status": "observing",
        "action": None,
        "reason": "verified table has no local action",
    }


def build_validation_state(
    frame_paths: dict[str, Path],
    *,
    target: str,
    offered_code: str | None = None,
    cross_view: bool = True,
    include_full_strategy: bool = False,
    full_strategy_simulations: int = LIVE_STRATEGY_SIMULATIONS,
    known_self_melds: dict[str, dict[str, Any]] | None = None,
    known_self_columns: dict[str, dict[str, Any]] | None = None,
    known_self_claims: dict[str, dict[str, Any]] | None = None,
    known_hand: dict[str, Any] | None = None,
    pending_self_claim: dict[str, Any] | None = None,
    source_mode: str | None = None,
    ledger_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    source_mode = source_mode or (
        "development_cross_view"
        if cross_view else "production_single_view"
    )
    if source_mode == "production_single_view":
        cross_view = False
    source_frame_paths = (
        dict(frame_paths)
        if cross_view else {target: Path(frame_paths[target])}
    )
    frame_snapshot = tempfile.TemporaryDirectory(
        prefix="mayou-validation-frames-",
    )
    frame_paths = _freeze_frame_paths(
        source_frame_paths,
        Path(frame_snapshot.name),
    )

    def read_snapshot(item: tuple[str, Path]) -> tuple[str, dict[str, Any]]:
        device, path = item
        return device, snapshot_frame(path, include_hand=device == target)

    analysis_paths = (
        frame_paths if cross_view else {target: frame_paths[target]}
    )
    with ThreadPoolExecutor(max_workers=len(analysis_paths)) as executor:
        snapshots = dict(executor.map(read_snapshot, analysis_paths.items()))
    apply_known_hand(snapshots[target], known_hand)
    apply_known_self_columns(snapshots[target], known_self_columns)
    apply_known_self_melds(snapshots[target], known_self_melds)
    apply_confirmed_self_claims(snapshots[target], known_self_claims)
    perception_done = time.perf_counter()
    multiview = fuse_multiview_snapshots(snapshots)
    fusion_done = time.perf_counter()
    image = cv2.imread(str(frame_paths[target]))
    if image is None:
        raise ValueError(f"Cannot read target frame: {frame_paths[target]}")
    decision = _recommend_action(
        snapshots[target],
        image,
        multiview,
        target,
        offered_code,
        include_full_strategy=include_full_strategy,
        full_strategy_simulations=full_strategy_simulations,
        pending_self_claim=pending_self_claim,
        ledger_snapshot=ledger_snapshot,
    )
    finished = time.perf_counter()
    data = {
        "schema": "mayou.validation-state.v1",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "target_device": target,
        "provenance": {
            "mode": source_mode,
            "target_device": target,
            "strategy_input_devices": (
                [target]
                if source_mode == "production_single_view"
                else list(analysis_paths)
            ),
            "audit_only_devices": (
                []
                if source_mode == "production_single_view"
                else [
                    device for device in analysis_paths
                    if device != target
                ]
            ),
            "strategy_eligible": (
                source_mode == "production_single_view"
                and list(analysis_paths) == [target]
            ),
        },
        "input": {
            "frames": {
                device: str(path)
                for device, path in source_frame_paths.items()
            },
            "frames_frozen": True,
            "offered_code": offered_code,
            "source_mode": source_mode,
        },
        "perception": _target_perception(snapshots[target]),
        "multiview": multiview,
        "decision": decision,
        "latency_ms": {
            "perception": round((perception_done - started) * 1000, 2),
            "fusion": round((fusion_done - perception_done) * 1000, 2),
            "strategy": round((finished - fusion_done) * 1000, 2),
            "total": round((finished - started) * 1000, 2),
        },
    }
    if not data["provenance"]["strategy_eligible"]:
        data["decision"]["audit_only"] = True
        data["decision"]["strategy_eligible"] = False
    frame_snapshot.cleanup()
    return data


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=DEVICE_ORDER, default="V1-5")
    parser.add_argument(
        "--frame", action="append", default=[], metavar="DEVICE=PATH",
    )
    parser.add_argument("--offered-code")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--full-strategy", action="store_true")
    parser.add_argument("--out")
    args = parser.parse_args()

    frame_paths = latest_frames()
    for item in args.frame:
        device, raw_path = item.split("=", 1)
        frame_paths[device] = Path(raw_path)
    missing = [device for device in DEVICE_ORDER if device not in frame_paths]
    if missing:
        parser.error("missing frames for: " + ", ".join(missing))

    data = build_validation_state(
        frame_paths,
        target=args.target,
        offered_code=args.offered_code,
        cross_view=not args.fast,
        include_full_strategy=args.full_strategy,
    )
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
