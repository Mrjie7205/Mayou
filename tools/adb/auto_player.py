#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ADB file-bridge auto player for controlled friend-room data collection.

This is intentionally conservative:
- Response actions are recognized and evaluated before an event-bound tap.
- Discards use the shared strategy policy and a controller-event guard.
- Unclear multi-choice windows stop for review instead of using fallback points.
- Periodically tap a harmless table point to reduce idle disconnects.

It writes .cmd files for tools/adb/controller.py instead of talking to adb directly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.engine.hand import Hand, Meld
from src.engine.components import is_jiao, is_jvhua
from src.engine.shanten import shanten
from src.engine.tiles import ALL_KINDS, DECK_COUNT_PER_KIND, Tile, parse, parse_many
from src.engine.win_check import can_win
from src.engine import action_policy as _action_policy
from src.recognize import hand_reader, strip_segment as ss
from src.recognize.perception import (
    TABLE_REGIONS,
    _discard_cells,
    detect_actions,
    detect_bi_choice_options,
    detect_chi_choice_options,
    detect_response_offered_tile,
    detect_discard_piles,
    detect_meld_pile_layouts,
    pile_strategy_signals,
)
from src.runtime_identity import (
    DEVICE_ACCOUNTS,
    PRODUCTION_STRATEGY_DEVICE,
)
from src.state.operation_mode import (
    actions_allowed as operation_actions_allowed,
    set_operation_mode,
)

RUNTIME = ROOT / "runtime"
FRAMES = RUNTIME / "frames"
COMMANDS = RUNTIME / "commands"
COLLECT = RUNTIME / "collections" / "auto_player"
LIVE_STATE = RUNTIME / "live_state.json"
ROOM_MANAGER_STATE = RUNTIME / "room_manager.json"
_LAST_COMMAND_SEQUENCE = 0

DEVICES = ("V1-4", "V1-5", "V1-6", "V1-7")
BASELINE_DEVICES = ("V1-4", "V1-6", "V1-7")
DEFAULT_DEVICE_STRATEGY_PROFILES = {
    device: _action_policy.BASELINE_STRATEGY_PROFILE
    for device in BASELINE_DEVICES
}

# The button overlays the right player avatar. Its lower-left green area stays
# inside the button but lands on empty table if a response disappears between
# capture and input dispatch.
PASS_POINT = (1145, 437)
CHI_POINT = (715, 431)
PENG_POINT = (860, 431)
HU_POINT = (1005, 431)
CONFIRM_POINT = (1185, 675)
POPUP_CONFIRM_POINT = (640, 445)
BAOJING_CONFIRM_POINT = (820, 440)
SUBMIT_SELECTED_POINT = (640, 616)
READY_POINT = (765, 610)
PERMISSION_DENY_POINT = (640, 578)
PERMISSION_GUIDANCE_CONFIRM_POINT = (640, 525)
ROOM_ERROR_CONFIRM_POINT = (640, 525)
ANNOUNCEMENT_CLOSE_POINT = (958, 108)
PROMOTION_CLOSE_POINT = (1220, 85)
VICTORY_BACK_POINT = (73, 50)
WELFARE_CLOSE_POINT = (954, 159)
PLAYER_INFO_CLOSE_POINT = (1183, 105)
BEANS_POPUP_CLOSE_POINT = (943, 164)
GAME_LAUNCH_POINT = (270, 530)
TABLE_KEEPALIVE_POINT = (640, 350)
DISCARD_TARGET = (640, 350)
BOTTOM_BAND = (620, 718)
HAND_X_FRAC = (0.14, 0.86)
ACTION_COOLDOWN = 1.25
SEMANTIC_ACTION_GUARD_SECONDS = 8.0
BASELINE_ACTION_RETRY_SECONDS = 10.0
# Every action is capped at one additional identical retry. Every retry needs
# a controller transport acknowledgement; discard adds stricter visual gates.
MAX_GUARDED_RETRIES_BY_ACTION = {"discard": 1}
MAX_TRACKED_EXECUTION_EVENTS = 1024
RESPONSE_EPISODE_CLEAR_SECONDS = 0.75
RESPONSE_EPISODE_CLEAR_FRAMES = 2
RESPONSE_EPISODE_MAX_SECONDS = 180.0
EVENT_STATE_REUSE_MIN_SECONDS = 30.0
MAX_EVENT_STATE_REUSES = 1
MIN_STRATEGY_TILE_CONFIDENCE = 0.65
MIN_PROFILE_SELECTED_REMAP_CONFIDENCE = 0.55
MIN_PROFILE_SELECTED_REMAP_MARGIN = 0.20


def discard_drag_target(point: tuple[int, int] | list[int]) -> tuple[int, int]:
    """Drag a hand tile vertically above its slot into the discard zone."""
    return int(point[0]), DISCARD_TARGET[1]
MIN_DEGRADED_TILE_CONFIDENCE = 0.35
MIN_BASELINE_PARTIAL_TILE_CONFIDENCE = 0.75
MIN_BASELINE_DUPLICATE_TOP_CONFIDENCE = 0.60
MAX_BASELINE_CLAIM_TOP_CASE_SCORE_GAP = 0.02
MIN_BASELINE_CLAIM_TING_BADGE_RATIO = 0.30
MIN_BASELINE_CLAIM_TING_MASKED_CONFIDENCE = 0.78
MIN_BASELINE_CLAIM_TING_MASKED_MARGIN = 0.08
MIN_BASELINE_CLAIM_TING_TEMPORAL_CONFIDENCE = 0.70
MIN_BASELINE_CLAIM_TING_TEMPORAL_MARGIN = 0.04
RECENT_CLAIM_TING_TEMPORAL_MIN_FRAMES = 3
MIN_BASELINE_MULTI_TING_RAW_CONFIDENCE = 0.55
MAX_BASELINE_MULTI_TING_STACK_OFFSET = 4.0
MIN_BASELINE_CLAIM_POINTER_CONFIDENCE = 0.50
MIN_BASELINE_CLAIM_POINTER_MARGIN = 0.20
MIN_BASELINE_CLAIM_POINTER_RATIO = 0.07
MIN_BASELINE_CLAIM_TOP_POINTER_RATIO = 0.05
MIN_BASELINE_CLAIM_TOP_POINTER_SELECTED_CONFIDENCE = 0.90
MIN_BASELINE_CLAIM_TOP_POINTER_SELECTED_MARGIN = 0.30
MIN_BASELINE_CLAIM_RECEIPT_SELECTED_CONFIDENCE = 0.62
MIN_BASELINE_CLAIM_RECEIPT_SELECTED_MARGIN = 0.20
MAX_BASELINE_PARTIAL_UNKNOWNS = 2
RECENT_CLAIM_HYPOTHESIS_MIN_FRAMES = 12
RECENT_CLAIM_HYPOTHESIS_MIN_POINTER_RATIO = 0.035
RECENT_CLAIM_HYPOTHESIS_MIN_REDNESS = 0.20
RECENT_CLAIM_RED_CODES = ("L2", "U2", "L7", "U7", "L10", "U10")
COMPACT_CHI_RECEIPT_CONFIRMATION_FRAMES = 5
COMPACT_CHI_RECEIPT_MIN_VISUAL_CONFIDENCE = 0.40
COMPACT_CHI_RECEIPT_MIN_VISUAL_MARGIN = 0.08
COMPACT_CHI_MULTI_TING_MIN_BADGE_RATIO = 0.40
COMPACT_CHI_MULTI_TING_MAX_POINTER_RATIO = 0.06
COMPACT_CHI_MULTI_TING_MIN_SUPPORT_CONFIDENCE = 0.20
COMPACT_CHI_MULTI_TING_MIN_BOTTOM_SPAN = 150
COMPACT_CHI_MULTI_TING_MAX_BOTTOM_SPAN = 175
COMPACT_CHI_MULTI_TING_MAX_SLOT_GAP = 3
COMPACT_CHI_ALL_UNKNOWN_MIN_TARGET_CONFIDENCE = 0.80
COMPACT_CHI_ALL_UNKNOWN_MIN_TARGET_MARGIN = 0.04
COMPACT_CHI_ALL_UNKNOWN_MAX_TARGET_POINTER_RATIO = 0.02
COMPACT_CHI_ALL_UNKNOWN_MAX_TARGET_BADGE_RATIO = 0.10
COMPACT_CHI_ALL_UNKNOWN_MIN_SUPPORT_CONFIDENCE = 0.20
COMPACT_CHI_ALL_UNKNOWN_MIN_BOTTOM_SPAN = 230
COMPACT_CHI_ALL_UNKNOWN_MAX_BOTTOM_SPAN = 270
COMPACT_CHI_ALL_UNKNOWN_MAX_SLOT_GAP = 3
COMPACT_CHI_ALL_UNKNOWN_MIN_CELL_WIDTH = 45
BASELINE_OPENING_GUIDE_MIN_FRAMES = 12
BASELINE_OPENING_GUIDE_MIN_POSITION_HITS = 6
BASELINE_OPENING_GUIDE_MIN_POSITION_CONFIDENCE = 0.62
BASELINE_OPENING_GUIDE_MIN_POINTER_RATIO = 0.07
BASELINE_OPENING_GUIDE_MIN_SECONDARY_POINTER_RATIO = 0.035
BASELINE_OPENING_GUIDE_MAX_UNRESOLVED = 2
BASELINE_OPENING_GUIDE_DETACHED_MIN_CENTER_X = 840.0
BASELINE_OPENING_GUIDE_TOP_HUD_MAX_NEUTRAL_LIGHT = 0.40
BASELINE_OPENING_GUIDE_TOP_HUD_MAX_TILE_CONFIDENCE = 0.55
BASELINE_OPENING_GUIDE_SAME_STACK_REFERENCE_DIR = (
    ROOT
    / "assets"
    / "templates"
    / "redfinger"
    / "opening_guide_same_stack"
)
BASELINE_OPENING_GUIDE_SAME_STACK_MIN_REFERENCE_CONFIDENCE = 0.90
BASELINE_OPENING_GUIDE_SAME_STACK_MAX_X_DELTA = 3.0
STRUCTURAL_DRAW_WEIGHT = 0.05
RECENT_CLAIM_FLOOR_SECONDS = 120.0
RECENT_CLAIM_MAX_EVENT_GAP = 4
RECENT_DISCARD_RECEIPT_SECONDS = 180.0
RECENT_DISCARD_RECEIPT_MAX_EVENT_GAP = 4
PAO_UPGRADE_MIN_CODE_CONFIDENCE = 0.35
PAO_UPGRADE_MIN_CODE_MARGIN = 0.05
PAO_UPGRADE_MIN_X_OVERLAP = 10
PAO_UPGRADE_MIN_Y_OVERLAP = 60
VALID_PRECLAIM_MELD_COUNTS = {0, 3, 4, 6, 7, 8, 9, 10, 11}

RESPONSE_ACTIONS = {"hu", "peng", "chi", "pass"}
CLAIM_ACTIONS = {"peng", "chi"}
EVENT_STATE_REUSE_ACTIONS = {"discard"}
RECOGNITION_ACTIONS = {
    *RESPONSE_ACTIONS,
    "discard",
    "chi_choice",
    "bi_choice",
}
RETRYABLE_EXECUTION_ACTIONS = {
    *RESPONSE_ACTIONS,
    "discard",
    "chi_choice",
    "bi_choice",
}
TRANSPORT_RECEIPT_REQUIRED_ACTIONS = frozenset(
    RETRYABLE_EXECUTION_ACTIONS
)
ACTION_VISIBILITY_FLAGS = {
    "hu": "hu_button",
    "peng": "peng_button",
    "chi": "chi_button",
    "pass": "pass_button",
    "discard": "discard_guide",
    "chi_choice": "chi_choice_popup",
    "bi_choice": "bi_choice_popup",
}
ACTION_POINTS = {
    "hu": HU_POINT,
    "peng": PENG_POINT,
    "chi": CHI_POINT,
    "pass": PASS_POINT,
}


@dataclass
class Detection:
    device: str
    frame: Path
    has_system_settings: bool
    has_permission: bool
    has_final_score: bool
    has_welfare_popup: bool
    has_player_info_popup: bool
    has_popup_confirm: bool
    has_submit_selected: bool
    has_confirm: bool
    has_ready: bool
    has_hu: bool
    has_pass: bool
    can_discard: bool
    discard_point: tuple[int, int] | None
    discard_decision: dict | None
    has_round_reveal_confirm: bool = False
    state_signature: str = ""
    discard_turn_signature: str = ""
    has_peng: bool = False
    peng_decision: dict | None = None
    has_chi: bool = False
    chi_decision: dict | None = None
    has_beans_popup: bool = False
    is_game_table: bool = False
    stop_reason: str | None = None
    has_chi_choice: bool = False
    chi_choice_decision: dict | None = None
    has_bi_choice: bool = False
    bi_choice_decision: dict | None = None
    action_event_id: int | None = None
    controller_epoch: str | None = None
    response_context_signature: str = ""
    response_progress_signature: str = ""


def execution_action_family(action: str) -> str:
    if action in RESPONSE_ACTIONS:
        return "response"
    if action in {"chi_choice", "bi_choice"}:
        return action
    return action


def execution_event_key(
    device: str,
    event_id: int | None,
    action: str,
    *,
    controller_epoch: str | None = None,
) -> tuple[str, str, int, str] | None:
    if (
        not isinstance(event_id, int)
        or isinstance(event_id, bool)
        or event_id < 0
    ):
        return None
    epoch = (
        controller_epoch
        if isinstance(controller_epoch, str) and controller_epoch
        else "legacy"
    )
    return device, epoch, event_id, execution_action_family(action)


def strict_claim_hand_receipt(hand: dict) -> dict | None:
    """Capture an ordered, strict hand snapshot before a claim is queued."""
    rows: dict[str, list[dict]] = {}
    for row_name in ("top", "bottom"):
        tiles = list(hand.get(row_name) or [])
        positions = list((hand.get("positions") or {}).get(row_name) or [])
        if len(tiles) != len(positions):
            return None
        rows[row_name] = []
        for (code, confidence), position in zip(
            tiles, positions, strict=True,
        ):
            try:
                parsed = parse(str(code)).code
                numeric_confidence = float(confidence)
                bbox = {
                    key: int(position[key]) for key in ("x", "y", "w", "h")
                }
            except (KeyError, TypeError, ValueError):
                return None
            if (
                parsed != code
                or numeric_confidence < MIN_STRATEGY_TILE_CONFIDENCE
                or bbox["x"] < 0
                or bbox["y"] < 0
                or bbox["w"] <= 0
                or bbox["h"] <= 0
            ):
                return None
            rows[row_name].append({
                "code": code,
                "confidence": round(numeric_confidence, 4),
                "bbox": bbox,
                "position_key": position.get("position_key"),
            })
    codes = [
        tile["code"]
        for row_name in ("top", "bottom")
        for tile in rows[row_name]
    ]
    if len(codes) != int(hand.get("detected_count") or -1):
        return None
    return {
        "schema": "mayou.strict-claim-hand-receipt.v1",
        "rows": rows,
        "codes": codes,
        "strategy_threshold": MIN_STRATEGY_TILE_CONFIDENCE,
    }


def _record_claim_hand_receipt(
    record: dict,
    decision: dict,
) -> tuple[dict | None, str | None]:
    embedded = decision.get("strict_claim_hand_receipt")
    sample_value = record.get("sample_frame")
    if not isinstance(sample_value, str) or not sample_value:
        return None, None
    sample = Path(sample_value)
    if not sample.is_absolute():
        sample = ROOT / sample
    img = cv2.imread(str(sample))
    if img is None:
        return None, None
    hand = hand_reader.read_hand_image(
        img,
        hand_reader.load_templates(),
        action_bar=True,
    )
    receipt = strict_claim_hand_receipt(hand)
    if receipt is None:
        return None, None
    if receipt["codes"] != list(decision.get("trusted_hand_codes") or []):
        return None, None
    if (
        isinstance(embedded, dict)
        and list(embedded.get("codes") or []) != receipt["codes"]
    ):
        return None, None
    receipt = {
        **receipt,
        "sample_frame": str(sample),
        "sample_sha256": hashlib.sha256(sample.read_bytes()).hexdigest(),
    }
    return receipt, (
        "embedded_sample_verified"
        if isinstance(embedded, dict)
        else "sample_frame_backfill"
    )


def compact_chi_transaction_receipt(
    previous_codes: list[str],
    support_tiles: list[str],
    planned_discard: str | None,
    hand_receipt: dict | None,
) -> dict | None:
    """Prove the exact ordered three-tile hand left by a fourth chi."""
    if (
        not isinstance(hand_receipt, dict)
        or hand_receipt.get("schema")
        != "mayou.strict-claim-hand-receipt.v1"
        or len(previous_codes) != 5
        or len(support_tiles) != 2
        or not isinstance(planned_discard, str)
    ):
        return None
    try:
        parsed_previous = [parse(str(code)).code for code in previous_codes]
        parsed_support = [parse(str(code)).code for code in support_tiles]
        parsed_planned = parse(planned_discard).code
    except (TypeError, ValueError):
        return None
    if (
        parsed_previous != previous_codes
        or parsed_support != support_tiles
        or parsed_planned != planned_discard
    ):
        return None

    receipt_rows = hand_receipt.get("rows") or {}
    cells: list[tuple[str, int, dict]] = []
    for row_name in ("top", "bottom"):
        row = list(receipt_rows.get(row_name) or [])
        for index, tile in enumerate(row):
            bbox = tile.get("bbox") if isinstance(tile, dict) else None
            try:
                code = parse(str(tile.get("code"))).code
                confidence = float(tile.get("confidence"))
                normalized_bbox = {
                    key: int(bbox[key]) for key in ("x", "y", "w", "h")
                }
            except (AttributeError, KeyError, TypeError, ValueError):
                return None
            if (
                code != tile.get("code")
                or confidence < MIN_STRATEGY_TILE_CONFIDENCE
                or normalized_bbox["x"] < 0
                or normalized_bbox["y"] < 0
                or normalized_bbox["w"] <= 0
                or normalized_bbox["h"] <= 0
            ):
                return None
            cells.append((row_name, index, {
                **tile,
                "code": code,
                "confidence": confidence,
                "bbox": normalized_bbox,
            }))
    if [tile["code"] for _row, _index, tile in cells] != previous_codes:
        return None

    support_counts = Counter(support_tiles)
    variants: list[dict] = []
    for removed in combinations(range(len(cells)), 2):
        if Counter(cells[index][2]["code"] for index in removed) != support_counts:
            continue
        rows = {"top": [], "bottom": []}
        for index, (row_name, _row_index, tile) in enumerate(cells):
            if index not in removed:
                rows[row_name].append(dict(tile))
        expected_codes = [
            tile["code"]
            for row_name in ("top", "bottom")
            for tile in rows[row_name]
        ]
        target_locations = [
            (row_name, index, tile)
            for row_name in ("top", "bottom")
            for index, tile in enumerate(rows[row_name])
            if tile["code"] == planned_discard
        ]
        if len(target_locations) != 1:
            continue
        target_row, target_index, target_tile = target_locations[0]
        # The planned discard must remain physically clickable.  When the
        # same code existed in a raised and a bottom cell before the fourth
        # chi, discard intent plus the bottom-only action contract eliminates
        # the otherwise irrelevant physical-copy ambiguity.
        if target_row != "bottom":
            continue
        variants.append({
            "rows": rows,
            "expected_codes": expected_codes,
            "target_row": target_row,
            "target_index": target_index,
            "target_tile": target_tile,
        })
    if not variants:
        return None
    signatures = {
        (
            tuple(tile["code"] for tile in variant["rows"]["top"]),
            tuple(tile["code"] for tile in variant["rows"]["bottom"]),
            variant["target_row"],
            variant["target_index"],
        )
        for variant in variants
    }
    if len(signatures) != 1:
        return None
    selected = variants[0]
    expected_codes = selected["expected_codes"]
    if (
        len(expected_codes) != 3
        or Counter(previous_codes) - support_counts != Counter(expected_codes)
        or selected["target_row"] != "bottom"
    ):
        return None
    return {
        "schema": "mayou.compact-chi-transaction-receipt.v1",
        "previous_codes": list(previous_codes),
        "consumed_codes": list(support_tiles),
        "expected_codes": expected_codes,
        "expected_rows": {
            row_name: [tile["code"] for tile in selected["rows"][row_name]]
            for row_name in ("top", "bottom")
        },
        "planned_discard": planned_discard,
        "target_row": selected["target_row"],
        "target_index": selected["target_index"],
        "source_target_confidence": round(
            min(
                float(variant["target_tile"]["confidence"])
                for variant in variants
            ),
            4,
        ),
        "support_removal_variants": len(variants),
        "ordered_result_invariant": True,
    }


@dataclass
class BaselineExecutionJournal:
    trace_path: Path
    metrics_path: Path
    executed_events: set[tuple[str, str, int, str]] = field(
        default_factory=set,
    )
    executed_event_states: dict[
        tuple[str, str, int, str], set[str]
    ] = field(default_factory=dict)
    executed_event_last_at: dict[
        tuple[str, str, int, str], float
    ] = field(default_factory=dict)
    executed_event_actions: dict[
        tuple[str, str, int, str], set[str]
    ] = field(default_factory=dict)
    executed_event_commands: dict[
        tuple[str, str, int, str], set[str]
    ] = field(default_factory=dict)
    retried_event_commands: set[
        tuple[tuple[str, str, int, str], str]
    ] = field(default_factory=set)
    retried_event_command_counts: dict[
        tuple[tuple[str, str, int, str], str], int
    ] = field(default_factory=dict)
    recent_action_states: dict[tuple[str, str], float] = field(
        default_factory=dict,
    )
    reviewed_events: set[tuple[str, int, str, str]] = field(
        default_factory=set,
    )
    recent_claim_floors: dict[str, dict] = field(default_factory=dict)
    recent_discard_receipts: dict[str, dict] = field(default_factory=dict)
    # Only the latest unconfirmed action is useful for one device. Keeping
    # historical transactions here made every observation and metrics flush
    # grow with the lifetime of the process.
    pending_actions: dict[str, dict] = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    last_flush_at: float = 0.0

    @staticmethod
    def _claim_floor_from_record(record: dict) -> dict | None:
        if record.get("action") not in CLAIM_ACTIONS:
            return None
        decision = record.get("decision")
        quality = (
            decision.get("hand_quality")
            if isinstance(decision, dict)
            else None
        )
        prior_meld_count = (
            quality.get("meld_tile_count")
            if isinstance(quality, dict)
            else None
        )
        event_id = record.get("controller_event_id")
        executed_at = record.get("executed_at_epoch")
        if (
            not isinstance(prior_meld_count, int)
            or isinstance(prior_meld_count, bool)
            or prior_meld_count not in VALID_PRECLAIM_MELD_COUNTS
            or not isinstance(event_id, int)
            or isinstance(event_id, bool)
            or event_id < 0
            or not isinstance(executed_at, (int, float))
        ):
            return None
        group_floor = prior_meld_count // 3 + 1
        meld_tile_floor = prior_meld_count + 3
        if group_floor > 4 or meld_tile_floor > 14:
            return None
        epoch = record.get("controller_epoch")
        trusted_codes = (
            list(decision.get("trusted_hand_codes") or [])
            if isinstance(decision, dict)
            else []
        )
        pre_claim_hand_is_exact = bool(
            isinstance(quality, dict)
            and quality.get("strategy_ready") is True
            and int(quality.get("unknown_count") or 0) == 0
            and isinstance(quality.get("closed_tile_count"), int)
            and not isinstance(quality.get("closed_tile_count"), bool)
            and int(quality["closed_tile_count"]) == len(trusted_codes)
            and not bool(quality.get("count_is_lower_bound", False))
            and bool(trusted_codes)
        )
        support_tiles = (
            list(decision.get("support_tiles") or [])
            if isinstance(decision, dict)
            else []
        )
        claim_code = record.get("code")
        if (
            record.get("action") == "peng"
            and not support_tiles
            and isinstance(claim_code, str)
            and claim_code
            and claim_code != "?"
        ):
            support_tiles = [claim_code, claim_code]
        hand_receipt, receipt_source = (
            _record_claim_hand_receipt(
                record,
                decision if isinstance(decision, dict) else {},
            )
            if (
                record.get("action") in CLAIM_ACTIONS
                and pre_claim_hand_is_exact
            )
            else (None, None)
        )
        compact_receipt = (
            compact_chi_transaction_receipt(
                trusted_codes,
                support_tiles,
                decision.get("post_claim_discard"),
                hand_receipt,
            )
            if (
                record.get("action") == "chi"
                and prior_meld_count == 9
                and isinstance(decision, dict)
            )
            else None
        )
        floor = {
            "claim_action": record["action"],
            "claim_event_id": event_id,
            "controller_epoch": (
                epoch if isinstance(epoch, str) and epoch else "legacy"
            ),
            "executed_at_epoch": float(executed_at),
            "prior_meld_tile_count": prior_meld_count,
            "meld_tile_floor": meld_tile_floor,
            "group_floor": group_floor,
            "claim_code": claim_code,
            "claim_support_tiles": support_tiles,
            "pre_claim_hand_codes": trusted_codes,
            "pre_claim_hand_is_exact": pre_claim_hand_is_exact,
            "planned_post_claim_discard": (
                decision.get("post_claim_discard")
                if isinstance(decision, dict)
                else None
            ),
            "strict_claim_hand_receipt": hand_receipt,
            "strict_claim_hand_receipt_source": receipt_source,
            "compact_chi_transaction": compact_receipt,
            "_hypothesis_invariant_memory": {},
            "_compact_chi_receipt_memory": {},
            "_multiset_ting_memory": {},
        }
        return floor

    def _update_recent_claim_from_record(
        self,
        record: dict,
        *,
        now: float,
    ) -> None:
        device = str(record.get("device") or "")
        if not device:
            return
        action = str(record.get("action") or "")
        if action == "discard":
            self.recent_claim_floors.pop(device, None)
            receipt = self._strict_discard_receipt_from_record(record)
            if receipt is None:
                self.recent_discard_receipts.pop(device, None)
            else:
                self.recent_discard_receipts[device] = receipt
            return
        self.recent_discard_receipts.pop(device, None)
        if action == "chi_choice":
            pending = self.recent_claim_floors.get(device)
            decision = record.get("decision")
            event_id = record.get("controller_event_id")
            epoch = record.get("controller_epoch") or "legacy"
            support_tiles = (
                list(decision.get("support_tiles") or [])
                if isinstance(decision, dict)
                else []
            )
            offered_tile = (
                decision.get("offered_tile")
                if isinstance(decision, dict)
                else None
            )
            if (
                pending is not None
                and pending.get("claim_action") == "chi"
                and epoch == pending["controller_epoch"]
                and isinstance(event_id, int)
                and not isinstance(event_id, bool)
                and 0
                < event_id - pending["claim_event_id"]
                <= RECENT_CLAIM_MAX_EVENT_GAP
                and len(support_tiles) == 2
                and all(
                    isinstance(code, str) and code and code != "?"
                    for code in support_tiles
                )
            ):
                pending["claim_support_tiles"] = support_tiles
                if (
                    isinstance(offered_tile, str)
                    and offered_tile
                    and offered_tile != "?"
                ):
                    pending["claim_code"] = offered_tile
                pending["selected_choice_event_id"] = event_id
                pending["selected_choice_index"] = decision.get(
                    "selected_index",
                )
                pending["compact_chi_transaction"] = (
                    compact_chi_transaction_receipt(
                        list(pending.get("pre_claim_hand_codes") or []),
                        support_tiles,
                        pending.get("planned_post_claim_discard"),
                        pending.get("strict_claim_hand_receipt"),
                    )
                    if pending.get("prior_meld_tile_count") == 9
                    else None
                )
                pending["_compact_chi_receipt_memory"] = {}
            return
        if action == "bi_choice":
            pending = self.recent_claim_floors.get(device)
            decision = record.get("decision")
            event_id = record.get("controller_event_id")
            epoch = record.get("controller_epoch") or "legacy"
            selected_choice_event_id = (
                pending.get("selected_choice_event_id")
                if isinstance(pending, dict)
                else None
            )
            primary_support = (
                list(pending.get("claim_support_tiles") or [])
                if isinstance(pending, dict)
                else []
            )
            bi_support = (
                list(
                    decision.get("support_tiles")
                    or decision.get("resolved_hand_support_tiles")
                    or []
                )
                if isinstance(decision, dict)
                else []
            )
            prior_claim = (
                decision.get("prior_claim")
                if isinstance(decision, dict)
                else None
            )
            claim_code = (
                pending.get("claim_code")
                if isinstance(pending, dict)
                else None
            )
            bi_offered = (
                decision.get("offered_tile")
                if isinstance(decision, dict)
                else None
            )
            expected_prior_codes = [claim_code, *primary_support]
            prior_codes = (
                list(prior_claim.get("codes") or [])
                if isinstance(prior_claim, dict)
                else []
            )
            prior_support = (
                list(prior_claim.get("support_tiles") or [])
                if isinstance(prior_claim, dict)
                else []
            )
            combined_support = [*primary_support, *bi_support]
            pre_claim_codes = (
                list(pending.get("pre_claim_hand_codes") or [])
                if isinstance(pending, dict)
                else []
            )
            pre_claim_counts = Counter(pre_claim_codes)
            combined_counts = Counter(combined_support)
            prior_meld_count = (
                pending.get("prior_meld_tile_count")
                if isinstance(pending, dict)
                else None
            )
            bi_group_floor = (
                prior_meld_count // 3 + 2
                if isinstance(prior_meld_count, int)
                and not isinstance(prior_meld_count, bool)
                else None
            )
            bi_meld_floor = (
                prior_meld_count + 6
                if isinstance(prior_meld_count, int)
                and not isinstance(prior_meld_count, bool)
                else None
            )
            valid = bool(
                pending is not None
                and pending.get("claim_action") == "chi"
                and pending.get("pre_claim_hand_is_exact") is True
                and epoch == pending.get("controller_epoch")
                and isinstance(event_id, int)
                and not isinstance(event_id, bool)
                and isinstance(selected_choice_event_id, int)
                and not isinstance(selected_choice_event_id, bool)
                and event_id - selected_choice_event_id in {1, 2}
                and len(primary_support) == 2
                and len(bi_support) == 2
                and all(
                    isinstance(code, str) and code and code != "?"
                    for code in [
                        claim_code,
                        bi_offered,
                        *primary_support,
                        *bi_support,
                    ]
                )
                and bi_offered == claim_code
                and Counter(prior_codes) == Counter(expected_prior_codes)
                and Counter(prior_support) == Counter(primary_support)
                and not (combined_counts - pre_claim_counts)
                and bi_group_floor is not None
                and bi_meld_floor is not None
                and 2 <= bi_group_floor <= 4
                and 6 <= bi_meld_floor <= 12
            )
            if valid:
                pending.update({
                    "primary_claim_support_tiles": primary_support,
                    "bi_support_tiles": bi_support,
                    "claim_support_tiles": combined_support,
                    "bi_offered_tile": bi_offered,
                    "bi_choice_event_id": event_id,
                    "bi_choice_index": decision.get("selected_index"),
                    "bi_choice_verified": True,
                    "meld_tile_floor": bi_meld_floor,
                    "group_floor": bi_group_floor,
                    "planned_post_claim_discard": (
                        decision.get("post_claim_discard")
                        or pending.get("planned_post_claim_discard")
                    ),
                    "compact_chi_transaction": None,
                    "_compact_chi_receipt_memory": {},
                    "_multiset_ting_memory": {},
                    "_bi_ting_memory": {},
                })
            else:
                # A mandatory-bi command changes the hand transaction.  If
                # its event chain cannot be proven, do not retain a stale
                # ordinary-chi receipt for the following discard.
                self.recent_claim_floors.pop(device, None)
            return
        claim_floor = self._claim_floor_from_record(record)
        if claim_floor is not None:
            if (
                now - claim_floor["executed_at_epoch"]
                <= RECENT_CLAIM_FLOOR_SECONDS
            ):
                self.recent_claim_floors[device] = claim_floor
            else:
                self.recent_claim_floors.pop(device, None)
            return
        if action not in RESPONSE_ACTIONS:
            return
        pending = self.recent_claim_floors.get(device)
        event_id = record.get("controller_event_id")
        epoch = record.get("controller_epoch") or "legacy"
        if (
            pending is not None
            and epoch == pending["controller_epoch"]
            and isinstance(event_id, int)
            and event_id > pending["claim_event_id"]
        ):
            self.recent_claim_floors.pop(device, None)

    @staticmethod
    def _strict_discard_receipt_from_record(record: dict) -> dict | None:
        decision = record.get("decision")
        if not isinstance(decision, dict):
            return None
        quality = decision.get("hand_quality")
        context = decision.get("strict_discard_receipt")
        event_id = record.get("controller_event_id")
        executed_at = record.get("executed_at_epoch")
        if (
            record.get("action") != "discard"
            or record.get("status") != "queued"
            or decision.get("status") != "recommendation"
            or decision.get("decision_mode") != "strict"
            or not isinstance(quality, dict)
            or quality.get("strategy_ready") is not True
            or quality.get("visible_total") != 15
            or quality.get("closed_tile_count") != 3
            or quality.get("meld_tile_count") != 12
            or quality.get("unknown_count") != 0
            or not isinstance(context, dict)
            or context.get("schema")
            != "mayou.strict-discard-receipt-context.v1"
            or not isinstance(event_id, int)
            or isinstance(event_id, bool)
            or not isinstance(executed_at, (int, float))
        ):
            return None

        top_tiles = list(context.get("top_tiles") or [])
        bottom_tiles = list(context.get("bottom_tiles") or [])
        columns = list(context.get("self_columns") or [])
        selected_index = context.get("selected_bottom_index")
        selected_code = context.get("selected_code")
        if (
            top_tiles
            or len(bottom_tiles) != 3
            or len(columns) != 4
            or context.get("self_column_count") != 4
            or context.get("meld_tile_count") != 12
            or not isinstance(selected_index, int)
            or isinstance(selected_index, bool)
            or not 0 <= selected_index < len(bottom_tiles)
            or selected_code != record.get("code")
            or selected_code != bottom_tiles[selected_index].get("code")
        ):
            return None

        for tile in bottom_tiles:
            bbox = tile.get("bbox")
            try:
                parsed = parse(str(tile.get("code"))).code
                confidence = float(tile.get("confidence"))
                x = int(bbox["x"])
                y = int(bbox["y"])
                width = int(bbox["w"])
                height = int(bbox["h"])
            except (KeyError, TypeError, ValueError):
                return None
            if (
                parsed != tile.get("code")
                or confidence < MIN_STRATEGY_TILE_CONFIDENCE
                or width <= 0
                or height <= 0
                or x < 0
                or y < 0
            ):
                return None

        retained_tiles = [
            dict(tile)
            for index, tile in enumerate(bottom_tiles)
            if index != selected_index
        ]
        if len(retained_tiles) != 2:
            return None
        epoch = record.get("controller_epoch")
        return {
            "schema": "mayou.strict-discard-event-receipt.v1",
            "controller_epoch": (
                epoch if isinstance(epoch, str) and epoch else "legacy"
            ),
            "discard_event_id": event_id,
            "executed_at_epoch": float(executed_at),
            "command": record.get("command"),
            "source_frame": record.get("source_frame"),
            "sample_frame": record.get("sample_frame"),
            "selected_code": selected_code,
            "selected_bottom_index": selected_index,
            "retained_tiles": retained_tiles,
            "prior_closed_tile_count": 3,
            "prior_meld_tile_count": 12,
            "prior_self_columns": columns,
        }

    @classmethod
    def load(cls, trace_path: Path, metrics_path: Path):
        journal = cls(trace_path=trace_path, metrics_path=metrics_path)
        now = time.time()
        try:
            lines = trace_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = []
        for line in lines:
            try:
                record = json.loads(line)
            except (TypeError, ValueError):
                continue
            status = record.get("status")
            if status not in {"queued", "retry_queued"}:
                continue
            key = execution_event_key(
                str(record.get("device") or ""),
                record.get("controller_event_id"),
                str(record.get("action") or ""),
                controller_epoch=record.get("controller_epoch"),
            )
            if key is not None and status == "queued":
                journal.executed_events.add(key)
            action_state = record.get("action_state")
            executed_at = record.get("executed_at_epoch")
            if (
                key is not None
                and isinstance(action_state, str)
                and action_state
            ):
                if status == "queued":
                    journal.executed_event_states.setdefault(key, set()).add(
                        action_state,
                    )
            action = str(record.get("action") or "")
            if key is not None and action:
                journal.executed_event_actions.setdefault(key, set()).add(
                    action,
                )
            command = record.get("command")
            if key is not None and isinstance(command, str) and command:
                journal.executed_event_commands.setdefault(key, set()).add(
                    command,
                )
                if status == "retry_queued":
                    journal.retried_event_commands.add((key, command))
                    retry_key = (key, command)
                    journal.retried_event_command_counts[retry_key] = (
                        journal.retried_event_command_counts.get(retry_key, 0)
                        + 1
                    )
            if key is not None and isinstance(executed_at, (int, float)):
                journal.executed_event_last_at[key] = max(
                    float(executed_at),
                    journal.executed_event_last_at.get(key, 0.0),
                )
            if (
                isinstance(action_state, str)
                and action_state
                and isinstance(executed_at, (int, float))
                and now - float(executed_at)
                <= SEMANTIC_ACTION_GUARD_SECONDS
                and not record.get("command_file")
            ):
                state_key = (
                    str(record.get("device") or ""),
                    action_state,
                )
                journal.recent_action_states[state_key] = max(
                    float(executed_at),
                    journal.recent_action_states.get(state_key, 0.0),
                )
            if status == "queued" and not record.get("command_file"):
                journal._update_recent_claim_from_record(record, now=now)
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            metrics = {}
        journal.metrics = metrics if isinstance(metrics, dict) else {}
        journal.metrics.setdefault("schema", "mayou.baseline-player-metrics.v1")
        journal.metrics.setdefault(
            "started_at", time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        journal.metrics.setdefault("devices", {})
        journal.metrics["account_mapping"] = dict(DEVICE_ACCOUNTS)
        journal.metrics["baseline_devices"] = list(BASELINE_DEVICES)
        journal.metrics["excluded_strategy_device"] = (
            PRODUCTION_STRATEGY_DEVICE
        )
        stored_claims = journal.metrics.get("recent_claim_floor_state")
        if isinstance(stored_claims, dict):
            for device, pending in stored_claims.items():
                executed_at = (
                    pending.get("executed_at_epoch")
                    if isinstance(pending, dict)
                    else None
                )
                if (
                    device in BASELINE_DEVICES
                    and isinstance(pending, dict)
                    and isinstance(executed_at, (int, float))
                    and now - float(executed_at)
                    <= RECENT_CLAIM_FLOOR_SECONDS
                ):
                    journal.recent_claim_floors[device] = dict(pending)
        stored_discards = journal.metrics.get(
            "recent_discard_receipt_state",
        )
        if isinstance(stored_discards, dict):
            for device, pending in stored_discards.items():
                executed_at = (
                    pending.get("executed_at_epoch")
                    if isinstance(pending, dict)
                    else None
                )
                if (
                    device in BASELINE_DEVICES
                    and isinstance(pending, dict)
                    and isinstance(executed_at, (int, float))
                    and now - float(executed_at)
                    <= RECENT_DISCARD_RECEIPT_SECONDS
                ):
                    journal.recent_discard_receipts[device] = dict(pending)
        stored_pending = journal.metrics.get("pending_action_state")
        if not isinstance(stored_pending, dict):
            # One-way migration from the first implementation. Select only the
            # newest active transaction per device, never the whole history.
            legacy = journal.metrics.get("action_transactions")
            stored_pending = {}
            if isinstance(legacy, dict):
                active = [
                    value for value in legacy.values()
                    if isinstance(value, dict)
                    and value.get("status") in {
                        "queued", "retry_queued", "transport_accepted",
                    }
                ]
                for transaction in sorted(
                    active,
                    key=lambda value: float(
                        value.get("last_queued_at_epoch") or 0.0
                    ),
                ):
                    device = str(transaction.get("device") or "")
                    if device:
                        stored_pending[device] = transaction
        for device, pending in stored_pending.items():
            if (
                device not in BASELINE_DEVICES
                or not isinstance(pending, dict)
                or pending.get("action") not in RETRYABLE_EXECUTION_ACTIONS
            ):
                continue
            queued_at = pending.get(
                "last_queued_at_epoch", pending.get("last_queued_at"),
            )
            if (
                not isinstance(queued_at, (int, float))
                or now - float(queued_at) > RESPONSE_EPISODE_MAX_SECONDS
            ):
                continue
            journal.pending_actions[device] = dict(pending)
        # Drop obsolete unbounded structures as soon as the compact state is
        # persisted. The append-only trace remains the historical audit log.
        journal.metrics.pop("action_transactions", None)
        journal.metrics.pop("response_episode_state", None)
        for device in BASELINE_DEVICES:
            journal._device_metrics(device)
        journal.flush(force=True)
        return journal

    @staticmethod
    def _response_command_signature(
        detection: Detection,
        action: str,
    ) -> str | None:
        point = ACTION_POINTS.get(action)
        flag = ACTION_VISIBILITY_FLAGS.get(action)
        if point is None or flag is None:
            return None
        return (
            f"tapactioneventfast {detection.device} {flag} "
            f"* {point[0]} {point[1]}"
        )

    @staticmethod
    def _transaction_id(
        key: tuple[str, str, int, str],
        command: str,
    ) -> str:
        digest = hashlib.blake2b(command.encode("utf-8"), digest_size=8)
        return f"{key[0]}:{key[1]}:{key[2]}:{key[3]}:{digest.hexdigest()}"

    def _pending_action(
        self,
        detection: Detection,
        event_id: int | None,
        action: str,
        command: str | None = None,
    ) -> tuple[str | None, dict | None]:
        key = execution_event_key(
            detection.device,
            event_id,
            action,
            controller_epoch=detection.controller_epoch,
        )
        if key is None:
            return None, None
        if command is None:
            command = execution_command_line(detection, action, event_id)
        if not isinstance(command, str) or not command:
            return None, None
        transaction_id = self._transaction_id(key, command)
        pending = self.pending_actions.get(detection.device)
        if (
            not isinstance(pending, dict)
            or pending.get("transaction_id") != transaction_id
        ):
            return transaction_id, None
        return transaction_id, pending

    @staticmethod
    def _receipt_accepts_command(payload: dict, command: str) -> bool:
        if payload.get("status") != "accepted":
            return False
        records = list(payload.get("records") or [])
        return any(
            isinstance(record, dict)
            and record.get("command") == command
            and record.get("accepted") is True
            for record in records
        )

    def _refresh_transport_receipt(self, transaction: dict) -> bool:
        if transaction.get("transport_status") == "accepted":
            return True
        command_file = transaction.get("command_file")
        command = transaction.get("command")
        if not isinstance(command_file, str) or not command_file:
            return False
        payload = {}
        receipt_path = COMMANDS.parent / "command-receipts.json"
        try:
            store = json.loads(receipt_path.read_text(encoding="utf-8"))
            receipts = store.get("receipts") if isinstance(store, dict) else {}
            payload = (
                receipts.get(Path(command_file).name, {})
                if isinstance(receipts, dict)
                else {}
            )
        except (OSError, TypeError, ValueError):
            # Compatibility for a command that was already in flight while a
            # controller was upgraded from per-command receipts.
            legacy_path = (
                COMMANDS / "done" / f"{Path(command_file).name}.receipt.json"
            )
            try:
                payload = json.loads(legacy_path.read_text(encoding="utf-8"))
                receipt_path = legacy_path
            except (OSError, TypeError, ValueError):
                return False
        if not isinstance(payload, dict) or not payload:
            # A receipt store can be readable before this command's entry is
            # published.  Absence is an in-flight state, not a rejection.
            transaction["transport_status"] = "pending"
            return False
        accepted = bool(
            isinstance(payload, dict)
            and isinstance(command, str)
            and self._receipt_accepts_command(payload, command)
        )
        status = str(payload.get("status") or "pending")
        transaction["transport_status"] = "accepted" if accepted else status
        transaction["transport_receipt"] = str(receipt_path)
        transaction["transport_completed_at_epoch"] = payload.get(
            "completed_at_epoch"
        )
        return accepted

    def _fail_pending_action(
        self,
        device: str,
        pending: dict,
        *,
        reason: str,
        now: float,
        frame: str,
    ) -> None:
        """Close a rejected transport attempt without poisoning later events."""
        record = {
            "schema": "mayou.baseline-execution-trace.v1",
            "executed_at": time.strftime(
                "%Y-%m-%d %H:%M:%S", time.localtime(now),
            ),
            "executed_at_epoch": now,
            "status": "failed",
            "device": device,
            "action": pending.get("action"),
            "controller_epoch": pending.get("controller_epoch"),
            "controller_event_id": pending.get("controller_event_id"),
            "command": pending.get("command"),
            "command_file": pending.get("command_file"),
            "transport_status": pending.get("transport_status"),
            "failure_basis": reason,
            "failure_frame": frame,
        }
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.pending_actions.pop(device, None)
        action_state = pending.get("action_state")
        if isinstance(action_state, str) and action_state:
            self.recent_action_states.pop((device, action_state), None)
        metrics = self._device_metrics(device)
        metrics["transport_failures"] = int(
            metrics.get("transport_failures", 0)
        ) + 1
        metrics["last_transport_failure"] = {
            "action": record["action"],
            "status": record["transport_status"],
            "failed_at_epoch": now,
        }
        self.flush(force=True)

    def _complete_pending_action(
        self,
        device: str,
        pending: dict,
        *,
        reason: str,
        now: float,
        frame: str,
    ) -> None:
        record = {
            "schema": "mayou.baseline-execution-trace.v1",
            "executed_at": time.strftime(
                "%Y-%m-%d %H:%M:%S", time.localtime(now),
            ),
            "executed_at_epoch": now,
            "status": "confirmed",
            "device": device,
            "action": pending.get("action"),
            "controller_epoch": pending.get("controller_epoch"),
            "controller_event_id": pending.get("controller_event_id"),
            "command": pending.get("command"),
            "command_file": pending.get("command_file"),
            "transport_status": pending.get("transport_status"),
            "confirmation_basis": reason,
            "confirmation_frame": frame,
        }
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.pending_actions.pop(device, None)
        action_state = pending.get("action_state")
        if isinstance(action_state, str) and action_state:
            self.recent_action_states[(device, action_state)] = now
        decision_record = pending.get("decision_record")
        if isinstance(decision_record, dict):
            self._update_recent_claim_from_record(
                decision_record,
                now=now,
            )
        metrics = self._device_metrics(device)
        metrics["last_action_confirmation"] = {
            "action": record["action"],
            "basis": reason,
            "confirmed_at_epoch": now,
        }
        self.flush(force=True)

    def _observe_pending_action(
        self,
        detection: Detection,
        action_kind: str | None,
        *,
        now: float,
    ) -> None:
        transaction = self.pending_actions.get(detection.device)
        if not isinstance(transaction, dict):
            return
        epoch = detection.controller_epoch or "legacy"
        current_event = detection.action_event_id
        frame = str(detection.frame)
        prior_transport_status = transaction.get("transport_status")
        self._refresh_transport_receipt(transaction)
        changed = transaction.get("transport_status") != prior_transport_status
        if transaction.get("transport_status") in {"rejected", "error"}:
            self._fail_pending_action(
                detection.device,
                transaction,
                reason="transport_receipt_rejected",
                now=now,
                frame=frame,
            )
            return
        if transaction.get("transport_status") == "accepted":
            transaction["transport_acknowledged_at_epoch"] = now
        if epoch != transaction.get("controller_epoch"):
            self._complete_pending_action(
                detection.device,
                transaction,
                reason="controller_epoch_advanced",
                now=now,
                frame=frame,
            )
            return
        prior_event = transaction.get("controller_event_id")
        if (
            isinstance(current_event, int)
            and not isinstance(current_event, bool)
            and isinstance(prior_event, int)
            and current_event != prior_event
            and not (
                transaction.get("action") in RESPONSE_ACTIONS
                and action_kind in RESPONSE_ACTIONS
                and not self._response_episode_advanced(transaction, detection)
            )
        ):
            self._complete_pending_action(
                detection.device,
                transaction,
                reason="action_event_advanced",
                now=now,
                frame=frame,
            )
            return
        action = str(transaction.get("action") or "")
        same_action = action_kind == action
        if action in RESPONSE_ACTIONS and action_kind in RESPONSE_ACTIONS:
            same_action = True
        if same_action:
            transaction["last_visible_frame"] = frame
            transaction["last_visible_at_epoch"] = now
            if isinstance(current_event, int):
                transaction["last_observed_event_id"] = current_event
            transaction.pop("clear_candidate_frame", None)
            transaction.pop("clear_candidate_count", None)
            transaction.pop("clear_candidate_first_seen_at", None)
        elif detection.is_game_table:
            if frame != transaction.get("clear_candidate_frame"):
                transaction["clear_candidate_frame"] = frame
                transaction["clear_candidate_count"] = int(
                    transaction.get("clear_candidate_count", 0)
                ) + 1
                transaction.setdefault("clear_candidate_first_seen_at", now)
                changed = True
            if (
                int(transaction.get("clear_candidate_count", 0)) >= 2
                and now - float(
                    transaction.get("clear_candidate_first_seen_at", now)
                ) >= RESPONSE_EPISODE_CLEAR_SECONDS
            ):
                self._complete_pending_action(
                    detection.device,
                    transaction,
                    reason="action_cleared_two_fresh_frames",
                    now=now,
                    frame=frame,
                )
                return
        if changed:
            self.flush(force=True)

    @staticmethod
    def _response_episode_advanced(
        episode: dict,
        detection: Detection,
    ) -> bool:
        """Separate consecutive prompts while tolerating one prompt's UI churn."""
        event_id = detection.action_event_id
        prior_event_id = episode.get(
            "last_observed_event_id",
            episode.get("last_event_id"),
        )
        if (
            not isinstance(event_id, int)
            or isinstance(event_id, bool)
            or not isinstance(prior_event_id, int)
            or isinstance(prior_event_id, bool)
            or event_id == prior_event_id
        ):
            return False
        for key in (
            "response_context_signature",
            "response_progress_signature",
        ):
            previous = episode.get(key)
            current = getattr(detection, key, "")
            if previous and current and previous != current:
                return True
        return False

    def _active_response_episode(
        self,
        detection: Detection,
        *,
        now: float,
    ) -> dict | None:
        episode = self.pending_actions.get(detection.device)
        if (
            not isinstance(episode, dict)
            or episode.get("action") not in RESPONSE_ACTIONS
        ):
            return None
        epoch = detection.controller_epoch or "legacy"
        last_queued_at = episode.get("last_queued_at_epoch")
        if (
            episode.get("controller_epoch") != epoch
            or not isinstance(last_queued_at, (int, float))
            or now - float(last_queued_at) > RESPONSE_EPISODE_MAX_SECONDS
        ):
            self.pending_actions.pop(detection.device, None)
            return None
        if self._response_episode_advanced(episode, detection):
            self._complete_pending_action(
                detection.device,
                reason="response_context_advanced",
                pending=episode,
                now=now,
                frame=str(detection.frame),
            )
            return None
        return episode

    def _response_retry_due(
        self,
        detection: Detection,
        event_id: int | None,
        action: str,
        *,
        now: float,
    ) -> bool:
        if (
            action not in RESPONSE_ACTIONS
            or not isinstance(event_id, int)
            or isinstance(event_id, bool)
        ):
            return False
        episode = self._active_response_episode(detection, now=now)
        if episode is None or episode.get("attempts") != 1:
            return False
        if not bool(
            episode.get("action") == action
            and episode.get("command_signature")
            == self._response_command_signature(detection, action)
            and str(detection.frame) != episode.get("queued_frame")
            and now - float(episode["last_queued_at_epoch"])
            >= BASELINE_ACTION_RETRY_SECONDS
        ):
            return False
        accepted = self._refresh_transport_receipt(episode)
        if episode.get("transport_status") in {"rejected", "error"}:
            return False
        first_event_id = episode.get("first_event_id")
        # A missing receipt may mean that an old controller consumed the
        # command without publishing its bounded receipt.  Retrying the same
        # event would risk a double tap, so only a fresh, churned event gets
        # the single guarded retry.  An accepted receipt remains retryable on
        # the same event after the normal delay.
        return bool(accepted or event_id != first_event_id)

    def response_action_for_retry(
        self,
        detection: Detection,
        proposed_action: str,
        *,
        now: float | None = None,
    ) -> str:
        """Keep a delayed retry identical to the episode's first action."""
        if proposed_action not in RESPONSE_ACTIONS:
            return proposed_action
        current = time.time() if now is None else float(now)
        episode = self._active_response_episode(
            detection,
            now=current,
        )
        if (
            episode is None
            or episode.get("attempts") != 1
            or not isinstance(detection.action_event_id, int)
            or isinstance(detection.action_event_id, bool)
            or current - float(episode["last_queued_at_epoch"])
            < BASELINE_ACTION_RETRY_SECONDS
        ):
            return proposed_action
        original_action = episode.get("action")
        return (
            original_action
            if original_action in RESPONSE_ACTIONS
            else proposed_action
        )

    def observe_detection(
        self,
        detection: Detection,
        action_kind: str | None,
        *,
        now: float | None = None,
    ) -> None:
        current = time.time() if now is None else float(now)
        self._observe_pending_action(
            detection,
            action_kind,
            now=current,
        )

    def recent_claim_floor(
        self,
        device: str,
        controller_epoch: str | None,
        discard_event_id: int | None,
        *,
        now: float | None = None,
    ) -> dict | None:
        pending = self.recent_claim_floors.get(device)
        if pending is None:
            return None
        current = time.time() if now is None else float(now)
        epoch = (
            controller_epoch
            if isinstance(controller_epoch, str) and controller_epoch
            else "legacy"
        )
        if epoch != pending["controller_epoch"]:
            self.recent_claim_floors.pop(device, None)
            return None
        if (
            current - pending["executed_at_epoch"]
            > RECENT_CLAIM_FLOOR_SECONDS
        ):
            self.recent_claim_floors.pop(device, None)
            return None
        if (
            not isinstance(discard_event_id, int)
            or isinstance(discard_event_id, bool)
        ):
            return None
        event_gap = discard_event_id - pending["claim_event_id"]
        if event_gap <= 0:
            return None
        if event_gap > RECENT_CLAIM_MAX_EVENT_GAP:
            self.recent_claim_floors.pop(device, None)
            return None
        memory = pending.setdefault("_hypothesis_invariant_memory", {})
        compact_memory = pending.setdefault(
            "_compact_chi_receipt_memory", {},
        )
        multiset_ting_memory = pending.setdefault(
            "_multiset_ting_memory", {},
        )
        bi_ting_memory = pending.setdefault("_bi_ting_memory", {})
        return {
            **pending,
            "discard_event_id": discard_event_id,
            "event_gap": event_gap,
            "_hypothesis_invariant_memory": memory,
            "_compact_chi_receipt_memory": compact_memory,
            "_multiset_ting_memory": multiset_ting_memory,
            "_bi_ting_memory": bi_ting_memory,
        }

    def recent_pao_upgrade_receipt(
        self,
        device: str,
        controller_epoch: str | None,
        current_discard_event_id: int | None,
        *,
        now: float | None = None,
    ) -> dict | None:
        pending = self.recent_discard_receipts.get(device)
        if pending is None:
            return None
        current = time.time() if now is None else float(now)
        epoch = (
            controller_epoch
            if isinstance(controller_epoch, str) and controller_epoch
            else "legacy"
        )
        if epoch != pending["controller_epoch"]:
            self.recent_discard_receipts.pop(device, None)
            return None
        if (
            current - pending["executed_at_epoch"]
            > RECENT_DISCARD_RECEIPT_SECONDS
        ):
            self.recent_discard_receipts.pop(device, None)
            return None
        if (
            not isinstance(current_discard_event_id, int)
            or isinstance(current_discard_event_id, bool)
        ):
            return None
        event_gap = (
            current_discard_event_id - pending["discard_event_id"]
        )
        if event_gap <= 0:
            return None
        transaction_key = (
            f"{epoch}:{pending['discard_event_id']}:"
            f"{current_discard_event_id}:"
            f"{pending.get('selected_code') or '-'}:"
            f"{pending.get('source_frame') or '-'}"
        )
        return {
            **pending,
            "current_discard_event_id": current_discard_event_id,
            "event_gap": event_gap,
            "event_progress_verified": True,
            "legacy_event_window": (
                event_gap <= RECENT_DISCARD_RECEIPT_MAX_EVENT_GAP
            ),
            "transaction_key": transaction_key,
            "transaction_identity_verified": True,
        }

    def recent_claim_choice(
        self,
        device: str,
        controller_epoch: str | None,
        choice_event_id: int | None,
        *,
        now: float | None = None,
    ) -> dict | None:
        pending = self.recent_claim_floors.get(device)
        if pending is None or pending.get("claim_action") != "chi":
            return None
        current = time.time() if now is None else float(now)
        epoch = (
            controller_epoch
            if isinstance(controller_epoch, str) and controller_epoch
            else "legacy"
        )
        if epoch != pending["controller_epoch"]:
            return None
        if (
            current - pending["executed_at_epoch"]
            > RECENT_CLAIM_FLOOR_SECONDS
        ):
            return None
        if (
            not isinstance(choice_event_id, int)
            or isinstance(choice_event_id, bool)
        ):
            return None
        event_gap = choice_event_id - pending["claim_event_id"]
        if event_gap <= 0 or event_gap > RECENT_CLAIM_MAX_EVENT_GAP:
            return None
        claim_code = pending.get("claim_code")
        if not isinstance(claim_code, str) or not claim_code:
            return None
        return {
            **pending,
            "choice_event_id": choice_event_id,
            "event_gap": event_gap,
        }

    def retry_due(
        self,
        detection: Detection,
        event_id: int | None,
        action: str,
        *,
        now: float | None = None,
    ) -> bool:
        if action not in RETRYABLE_EXECUTION_ACTIONS:
            return False
        current = time.time() if now is None else float(now)
        if action in RESPONSE_ACTIONS:
            episode = self._active_response_episode(
                detection,
                now=current,
            )
            if episode is not None:
                return self._response_retry_due(
                    detection,
                    event_id,
                    action,
                    now=current,
                )
        key = execution_event_key(
            detection.device,
            event_id,
            action,
            controller_epoch=detection.controller_epoch,
        )
        if key is None or key not in self.executed_events:
            return False
        if action not in self.executed_event_actions.get(key, set()):
            return False
        command = execution_command_line(detection, action, event_id)
        if (
            command is None
            or command not in self.executed_event_commands.get(key, set())
        ):
            return False
        transaction_id, transaction = self._pending_action(
            detection,
            event_id,
            action,
            command,
        )
        if action in TRANSPORT_RECEIPT_REQUIRED_ACTIONS:
            if transaction_id is None or transaction is None:
                return False
            if str(detection.frame) == transaction.get("queued_frame"):
                return False
            if not self._refresh_transport_receipt(transaction):
                return False
            if action == "discard":
                if detection_action_kind(detection) != action:
                    return False
                if detection.is_game_table is not True:
                    return False
                if detection_action_state(detection, action) != transaction.get(
                    "action_state"
                ):
                    return False
            transaction["status"] = "transport_accepted"
            transaction["last_visible_frame"] = str(detection.frame)
            transaction["last_visible_at_epoch"] = current
        retry_key = (key, command)
        retry_limit = int(MAX_GUARDED_RETRIES_BY_ACTION.get(action, 1))
        if self.retried_event_command_counts.get(retry_key, 0) >= retry_limit:
            return False
        executed_at = self.executed_event_last_at.get(key)
        if executed_at is None:
            return False
        return current - executed_at >= BASELINE_ACTION_RETRY_SECONDS

    def contains(
        self,
        device: str,
        event_id: int | None,
        action: str,
        *,
        detection: Detection | None = None,
        now: float | None = None,
        controller_epoch: str | None = None,
    ) -> bool:
        epoch = (
            detection.controller_epoch
            if detection is not None
            else controller_epoch
        )
        key = execution_event_key(
            device,
            event_id,
            action,
            controller_epoch=epoch,
        )
        action_state = (
            detection_action_state(detection, action)
            if detection is not None
            else None
        )
        current = time.time() if now is None else float(now)
        if detection is not None and action in RESPONSE_ACTIONS:
            episode = self._active_response_episode(
                detection,
                now=current,
            )
            if episode is not None:
                return not self._response_retry_due(
                    detection,
                    event_id,
                    action,
                    now=current,
                )
        if (
            detection is not None
            and self.retry_due(detection, event_id, action, now=now)
        ):
            return False
        if key is not None and key in self.executed_events:
            if detection is None or action not in EVENT_STATE_REUSE_ACTIONS:
                return True
            prior_states = self.executed_event_states.get(key)
            if not prior_states or action_state in prior_states:
                return True
            if len(prior_states) > MAX_EVENT_STATE_REUSES:
                return True
            last_executed_at = self.executed_event_last_at.get(key)
            if (
                last_executed_at is None
                or current - last_executed_at
                < EVENT_STATE_REUSE_MIN_SECONDS
            ):
                return True
        if detection is None:
            return False
        state_key = (
            device,
            action_state,
        )
        executed_at = self.recent_action_states.get(state_key)
        if executed_at is None:
            return False
        if current - executed_at > SEMANTIC_ACTION_GUARD_SECONDS:
            self.recent_action_states.pop(state_key, None)
            return False
        return True

    def event_state_reuse_wait_seconds(
        self,
        device: str,
        event_id: int | None,
        action: str,
        *,
        detection: Detection,
        now: float | None = None,
    ) -> float | None:
        key = execution_event_key(
            device,
            event_id,
            action,
            controller_epoch=detection.controller_epoch,
        )
        if (
            key is None
            or key not in self.executed_events
            or action not in EVENT_STATE_REUSE_ACTIONS
        ):
            return None
        action_state = detection_action_state(detection, action)
        prior_states = self.executed_event_states.get(key)
        if (
            not prior_states
            or action_state in prior_states
            or len(prior_states) > MAX_EVENT_STATE_REUSES
        ):
            return None
        last_executed_at = self.executed_event_last_at.get(key)
        if last_executed_at is None:
            return None
        current = time.time() if now is None else float(now)
        remaining = (
            EVENT_STATE_REUSE_MIN_SECONDS
            - (current - last_executed_at)
        )
        return remaining if remaining > 0.0 else None

    def _device_metrics(self, device: str) -> dict:
        devices = self.metrics.setdefault("devices", {})
        payload = devices.setdefault(device, {})
        defaults = {
            "account": DEVICE_ACCOUNTS.get(device, "unknown"),
            "role": "baseline",
            "queued": 0,
            "queued_by_action": {},
            "strict_discards": 0,
            "degraded_discards": 0,
            "partial_observation_discards": 0,
            "opening_guide_pointer_discards": 0,
            "recent_claim_floor_discards": 0,
            "recent_claim_hypothesis_discards": 0,
            "recent_claim_planned_receipt_discards": 0,
            "compact_chi_receipt_discards": 0,
            "pao_upgrade_receipt_discards": 0,
            "reused_event_state_actions": 0,
            "guarded_retries": 0,
            "guarded_retries_by_action": {},
            "transport_failures": 0,
            "suppressed_duplicate_events": 0,
            "suppressed_cross_event_response_actions": 0,
            "needs_review": 0,
            "needs_review_by_action": {},
        }
        for key, value in defaults.items():
            payload.setdefault(key, value.copy() if isinstance(value, dict) else value)
        payload["account"] = DEVICE_ACCOUNTS.get(device, "unknown")
        payload["role"] = "baseline"
        return payload

    def _prune_execution_history(self) -> None:
        """Keep only the recent idempotency window; trace owns history."""
        while len(self.executed_event_last_at) > MAX_TRACKED_EXECUTION_EVENTS:
            key = next(iter(self.executed_event_last_at))
            self.executed_event_last_at.pop(key, None)
            self.executed_events.discard(key)
            self.executed_event_states.pop(key, None)
            self.executed_event_actions.pop(key, None)
            commands = self.executed_event_commands.pop(key, set())
            for command in commands:
                retry_key = (key, command)
                self.retried_event_commands.discard(retry_key)
                self.retried_event_command_counts.pop(retry_key, None)

    @staticmethod
    def _increment(mapping: dict, key: str) -> None:
        mapping[key] = int(mapping.get(key, 0)) + 1

    def record_queued(
        self,
        detection: Detection,
        *,
        event_id: int,
        action: str,
        command: str,
        sample: Path | None,
        command_file: Path | None = None,
    ) -> None:
        key = execution_event_key(
            detection.device,
            event_id,
            action,
            controller_epoch=detection.controller_epoch,
        )
        if key is None:
            return
        decision = (
            detection.discard_decision
            if action == "discard"
            else detection.chi_choice_decision
            if action == "chi_choice"
            else detection.bi_choice_decision
            if action == "bi_choice"
            else detection.chi_decision
            if action == "chi"
            else detection.peng_decision
            if action == "peng"
            else None
        )
        now = time.time()
        action_state = detection_action_state(detection, action)
        prior_action_states = set(
            self.executed_event_states.get(key, set()),
        )
        is_retry = self.retry_due(
            detection,
            event_id,
            action,
            now=now,
        )
        response_episode = (
            self._active_response_episode(detection, now=now)
            if action in RESPONSE_ACTIONS
            else None
        )
        response_episode_attempt = (
            min(2, int(response_episode.get("attempts", 1)) + 1)
            if response_episode is not None and is_retry
            else 2
            if is_retry and action in RESPONSE_ACTIONS
            else 1
            if action in RESPONSE_ACTIONS
            else None
        )
        reused_event_state = bool(
            not is_retry
            and action in EVENT_STATE_REUSE_ACTIONS
            and prior_action_states
            and action_state not in prior_action_states
        )
        record = {
            "schema": "mayou.baseline-execution-trace.v1",
            "executed_at": time.strftime(
                "%Y-%m-%d %H:%M:%S", time.localtime(now),
            ),
            "executed_at_epoch": now,
            "status": "retry_queued" if is_retry else "queued",
            "device": detection.device,
            "account": DEVICE_ACCOUNTS.get(
                detection.device, "unknown",
            ),
            "action": action,
            "action_family": execution_action_family(action),
            "action_state": action_state,
            "controller_epoch": detection.controller_epoch or "legacy",
            "controller_event_id": event_id,
            "command": command,
            "command_file": (
                Path(command_file).name if command_file is not None else None
            ),
            "source_frame": str(detection.frame),
            "sample_frame": str(sample) if sample else None,
            "code": (
                (detection.discard_decision or {}).get("code")
                if action == "discard"
                else (decision or {}).get("offered_tile")
                or (decision or {}).get("tile")
            ),
            "decision_mode": (decision or {}).get("decision_mode"),
            "decision": decision,
            "event_id_reused_with_new_action_state": reused_event_state,
            "guarded_retry": is_retry,
            "response_episode_attempt": response_episode_attempt,
            "response_command_signature": (
                self._response_command_signature(detection, action)
                if action in RESPONSE_ACTIONS
                else None
            ),
            "prior_action_states": (
                sorted(prior_action_states) if reused_event_state else []
            ),
        }
        transaction_id = self._transaction_id(key, command)
        transaction = self.pending_actions.get(detection.device, {})
        if (
            isinstance(transaction, dict)
            and transaction
            and transaction.get("transaction_id") != transaction_id
        ):
            self._complete_pending_action(
                detection.device,
                transaction,
                reason="superseded_by_new_action",
                now=now,
                frame=str(detection.frame),
            )
            transaction = {}
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.executed_events.add(key)
        self.executed_event_actions.setdefault(key, set()).add(action)
        self.executed_event_commands.setdefault(key, set()).add(command)
        if is_retry:
            retry_key = (key, command)
            self.retried_event_commands.add(retry_key)
            self.retried_event_command_counts[retry_key] = (
                self.retried_event_command_counts.get(retry_key, 0) + 1
            )
        else:
            self.executed_event_states.setdefault(key, set()).add(action_state)
        # Refresh insertion order so pruning removes the least recently used
        # event identity, including after an identical guarded retry.
        self.executed_event_last_at.pop(key, None)
        self.executed_event_last_at[key] = now
        self._prune_execution_history()
        transaction.update({
            "schema": "mayou.pending-action.v1",
            "transaction_id": transaction_id,
            "device": detection.device,
            "action": action,
            "action_family": execution_action_family(action),
            "action_state": action_state,
            "controller_epoch": detection.controller_epoch or "legacy",
            "controller_event_id": event_id,
            "command": command,
            "command_file": (
                Path(command_file).name if command_file is not None else None
            ),
            "status": "retry_queued" if is_retry else "queued",
            "attempts": (
                2 if is_retry else int(transaction.get("attempts", 0)) + 1
            ),
            "transport_status": "pending",
            "last_queued_at_epoch": now,
            "last_queued_frame": str(detection.frame),
            "last_event_id": event_id,
            "last_observed_event_id": event_id,
            "command_signature": (
                self._response_command_signature(detection, action)
                if action in RESPONSE_ACTIONS
                else None
            ),
            "response_context_signature": (
                detection.response_context_signature
                if action in RESPONSE_ACTIONS
                else ""
            ),
            "response_progress_signature": (
                detection.response_progress_signature
                if action in RESPONSE_ACTIONS
                else ""
            ),
            # Persist the exact analyzed decision until visual progress or a
            # transport acknowledgement commits the transaction.
            "decision_record": (
                record
                if action in CLAIM_ACTIONS
                or action in {"chi_choice", "bi_choice", "discard"}
                else None
            ),
        })
        if command_file is None:
            # Unit/legacy callers without a controller command file have no
            # asynchronous transport boundary.  Preserve their synchronous
            # semantics while production commands remain transactional.
            transaction["transport_status"] = "accepted"
            transaction["transport_acknowledged_at_epoch"] = now
            self.recent_action_states[(detection.device, action_state)] = now
        transaction.setdefault("first_queued_at_epoch", now)
        transaction.setdefault("first_event_id", event_id)
        transaction.setdefault("queued_frame", str(detection.frame))
        self.pending_actions[detection.device] = transaction
        if not is_retry and command_file is None:
            self._update_recent_claim_from_record(record, now=now)

        metrics = self._device_metrics(detection.device)
        if is_retry:
            metrics["guarded_retries"] = (
                int(metrics.get("guarded_retries", 0)) + 1
            )
            self._increment(
                metrics.setdefault("guarded_retries_by_action", {}),
                action,
            )
            metrics["last_retry_event_id"] = event_id
            metrics["last_retry_action"] = action
            metrics["last_retry_at"] = time.strftime(
                "%Y-%m-%d %H:%M:%S", time.localtime(now),
            )
        else:
            metrics["queued"] = int(metrics.get("queued", 0)) + 1
            self._increment(metrics.setdefault("queued_by_action", {}), action)
        if reused_event_state:
            metrics["reused_event_state_actions"] = (
                int(metrics.get("reused_event_state_actions", 0)) + 1
            )
            metrics["last_reused_event_id"] = event_id
            metrics["last_reused_event_action"] = action
            metrics["last_reused_action_state"] = action_state
        if action == "discard" and not is_retry:
            mode = (detection.discard_decision or {}).get("decision_mode")
            if mode == "strict":
                metrics["strict_discards"] = (
                    int(metrics.get("strict_discards", 0)) + 1
                )
            elif mode == "baseline_recent_claim_meld_floor":
                metrics["strict_discards"] = (
                    int(metrics.get("strict_discards", 0)) + 1
                )
                metrics["recent_claim_floor_discards"] = (
                    int(metrics.get("recent_claim_floor_discards", 0)) + 1
                )
            elif mode == "baseline_partial_observation":
                metrics["partial_observation_discards"] = (
                    int(metrics.get("partial_observation_discards", 0)) + 1
                )
            elif mode == "baseline_recent_claim_hypothesis_invariant":
                metrics["partial_observation_discards"] = (
                    int(metrics.get("partial_observation_discards", 0)) + 1
                )
                metrics["recent_claim_hypothesis_discards"] = (
                    int(
                        metrics.get(
                            "recent_claim_hypothesis_discards",
                            0,
                        )
                    )
                    + 1
                )
            elif mode == "baseline_recent_claim_multiset_receipt":
                metrics["partial_observation_discards"] = (
                    int(metrics.get("partial_observation_discards", 0)) + 1
                )
                metrics["recent_claim_floor_discards"] = (
                    int(metrics.get("recent_claim_floor_discards", 0)) + 1
                )
            elif mode == "baseline_compact_chi_receipt_temporal_full_ev":
                metrics["partial_observation_discards"] = (
                    int(metrics.get("partial_observation_discards", 0)) + 1
                )
                metrics["compact_chi_receipt_discards"] = (
                    int(metrics.get("compact_chi_receipt_discards", 0)) + 1
                )
            elif mode == "baseline_opening_guide_pointer":
                metrics["partial_observation_discards"] = (
                    int(metrics.get("partial_observation_discards", 0)) + 1
                )
                metrics["opening_guide_pointer_discards"] = (
                    int(metrics.get("opening_guide_pointer_discards", 0)) + 1
                )
            elif mode == "baseline_recent_peng_planned_receipt":
                metrics["partial_observation_discards"] = (
                    int(metrics.get("partial_observation_discards", 0)) + 1
                )
                metrics["recent_claim_floor_discards"] = (
                    int(metrics.get("recent_claim_floor_discards", 0)) + 1
                )
                metrics["recent_claim_planned_receipt_discards"] = (
                    int(
                        metrics.get(
                            "recent_claim_planned_receipt_discards", 0,
                        ),
                    )
                    + 1
                )
            elif mode == "baseline_pao_upgrade_receipt":
                metrics["partial_observation_discards"] = (
                    int(metrics.get("partial_observation_discards", 0)) + 1
                )
                metrics["pao_upgrade_receipt_discards"] = (
                    int(metrics.get("pao_upgrade_receipt_discards", 0)) + 1
                )
            else:
                metrics["degraded_discards"] = (
                    int(metrics.get("degraded_discards", 0)) + 1
                )
        metrics.update({
            "last_action": action,
            "last_event_id": event_id,
            "last_frame": str(detection.frame),
            "last_queued_at": time.strftime(
                "%Y-%m-%d %H:%M:%S", time.localtime(now),
            ),
        })
        self.flush(force=True)

    def record_suppressed_duplicate(
        self,
        detection: Detection,
        *,
        event_id: int,
        action: str,
    ) -> None:
        metrics = self._device_metrics(detection.device)
        metrics["suppressed_duplicate_events"] = (
            int(metrics.get("suppressed_duplicate_events", 0)) + 1
        )
        metrics["last_suppressed_event_id"] = event_id
        metrics["last_suppressed_action"] = action
        if action in RESPONSE_ACTIONS:
            episode = self.pending_actions.get(detection.device)
            if (
                isinstance(episode, dict)
                and episode.get("action") in RESPONSE_ACTIONS
                and episode.get("last_event_id") != event_id
            ):
                metrics["suppressed_cross_event_response_actions"] = (
                    int(
                        metrics.get(
                            "suppressed_cross_event_response_actions", 0,
                        )
                    )
                    + 1
                )
        self.flush(force=True)

    def record_review(
        self,
        detection: Detection,
        *,
        event_id: int | None,
        action: str,
        reason: str,
    ) -> None:
        normalized_event = event_id if isinstance(event_id, int) else -1
        key = (detection.device, normalized_event, action, reason)
        if key in self.reviewed_events:
            return
        self.reviewed_events.add(key)
        metrics = self._device_metrics(detection.device)
        metrics["needs_review"] = int(metrics.get("needs_review", 0)) + 1
        self._increment(
            metrics.setdefault("needs_review_by_action", {}),
            action,
        )
        metrics["last_review_reason"] = reason
        metrics["last_review_event_id"] = event_id
        self.flush(force=True)

    def heartbeat(self) -> None:
        now = time.time()
        self.recent_action_states = {
            key: executed_at
            for key, executed_at in self.recent_action_states.items()
            if now - executed_at <= SEMANTIC_ACTION_GUARD_SECONDS
        }
        for device, pending in list(self.pending_actions.items()):
            last_queued_at = pending.get("last_queued_at_epoch")
            if (
                not isinstance(last_queued_at, (int, float))
                or now - float(last_queued_at)
                > RESPONSE_EPISODE_MAX_SECONDS
            ):
                self.pending_actions.pop(device, None)
        self.flush(force=False)

    def flush(self, *, force: bool) -> None:
        now = time.time()
        if not force and now - self.last_flush_at < 5.0:
            return
        self.metrics["updated_at"] = time.strftime(
            "%Y-%m-%d %H:%M:%S", time.localtime(now),
        )
        self.metrics["updated_at_epoch"] = now
        self.metrics["tracked_event_actions"] = len(self.executed_events)
        self.metrics["guarded_semantic_actions"] = len(
            self.recent_action_states,
        )
        self.metrics["pending_action_state"] = {
            device: dict(pending)
            for device, pending in self.pending_actions.items()
        }
        self.metrics["recent_claim_floor_state"] = {
            device: dict(pending)
            for device, pending in self.recent_claim_floors.items()
        }
        self.metrics["recent_discard_receipt_state"] = {
            device: dict(pending)
            for device, pending in self.recent_discard_receipts.items()
        }
        self.metrics.pop("response_episode_state", None)
        self.metrics.pop("action_transactions", None)
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.metrics_path.with_name(
            f"{self.metrics_path.name}.{os.getpid()}.tmp",
        )
        temp.write_text(
            json.dumps(self.metrics, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        for attempt in range(20):
            try:
                os.replace(temp, self.metrics_path)
                self.last_flush_at = now
                return
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.05 * (attempt + 1))


def room_manager_allows_gameplay(
    path: Path = ROOM_MANAGER_STATE,
    *,
    max_age: float = 10.0,
) -> bool:
    try:
        if time.time() - path.stat().st_mtime > max_age:
            return True
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    return state.get("stage") == "monitoring"


def latest_frame(device: str, *, max_age: float = 15.0) -> Path | None:
    files = []
    for frame in FRAMES.glob(f"{device}.*.png"):
        try:
            files.append((frame.stat().st_mtime, frame))
        except OSError:
            continue
    files.sort(key=lambda item: item[0], reverse=True)
    if not files:
        return None
    modified, frame = files[0]
    if time.time() - modified > max_age:
        return None
    return frame


def _green_pixels(bgr: np.ndarray) -> int:
    if bgr.size == 0:
        return 0
    b, g, r = cv2.split(bgr)
    mask = (g > 120) & (g > r * 1.25) & (g > b * 1.15)
    return int(mask.sum())


def has_pass_button(img: np.ndarray) -> bool:
    """Detect the green "过" button on the right side of the action bar."""
    roi = img[360:500, 1070:1225]
    return _green_pixels(roi) > 1400


def _yellow_pixels(bgr: np.ndarray) -> int:
    if bgr.size == 0:
        return 0
    b, g, r = cv2.split(bgr)
    mask = (r > 150) & (g > 120) & (b < 120) & ((r.astype(np.int16) - b.astype(np.int16)) > 70)
    return int(mask.sum())


def has_confirm_button(img: np.ndarray) -> bool:
    """Settlement page bottom-right yellow 确定 button."""
    roi = img[630:710, 1100:1270]
    return _yellow_pixels(roi) > 1800


def has_center_popup_confirm(img: np.ndarray) -> bool:
    """Game modal like 房间缓存已经被系统释放."""
    panel = img[235:505, 290:990]
    button = img[405:475, 560:720]
    if panel.size == 0 or button.size == 0:
        return False
    light_ratio = float((panel.mean(axis=2) > 170).mean())
    return light_ratio > 0.45 and _yellow_pixels(button) > 800


def has_submit_selected_button(img: np.ndarray) -> bool:
    """Bottom-center 确定 shown after selecting a discard tile."""
    roi = img[575:650, 565:720]
    return _yellow_pixels(roi) > 900


def has_android_permission_dialog(img: np.ndarray) -> bool:
    """Android runtime permission dialog, e.g. microphone permission."""
    panel = img[85:635, 255:1025]
    if panel.size == 0:
        return False
    # Dialog is a huge light rectangle in the middle of an otherwise darkened game.
    light_ratio = float((panel.mean(axis=2) > 220).mean())
    center = img[190:250, 420:860]
    dark_text_ratio = float((center.mean(axis=2) < 80).mean()) if center.size else 0.0
    return light_ratio > 0.55 and dark_text_ratio > 0.03


def has_final_score_page(img: np.ndarray) -> bool:
    """Final win/lose scoreboard page after the room ends."""
    banner = img[55:175, 360:920]
    cards = img[230:660, 80:1210]
    share = img[15:80, 1100:1265]
    if banner.size == 0 or cards.size == 0 or share.size == 0:
        return False
    gray = banner.mean(axis=2)
    bright_letters = (gray > 120)
    card_ratio = float((cards.mean(axis=2) > 90).mean())
    return int(bright_letters.sum()) > 6500 and card_ratio > 0.35 and _yellow_pixels(share) > 1200


def has_welfare_popup(img: np.ndarray) -> bool:
    """Lobby 福利回馈 popup."""
    if float(img.mean()) > 125:
        return False
    title = img[55:150, 430:850]
    close = img[130:190, 925:985]
    if title.size == 0 or close.size == 0:
        return False
    title_bright = float((title.mean(axis=2) > 150).mean())
    close_yellow = _yellow_pixels(close)
    return title_bright > 0.28 and close_yellow > 300


def has_ready_button(img: np.ndarray) -> bool:
    """Round lobby/transition bottom-center 准备 button."""
    roi = img[570:655, 690:850]
    if _yellow_pixels(roi) <= 1300:
        return False
    b, g, r = cv2.split(roi)
    mask = (
        (r > 130)
        & (g > 100)
        & (b < 180)
        & ((r.astype(np.int16) - b.astype(np.int16)) > 30)
    ).astype(np.uint8)
    component_count, _labels, stats, _centroids = (
        cv2.connectedComponentsWithStats(mask, connectivity=8)
    )
    button_shape = any(
        110 <= int(width) <= 155
        and 35 <= int(height) <= 85
        and int(area) >= 2500
        and int(area) >= int(width) * int(height) * 0.35
        for _x, _y, width, height, area
        in stats[1:component_count]
    )
    center = roi[20:70, 15:145]
    return button_shape and float(
        (center.mean(axis=2) > 150).mean()
    ) > 0.55


def has_discard_guide(img: np.ndarray) -> bool:
    """Detect the blue dotted discard guide line/text shown on the player's turn."""
    # The prompt has two cyan-blue dots around x≈480 and x≈790 on y≈430.
    # Requiring both dots avoids false positives from the blue table texture.
    hits = 0
    for x, y in ((480, 430), (790, 430)):
        roi = img[max(0, y - 18):y + 18, max(0, x - 18):x + 18]
        if roi.size == 0:
            continue
        b, g, r = cv2.split(roi)
        blue = (b > 120) & (g > 85) & (r < 120) & ((b.astype(np.int16) - r.astype(np.int16)) > 30)
        if int(blue.sum()) > 20:
            hits += 1
    return hits == 2


def choose_bottom_tile(img: np.ndarray) -> tuple[int, int] | None:
    """Choose a conservative bottom-row tile center for discard.

    Prefer the leftmost visible tile on the bottom row. This is a speed/collection
    fallback, not final strategy.
    """
    h, w = img.shape[:2]
    x0 = int(w * HAND_X_FRAC[0])
    x1 = int(w * HAND_X_FRAC[1])
    y0, y1 = BOTTOM_BAND
    strip = img[y0:y1, x0:x1]
    left, right = ss.trim_horizontal(strip, min_col_ratio=0.55)
    if right <= left or right - left < 40:
        return None
    span = right - left
    count = max(1, round(span / 82))
    cells = ss.segment_by_gaps(strip, count)
    if not cells:
        cells = ss.segment_even(strip, count)
    # Avoid far-right discard markers by using the first segment in the detected hand.
    xs, xe = cells[0]
    cx = x0 + (xs + xe) // 2
    cy = (y0 + y1) // 2
    return int(cx), int(cy)


def strategy_melds(type_hints: list[str] | tuple[str, ...]) -> list[Meld]:
    """Build count-correct conservative melds when some tile identities are hidden."""
    dummy = Tile("L", 1)
    melds = []
    for hint in type_hints:
        is_quad = hint in ("pao", "ti", "ti_or_pao", "quad_unknown")
        melds.append(Meld("ti" if is_quad else "wei", (dummy,) * (4 if is_quad else 3)))
    return melds


def logical_meld_tile_count(self_layout: dict) -> int:
    """Count stable physical meld cards without counting the pointer.

    A clear ti/pao contributes four real cards.  A four-slot column containing
    an occluded slot is temporarily pointer-covered and contributes three
    until a clear frame proves the fourth card.
    """
    total = 0
    for column in self_layout.get("columns", []):
        hint = column.get("type_hint")
        visible = int(column.get("visible_slots", 0))
        if hint is None:
            total += visible
        elif hint in ("pao", "ti", "ti_or_pao", "quad_unknown"):
            occupied_states = [
                slot.get("state")
                for slot in column.get("slots", [])
                if slot.get("state") != "empty"
            ]
            total += 3 if "occluded" in occupied_states else 4
        elif visible >= 2:
            total += 3
        else:
            total += visible
    return total


def strategy_hand_quality(hand: dict, self_layout: dict) -> dict:
    """Require a complete, unobscured 15-tile decision state."""
    recognized = hand["top"] + hand["bottom"]
    unknown_count = sum(code == "?" for code, _confidence in recognized)
    min_confidence = min(
        (confidence for _code, confidence in recognized), default=0.0,
    )
    best_confidence_by_code: dict[str, float] = {}
    for code, confidence in recognized:
        best_confidence_by_code[code] = max(
            best_confidence_by_code.get(code, 0.0), confidence,
        )
    unresolved_low_confidence = [
        (code, confidence)
        for code, confidence in recognized
        if confidence < MIN_STRATEGY_TILE_CONFIDENCE
        and best_confidence_by_code.get(code, 0.0)
        < MIN_STRATEGY_TILE_CONFIDENCE
    ]
    meld_tile_count = logical_meld_tile_count(self_layout)
    visible_total = hand["detected_count"] + meld_tile_count
    ambiguous_quad_count = sum(
        int(column.get("visible_slots", 0)) >= 4
        and any(
            slot.get("state") == "occluded"
            for slot in column.get("slots", [])
        )
        for column in self_layout.get("columns", [])
    )
    inferred_quad_count = 0
    missing = 15 - visible_total
    if 0 < missing <= ambiguous_quad_count:
        # The pointer can cover both a real four-card ti/pao and an ordinary
        # triplet.  The complete-hand invariant tells us how many ambiguous
        # columns must contain a real fourth card without guessing which one.
        inferred_quad_count = missing
        meld_tile_count += missing
        visible_total += missing
    reasons = []
    if visible_total != 15:
        reasons.append(f"visible tile total is {visible_total}, expected 15")
    if unknown_count:
        reasons.append(f"{unknown_count} hand tile(s) are unknown")
    if unresolved_low_confidence:
        effective_min_confidence = min(
            confidence for _code, confidence in unresolved_low_confidence
        )
        reasons.append(
            f"minimum tile confidence {effective_min_confidence:.2f} is below "
            f"{MIN_STRATEGY_TILE_CONFIDENCE:.2f}"
        )
    return {
        "strategy_ready": not reasons,
        "visible_total": visible_total,
        "closed_tile_count": hand["detected_count"],
        "meld_tile_count": meld_tile_count,
        "ambiguous_quad_count": ambiguous_quad_count,
        "inferred_occluded_quad_count": inferred_quad_count,
        "unknown_count": unknown_count,
        "min_confidence": round(float(min_confidence), 2),
        "duplicate_supported_low_confidence_count": sum(
            confidence < MIN_STRATEGY_TILE_CONFIDENCE
            and best_confidence_by_code.get(code, 0.0)
            >= MIN_STRATEGY_TILE_CONFIDENCE
            for code, confidence in recognized
        ),
        "threshold": MIN_STRATEGY_TILE_CONFIDENCE,
        "reasons": reasons,
    }


def response_hand_quality(hand: dict, self_layout: dict) -> dict:
    """Validate the 13/14-tile state visible behind a response bar."""
    recognized = hand["top"] + hand["bottom"]
    unknown_count = sum(code == "?" for code, _confidence in recognized)
    min_confidence = min(
        (confidence for _code, confidence in recognized), default=0.0,
    )
    best_confidence_by_code: dict[str, float] = {}
    for code, confidence in recognized:
        best_confidence_by_code[code] = max(
            best_confidence_by_code.get(code, 0.0), confidence,
        )
    unresolved_low_confidence = [
        (code, confidence)
        for code, confidence in recognized
        if confidence < MIN_STRATEGY_TILE_CONFIDENCE
        and best_confidence_by_code.get(code, 0.0) < MIN_STRATEGY_TILE_CONFIDENCE
    ]
    meld_tile_count = logical_meld_tile_count(self_layout)
    visible_total = hand["detected_count"] + meld_tile_count
    reasons = []
    if hand.get("count_is_lower_bound") and visible_total < 14:
        reasons.append("response hand count is only a lower bound")
    if visible_total not in (13, 14):
        reasons.append(
            f"visible tile total is {visible_total}, expected 13 or 14"
        )
    if unknown_count:
        reasons.append(f"{unknown_count} response tile(s) are unknown")
    if unresolved_low_confidence:
        effective_min_confidence = min(
            confidence for _code, confidence in unresolved_low_confidence
        )
        reasons.append(
            f"minimum tile confidence {effective_min_confidence:.2f} is below "
            f"{MIN_STRATEGY_TILE_CONFIDENCE:.2f}"
        )
    return {
        "strategy_ready": not reasons,
        "visible_total": visible_total,
        "closed_tile_count": hand["detected_count"],
        "meld_tile_count": meld_tile_count,
        "unknown_count": unknown_count,
        "count_is_lower_bound": bool(hand.get("count_is_lower_bound")),
        "min_confidence": round(float(min_confidence), 2),
        "duplicate_supported_low_confidence_count": sum(
            confidence < MIN_STRATEGY_TILE_CONFIDENCE
            and best_confidence_by_code.get(code, 0.0)
            >= MIN_STRATEGY_TILE_CONFIDENCE
            for code, confidence in recognized
        ),
        "threshold": MIN_STRATEGY_TILE_CONFIDENCE,
        "reasons": reasons,
    }


def rank_discard_codes(
    hand_codes: list[str],
    bottom_codes: list[str],
    *,
    pao_danger_codes: set[str] | None = None,
    visible_discard_counts: dict[str, int] | None = None,
    visible_public_counts: dict[str, int] | None = None,
    meld_types: list[str] | tuple[str, ...] = (),
) -> list[dict]:
    """Rank bottom-row discards without running the slower Monte Carlo layer."""
    pao_danger_codes = pao_danger_codes or set()
    visible_discard_counts = visible_discard_counts or {}
    visible_public_counts = visible_public_counts or {}
    tiles = parse_many([code for code in hand_codes if code != "?"])
    if len(tiles) < 2:
        return []
    hand = Hand.from_tiles(tiles, strategy_melds(meld_types))
    options = []
    for code in dict.fromkeys(code for code in bottom_codes if code != "?"):
        tile = parse(code)
        if hand.closed[tile] <= 0:
            continue
        after = hand.copy()
        after.remove(tile)
        neighbors = 0.0
        for delta, weight in ((-1, 1.5), (1, 1.5), (-2, 0.7), (2, 0.7)):
            number = tile.num + delta
            if 1 <= number <= 10:
                neighbors += hand.closed[Tile(tile.case, number)] * weight
        other_case = "U" if tile.case == "L" else "L"
        cross_case = hand.closed[Tile(other_case, tile.num)]
        structure = (
            (hand.closed[tile] - 1) * 4.0
            + neighbors
            + cross_case
            + (0.5 if tile.is_red else 0.0)
        )
        after_shanten = shanten(after)
        structural_draw_codes = []
        remaining_structural_draws = 0
        closed_tiles = list(after.closed.elements())
        for draw in ALL_KINDS:
            public_count = int(visible_public_counts.get(draw.code, 0))
            if draw == tile:
                public_count += 1
            remaining = max(
                0,
                DECK_COUNT_PER_KIND - after.closed[draw] - public_count,
            )
            if remaining <= 0:
                continue
            forms_pair = after.closed[draw] >= 1
            completes_group = any(
                first == second == draw
                or is_jvhua((first, second, draw))
                or is_jiao((first, second, draw))
                for first, second in combinations(closed_tiles, 2)
            )
            if forms_pair or completes_group:
                structural_draw_codes.append(draw.code)
                remaining_structural_draws += remaining
        discard_cost = (
            structure - STRUCTURAL_DRAW_WEIGHT * remaining_structural_draws
        )
        options.append({
            "code": code,
            "shanten_after": after_shanten,
            "structural_draw_codes": structural_draw_codes,
            "remaining_structural_draws": remaining_structural_draws,
            # Compatibility aliases for existing panel/debug consumers.
            "improving_codes": structural_draw_codes,
            "remaining_improving_draws": remaining_structural_draws,
            "structure_strength": round(structure, 2),
            "discard_cost": round(discard_cost, 2),
            "pao_danger": code in pao_danger_codes,
            "visible_discard_count": visible_discard_counts.get(code, 0),
        })
    options.sort(key=lambda option: (
        option["shanten_after"],
        option["pao_danger"],
        -option["visible_discard_count"],
        option["discard_cost"],
        option["code"],
    ))
    return options


def evaluate_peng_claim(
    hand_codes: list[str],
    offered_code: str | None = None,
    meld_types: list[str] | tuple[str, ...] = (),
) -> dict:
    """Take a peng only when the offered pair strictly improves shanten."""
    parsed = parse_many([code for code in hand_codes if code != "?"])
    counts = Counter(parsed)
    if offered_code:
        offered_tile = parse(offered_code)
        pair_tiles = [offered_tile] if counts[offered_tile] == 2 else []
    else:
        pair_tiles = [tile for tile, count in counts.items() if count == 2]
    if len(pair_tiles) != 1:
        return {
            "take": False,
            "tile": None,
            "reason": "offered peng pair is unavailable or ambiguous",
        }
    tile = pair_tiles[0]
    hand = Hand.from_tiles(parsed, strategy_melds(meld_types))
    before = shanten(hand)
    after_hand = hand.copy()
    after_hand.remove(tile)
    after_hand.remove(tile)
    after_hand.melds.append(Meld("peng", (tile,) * 3))
    after = shanten(after_hand)
    take = before > 0 and after < before
    return {
        "take": take,
        "tile": tile.code,
        "shanten_before": before,
        "shanten_after": after,
        "reason": (
            "unique pair and peng strictly improves shanten"
            if take else "preserve current hand or tenpai"
        ),
    }


def evaluate_chi_claim(
    hand_codes: list[str],
    offered_code: str | None,
    meld_types: list[str] | tuple[str, ...] = (),
) -> dict:
    """Take chi when the best legal support pair strictly improves shanten."""
    if not offered_code:
        return {"take": False, "offered_tile": None, "reason": "offered tile unknown"}
    parsed = parse_many([code for code in hand_codes if code != "?"])
    offered = parse(offered_code)
    options = {}
    for first_index, second_index in combinations(range(len(parsed)), 2):
        support = (parsed[first_index], parsed[second_index])
        triple = (offered, *support)
        if not (is_jvhua(triple) or is_jiao(triple)):
            continue
        key = tuple(sorted(tile.code for tile in support))
        options[key] = support
    if not options:
        return {
            "take": False,
            "offered_tile": offered_code,
            "option_count": 0,
            "reason": "no legal chi support pair is available",
        }
    hand = Hand.from_tiles(parsed, strategy_melds(meld_types))
    before = shanten(hand)
    ranked = []
    for support in options.values():
        after_hand = hand.copy()
        for tile in support:
            after_hand.remove(tile)
        meld_type = (
            "chi_jvhua"
            if is_jvhua((offered, *support)) else "chi_jiao"
        )
        after_hand.melds.append(Meld(meld_type, (offered, *support)))
        after = shanten(after_hand)
        closed_counts = Counter(after_hand.closed)
        remaining_draws = 0
        for case in ("L", "U"):
            for number in range(1, 11):
                tile = Tile(case, number)
                drawn = after_hand.copy()
                drawn.add(tile)
                if shanten(drawn) < after:
                    remaining_draws += max(0, 4 - closed_counts[tile])
        ranked.append({
            "support_tiles": [tile.code for tile in support],
            "meld_type": meld_type,
            "shanten_after": after,
            "remaining_improving_draws": remaining_draws,
        })
    ranked.sort(key=lambda item: (
        item["shanten_after"],
        -item["remaining_improving_draws"],
        item["support_tiles"],
    ))
    selected = ranked[0]
    take = before > 0 and selected["shanten_after"] < before
    return {
        "take": take,
        "offered_tile": offered_code,
        "support_tiles": selected["support_tiles"],
        "meld_type": selected["meld_type"],
        "option_count": len(ranked),
        "shanten_before": before,
        "shanten_after": selected["shanten_after"],
        "option_evaluations": ranked,
        "reason": (
            "best legal chi option strictly improves shanten"
            if take else "preserve current hand or tenpai"
        ),
    }


def evaluate_chi_choice_options(
    hand_codes: list[str],
    options: list[dict],
    meld_types: list[str] | tuple[str, ...] = (),
    prior_claim_codes: list[str] | tuple[str, ...] = (),
) -> dict:
    """Choose the concrete chi combination after the client expands it."""
    parsed = parse_many([code for code in hand_codes if code != "?"])
    hand = Hand.from_tiles(parsed, strategy_melds(meld_types))
    inherited_claim = None
    if len(prior_claim_codes) == 3:
        claimed = parse_many(list(prior_claim_codes))
        offered, first, second = claimed
        remaining = list(parsed)
        try:
            remaining.remove(first)
            remaining.remove(second)
        except ValueError:
            pass
        else:
            triple = (offered, first, second)
            if is_jvhua(triple) or is_jiao(triple):
                meld_type = "chi_jvhua" if is_jvhua(triple) else "chi_jiao"
                hand = Hand.from_tiles(remaining, strategy_melds(meld_types))
                hand.melds.append(Meld(meld_type, triple))
                parsed = remaining
                inherited_claim = {
                    "codes": [tile.code for tile in claimed],
                    "support_tiles": [first.code, second.code],
                    "meld_type": meld_type,
                }
    before = shanten(hand)
    ranked = []
    for option in options:
        tiles = option.get("tiles") or []
        codes = [tile.get("code") for tile in tiles]
        confidences = [float(tile.get("confidence", 0.0)) for tile in tiles]
        if len(codes) != 3 or any(not code or code == "?" for code in codes):
            continue
        if min(confidences, default=0.0) < 0.65:
            continue
        variants = []
        for mask in range(8):
            resolved_codes = []
            for index, code in enumerate(codes):
                if mask & (1 << index):
                    code = ("U" if code.startswith("L") else "L") + code[1:]
                resolved_codes.append(code)
            try:
                triple = tuple(parse(code) for code in resolved_codes)
            except (TypeError, ValueError):
                continue
            if is_jvhua(triple) or is_jiao(triple):
                variants.append((mask.bit_count(), resolved_codes, triple))
        if not variants:
            continue
        _flip_count, codes, triple = min(variants, key=lambda item: item[0])
        offered, first, second = triple
        available = Counter(parsed)
        resolved_support = []
        for support in (first, second):
            if available[support] > 0:
                resolved = support
            else:
                alternate = Tile(
                    "U" if support.case == "L" else "L", support.num,
                )
                resolved = alternate if available[alternate] > 0 else None
            if resolved is None:
                break
            available[resolved] -= 1
            resolved_support.append(resolved)
        if len(resolved_support) != 2:
            continue
        after_hand = hand.copy()
        after_hand.remove(resolved_support[0])
        after_hand.remove(resolved_support[1])
        meld_type = "chi_jvhua" if is_jvhua(triple) else "chi_jiao"
        after_hand.melds.append(Meld(meld_type, triple))
        after = shanten(after_hand)
        improving_codes = []
        remaining_draws = 0
        closed_counts = Counter(after_hand.closed)
        for case in ("L", "U"):
            for number in range(1, 11):
                tile = Tile(case, number)
                drawn = after_hand.copy()
                drawn.add(tile)
                if shanten(drawn) < after:
                    improving_codes.append(tile.code)
                    remaining_draws += max(0, 4 - closed_counts[tile])
        ranked.append({
            "index": int(option.get("index", len(ranked))),
            "point": option.get("point"),
            "tiles": codes,
            "offered_tile": codes[0],
            "support_tiles": codes[1:],
            "resolved_hand_support_tiles": [
                tile.code for tile in resolved_support
            ],
            "meld_type": meld_type,
            "shanten_before": before,
            "shanten_after": after,
            "improving_codes": improving_codes,
            "remaining_improving_draws": remaining_draws,
            "prior_claim": inherited_claim,
        })
    ranked.sort(key=lambda item: (
        item["shanten_after"],
        -item["remaining_improving_draws"],
        item["resolved_hand_support_tiles"],
        item["index"],
    ))
    if not ranked:
        fallback = (
            next(
                (option for option in options if option.get("point")), None,
            )
            if len(options) == 1 else None
        )
        return {
            "status": "recommendation" if fallback else "needs_review",
            "take": bool(fallback),
            "selected_index": fallback.get("index") if fallback else None,
            "point": fallback.get("point") if fallback else None,
            "reason": (
                "choose the first visible client-validated chi option"
                if fallback
                else "multiple chi options are not clear enough to rank"
                if len(options) > 1
                else "no readable chi option is available"
            ),
            "ranked_options": [],
        }
    selected = ranked[0]
    return {
        "status": "recommendation",
        "take": True,
        "selected_index": selected["index"],
        "point": selected["point"],
        "offered_tile": selected["offered_tile"],
        "support_tiles": selected["support_tiles"],
        "meld_type": selected["meld_type"],
        "shanten_before": selected["shanten_before"],
        "shanten_after": selected["shanten_after"],
        "remaining_improving_draws": selected["remaining_improving_draws"],
        "prior_claim": inherited_claim,
        "reason": "select the chi option with the best shanten and draw capacity",
        "ranked_options": ranked,
    }


def evaluate_response_interest(
    hand_codes: list[str],
    offered_code: str | None,
    meld_types: list[str] | tuple[str, ...] = (),
) -> dict:
    """Decide whether a seat must wait for the real response bar."""
    if not offered_code:
        return {"hold": True, "reason": "offered tile is unknown"}
    hand = Hand.from_tiles(
        parse_many([code for code in hand_codes if code != "?"]),
        strategy_melds(meld_types),
    )
    offered = parse(offered_code)
    if can_win(hand, offered):
        return {"hold": True, "reason": "possible hu"}
    peng = evaluate_peng_claim(hand_codes, offered_code, meld_types)
    if peng.get("take"):
        return {"hold": True, "reason": "profitable peng", "peng": peng}
    chi = evaluate_chi_claim(hand_codes, offered_code, meld_types)
    if chi.get("take"):
        return {"hold": True, "reason": "profitable chi", "chi": chi}
    return {"hold": False, "reason": "no hu or improving claim"}


def fast_response_interest(
    img: np.ndarray,
    offered_code: str | None,
    templates: dict | None = None,
) -> dict:
    """Use an unobscured pre-discard hand to safely pre-plan a pass."""
    if not offered_code:
        return {"hold": True, "reason": "offered tile is unknown"}
    templates = templates if templates is not None else hand_reader.load_templates()
    hand = hand_reader.read_hand_image(img, templates)
    self_layout = detect_meld_pile_layouts(img, templates)["self"]
    quality = response_hand_quality(hand, self_layout)
    if not quality["strategy_ready"]:
        return {
            "hold": True,
            "reason": "; ".join(quality["reasons"]),
            "detected_count": hand["detected_count"],
            "hand_quality": quality,
        }
    trusted_codes = [
        code for code, _confidence in hand["top"] + hand["bottom"]
    ]
    meld_types = [
        column["type_hint"] for column in self_layout["columns"]
    ]
    decision = evaluate_response_interest(
        trusted_codes, offered_code, meld_types,
    )
    decision["detected_count"] = hand["detected_count"]
    decision["hand_quality"] = quality
    return decision


def latest_discard_code(*, max_age: float = 120.0) -> str | None:
    decisions = sorted(
        COLLECT.glob("*-discard-decision.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not decisions or time.time() - decisions[0].stat().st_mtime > max_age:
        return None
    try:
        return json.loads(decisions[0].read_text(encoding="utf-8")).get("code")
    except (OSError, ValueError):
        return None


def choose_chi_response(
    img: np.ndarray,
    offered_code: str | None = None,
    templates: dict | None = None,
) -> dict:
    templates = templates if templates is not None else hand_reader.load_templates()
    hand = hand_reader.read_hand_image(img, templates, action_bar=True)
    self_layout = detect_meld_pile_layouts(img, templates)["self"]
    decision = choose_chi_response_state(hand, self_layout, offered_code)
    if (
        decision.get("status") == "recommendation"
        and decision.get("take") is True
    ):
        hand_receipt = strict_claim_hand_receipt(hand)
        if hand_receipt is not None:
            decision["strict_claim_hand_receipt"] = hand_receipt
    return decision


def choose_chi_response_state(
    hand: dict,
    self_layout: dict,
    offered_code: str | None = None,
) -> dict:
    return _action_policy.choose_chi_response_state(
        hand, self_layout, offered_code,
    )


def choose_peng_response(
    img: np.ndarray,
    offered_code: str | None = None,
    templates: dict | None = None,
) -> dict:
    templates = templates if templates is not None else hand_reader.load_templates()
    hand = hand_reader.read_hand_image(img, templates, action_bar=True)
    self_layout = detect_meld_pile_layouts(img, templates)["self"]
    return choose_peng_response_state(hand, self_layout, offered_code)


def choose_peng_response_state(
    hand: dict,
    self_layout: dict,
    offered_code: str | None = None,
) -> dict:
    return _action_policy.choose_peng_response_state(
        hand, self_layout, offered_code,
    )


def _column_receipt_summary(column: dict) -> dict:
    occupied_states = [
        str(slot.get("state"))
        for slot in column.get("slots", [])
        if slot.get("state") != "empty"
    ]
    hint = str(column.get("type_hint") or "")
    visible_slots = int(column.get("visible_slots", 0))
    return {
        "x": int(column.get("x", 0)),
        "visible_slots": visible_slots,
        "type_hint": hint,
        "occupied_states": occupied_states,
        "proven_non_occluded_quad": bool(
            hint in {"pao", "ti", "ti_or_pao", "quad_unknown"}
            and visible_slots == 4
            and len(occupied_states) == 4
            and "occluded" not in occupied_states
        ),
    }


def _strict_discard_receipt_context(
    hand: dict,
    pile_layouts: dict,
    decision: dict,
) -> dict | None:
    quality = decision.get("hand_quality") or {}
    if (
        decision.get("status") != "recommendation"
        or decision.get("decision_mode") != "strict"
        or decision.get("strategy_ready") is not True
        or quality.get("strategy_ready") is not True
        or quality.get("unknown_count") != 0
    ):
        return None
    top = list(hand.get("top") or [])
    bottom = list(hand.get("bottom") or [])
    positions = hand.get("positions") or {}
    top_positions = list(positions.get("top") or [])
    bottom_positions = list(positions.get("bottom") or [])
    selected_index = decision.get("bottom_index")
    if (
        len(top) != len(top_positions)
        or len(bottom) != len(bottom_positions)
        or not isinstance(selected_index, int)
        or isinstance(selected_index, bool)
        or not 0 <= selected_index < len(bottom)
        or bottom[selected_index][0] != decision.get("code")
    ):
        return None

    def tile_rows(
        tiles: list[tuple[str, float]],
        tile_positions: list[dict],
    ) -> list[dict] | None:
        rows = []
        for (code, confidence), position in zip(
            tiles, tile_positions, strict=False,
        ):
            try:
                parsed = parse(str(code)).code
                bbox = {
                    "x": int(position["x"]),
                    "y": int(position["y"]),
                    "w": int(position["w"]),
                    "h": int(position["h"]),
                }
            except (KeyError, TypeError, ValueError):
                return None
            if (
                parsed != code
                or float(confidence) < MIN_STRATEGY_TILE_CONFIDENCE
                or bbox["w"] <= 0
                or bbox["h"] <= 0
            ):
                return None
            rows.append({
                "code": code,
                "confidence": round(float(confidence), 4),
                "bbox": bbox,
            })
        return rows

    top_tiles = tile_rows(top, top_positions)
    bottom_tiles = tile_rows(bottom, bottom_positions)
    if top_tiles is None or bottom_tiles is None:
        return None
    self_layout = pile_layouts.get("self") or {}
    columns = [
        _column_receipt_summary(column)
        for column in self_layout.get("columns", [])
    ]
    return {
        "schema": "mayou.strict-discard-receipt-context.v1",
        "top_tiles": top_tiles,
        "bottom_tiles": bottom_tiles,
        "selected_code": decision.get("code"),
        "selected_bottom_index": selected_index,
        "selected_point": list(decision.get("point") or []),
        "closed_tile_count": quality.get("closed_tile_count"),
        "meld_tile_count": quality.get("meld_tile_count"),
        "self_column_count": int(self_layout.get("column_count", 0)),
        "self_columns": columns,
    }


def _enforce_discard_execution_invariant(decision: dict) -> dict:
    """Never turn a recognition fallback into a worse-shanten discard.

    The ranked first option remains the policy selection. A different
    clickable identity may be used only on the same shanten frontier, and the
    override is made explicit in every queued execution record.
    """
    ranked = list(decision.get("ranked_options") or [])
    selected = next(
        (option for option in ranked if option.get("selected")),
        ranked[0] if ranked else None,
    )
    selected_code = (selected or {}).get("code")
    selected_shanten = (selected or {}).get("shanten_after")
    candidate_code = decision.get("code")
    candidate = next(
        (
            option for option in ranked
            if option.get("code") == candidate_code
        ),
        None,
    )
    candidate_shanten = (candidate or {}).get("shanten_after")
    annotated = {
        **decision,
        "profile_selected_code": selected_code,
        "executed_code": candidate_code,
        "selected_shanten": selected_shanten,
        "executed_shanten": candidate_shanten,
        "override_reason": (
            None
            if candidate_code in (None, selected_code)
            else "rank1_unavailable_same_shanten_fallback"
        ),
    }
    if candidate_code is None or selected_code in (None, candidate_code):
        return annotated
    try:
        crosses_shanten = int(candidate_shanten) > int(selected_shanten)
    except (TypeError, ValueError):
        crosses_shanten = True
    if not crosses_shanten:
        return annotated
    return {
        **annotated,
        "point": None,
        "code": None,
        "executed_code": None,
        "rejected_execution_code": candidate_code,
        "status": "needs_review",
        "strategy_ready": False,
        "override_reason": "blocked_worse_shanten_execution_candidate",
        "reason": (
            "execution invariant blocked a fallback outside the policy "
            "selection's minimum-shanten frontier"
        ),
    }


def _remap_profile_selected_duplicate_bottom(
    hand: dict,
    decision: dict,
) -> dict:
    """Recover the policy-selected tile from duplicate-supported evidence.

    A low absolute template score can make the engine skip the selected
    bottom copy even when another visible copy proves the same identity.  Do
    not fall through to a different shanten frontier: remap only the ranked
    profile winner, with a strong local margin and an independent
    strategy-confidence duplicate.
    """
    ranked = list(decision.get("ranked_options") or [])
    selected = next(
        (option for option in ranked if option.get("selected")),
        ranked[0] if ranked else None,
    )
    selected_code = (selected or {}).get("code")
    if (
        not isinstance(selected_code, str)
        or not selected_code
        or decision.get("code") == selected_code
        or (decision.get("hand_quality") or {}).get("strategy_ready") is not True
        or int(
            (decision.get("hand_quality") or {}).get(
                "duplicate_supported_low_confidence_count",
                0,
            )
        ) < 1
    ):
        return decision

    independent_support = any(
        code == selected_code
        and float(confidence) >= MIN_STRATEGY_TILE_CONFIDENCE
        for code, confidence in hand.get("top") or []
    )
    if not independent_support:
        return decision

    candidates = []
    bottom = list(hand.get("bottom") or [])
    positions = list((hand.get("positions") or {}).get("bottom") or [])
    if len(bottom) != len(positions):
        return decision
    for index, ((code, confidence), position) in enumerate(
        zip(bottom, positions, strict=True),
    ):
        recognition = position.get("recognition") or {}
        margin = recognition.get("margin")
        if (
            code != selected_code
            or float(confidence) < MIN_PROFILE_SELECTED_REMAP_CONFIDENCE
            or recognition.get("best_code") != selected_code
            or bool(recognition.get("ambiguous", False))
            or not isinstance(margin, (int, float))
            or float(margin) < MIN_PROFILE_SELECTED_REMAP_MARGIN
        ):
            continue
        point = (
            int(position["x"] + position["w"] / 2),
            int(position["y"] + position["h"] / 2),
        )
        if not (200 <= point[0] <= 950 and 610 <= point[1] <= 710):
            continue
        candidates.append((float(confidence), index, point, position))
    if not candidates:
        return decision

    confidence, index, point, position = max(candidates, key=lambda row: row[0])
    return {
        **decision,
        "point": point,
        "code": selected_code,
        "confidence": round(confidence, 2),
        "bottom_index": index,
        "status": "recommendation",
        "decision_mode": "strict_duplicate_supported_selected_remap",
        "selected_tile_evidence": {
            "position_key": position.get("position_key"),
            "point": point,
            "code": selected_code,
            "confidence": round(confidence, 4),
            "best_code": selected_code,
            "runner_up_code": (
                position.get("recognition") or {}
            ).get("runner_up_code"),
            "runner_up_confidence": (
                position.get("recognition") or {}
            ).get("runner_up_confidence"),
            "margin": (position.get("recognition") or {}).get("margin"),
            "ambiguous": False,
            "identity_source": "independent_visible_duplicate",
        },
        "reason": (
            "profile-selected bottom identity restored from a strong local "
            "match plus an independent strategy-confidence duplicate"
        ),
    }


def _recover_baseline_opening_badge_tile(
    img: np.ndarray,
    templates: dict,
    hand: dict,
    pile_layouts: dict,
    discard_piles: dict,
) -> dict:
    """Resolve one opening-only top badge using an independent duplicate.

    This is deliberately outside the shared reader. Post-claim hands must keep
    using their event-bound receipt paths; only a zero-public, zero-meld
    opening guide can use this current-frame recovery.
    """
    if (
        not detect_actions(img).discard_guide
        or _opening_guide_layouts_have_public_progress(pile_layouts)
    ):
        return hand
    discard_public_progress = any(
        int((discard_piles.get(seat) or {}).get("detected_count", 0)) != 0
        for seat in ("self", "left", "right")
    ) or (
        int((discard_piles.get("top") or {}).get("detected_count", 0)) != 0
        and not _opening_guide_top_discard_is_hud_text(img, discard_piles)
    )
    if discard_public_progress:
        return hand

    top = list(hand.get("top") or [])
    top_positions = list((hand.get("positions") or {}).get("top") or [])
    bottom = list(hand.get("bottom") or [])
    unknown_indexes = [
        index for index, (code, _confidence) in enumerate(top)
        if code == "?"
    ]
    if (
        len(top) not in (5, 6)
        or len(bottom) not in (9, 10)
        or len(top) + len(bottom) != 15
        or len(top_positions) != len(top)
        or unknown_indexes != [len(top) - 1]
    ):
        return hand

    index = unknown_indexes[0]
    position = top_positions[index]
    recognition = position.get("recognition") or {}
    candidates = tuple(
        (str(item.get("code")), float(item.get("confidence", 0.0)))
        for item in recognition.get("candidates") or []
        if item.get("code")
    )
    raw = hand_reader.MatchResult(
        code=str(recognition.get("best_code") or "?"),
        score=float(recognition.get("confidence", 0.0)),
        runner_up_code=recognition.get("runner_up_code"),
        runner_up_score=float(recognition.get("runner_up_confidence", 0.0)),
        margin=float(recognition.get("margin", 0.0)),
        ambiguous=True,
        context=str(recognition.get("context") or "hand"),
        candidates=candidates,
    )
    try:
        x = int(position["x"])
        y = int(position["y"])
        width = int(position["w"])
        height = int(position["h"])
    except (KeyError, TypeError, ValueError):
        return hand
    cell = img[y:y + height, x:x + width]
    resolved = hand_reader._red_badge_masked_top_result(
        cell,
        templates,
        raw,
        template_contexts=("hand_top", "hand"),
    )
    if resolved.ambiguous:
        return hand
    independent_duplicate = max(
        (
            float(confidence)
            for code, confidence in bottom
            if code == resolved.code
        ),
        default=0.0,
    )
    if independent_duplicate < MIN_STRATEGY_TILE_CONFIDENCE:
        return hand

    top[index] = (resolved.code, round(float(resolved.score), 2))
    evidence = resolved.evidence()
    evidence.update({
        "opening_badge_masked": True,
        "independent_duplicate_confidence": round(independent_duplicate, 4),
    })
    position["recognition"] = evidence
    hand["top"] = top
    hand["codes"] = [code for code, _confidence in top + bottom]
    position_key = position.get("position_key")
    for observation in hand.get("observations") or []:
        if observation.get("position_key") == position_key:
            observation.update(evidence)
    hand["opening_badge_recovery"] = {
        "position_key": position_key,
        "code": resolved.code,
        "confidence": round(float(resolved.score), 4),
        "independent_duplicate_confidence": round(independent_duplicate, 4),
        "scope": "zero_public_zero_meld_opening_guide",
    }
    return hand


def choose_strategy_discard(
    img: np.ndarray,
    additional_pao_danger_codes: set[str] | None = None,
    *,
    recent_claim_floor: dict | None = None,
    pao_upgrade_receipt: dict | None = None,
    opening_guide_memory: dict | None = None,
    opening_guide_identity: tuple[str | None, int | None] | None = None,
    frame_token: str | None = None,
    strategy_profile: str = _action_policy.BASELINE_STRATEGY_PROFILE,
) -> dict | None:
    templates = hand_reader.load_templates()
    hand = hand_reader.read_hand_image(img, templates)
    pile_layouts = detect_meld_pile_layouts(img, templates)
    discard_piles = detect_discard_piles(img, templates)
    if (
        strategy_profile == _action_policy.BASELINE_STRATEGY_PROFILE
        and recent_claim_floor is None
        and pao_upgrade_receipt is None
    ):
        hand = _recover_baseline_opening_badge_tile(
            img,
            templates,
            hand,
            pile_layouts,
            discard_piles,
        )
    decision = choose_strategy_discard_state(
        hand,
        pile_layouts,
        discard_piles,
        additional_pao_danger_codes=additional_pao_danger_codes,
        strategy_profile=strategy_profile,
    )
    if hand.get("opening_badge_recovery") is not None:
        decision["opening_badge_recovery"] = hand["opening_badge_recovery"]
    decision = _remap_profile_selected_duplicate_bottom(hand, decision)
    receipt_context = _strict_discard_receipt_context(
        hand,
        pile_layouts,
        decision,
    )
    if receipt_context is not None:
        decision["strict_discard_receipt"] = receipt_context
    if strategy_profile != _action_policy.BASELINE_STRATEGY_PROFILE:
        return _enforce_discard_execution_invariant(decision)
    if recent_claim_floor is not None:
        inferred = baseline_recent_claim_discard_fallback(
            hand,
            pile_layouts,
            discard_piles,
            decision,
            recent_claim_floor,
            additional_pao_danger_codes=additional_pao_danger_codes,
        )
        if inferred.get("point") is not None:
            return _enforce_discard_execution_invariant(inferred)
    if pao_upgrade_receipt is not None:
        inferred = baseline_pao_upgrade_discard_fallback(
            hand,
            pile_layouts,
            discard_piles,
            decision,
            pao_upgrade_receipt,
            additional_pao_danger_codes=additional_pao_danger_codes,
        )
        if inferred.get("point") is not None:
            return _enforce_discard_execution_invariant(inferred)
    if (
        recent_claim_floor is None
        and opening_guide_memory is not None
        and opening_guide_identity is not None
    ):
        opening_recovery = baseline_opening_guide_pointer_fallback(
            img,
            hand,
            pile_layouts,
            discard_piles,
            decision,
            memory=opening_guide_memory,
            identity=opening_guide_identity,
            frame_token=frame_token,
        )
        if opening_recovery.get("point") is not None:
            return _enforce_discard_execution_invariant(opening_recovery)
    return _enforce_discard_execution_invariant(baseline_partial_discard_fallback(
        hand,
        decision,
        recent_claim_floor=recent_claim_floor,
        img=img,
        pile_layouts=pile_layouts,
        discard_piles=discard_piles,
        additional_pao_danger_codes=additional_pao_danger_codes,
        frame_token=frame_token,
    ))


def choose_strategy_discard_state(
    hand: dict,
    pile_layouts: dict,
    discard_piles: dict,
    *,
    additional_pao_danger_codes: set[str] | None = None,
) -> dict:
    """Choose a discard from already recognized state without re-reading pixels."""
    strategy_signals = pile_strategy_signals(pile_layouts, discard_piles)
    combined_pao_danger = set(strategy_signals["pao_danger_tiles"])
    combined_pao_danger.update(additional_pao_danger_codes or set())
    strategy_signals["local_pao_danger_tiles"] = list(
        strategy_signals["pao_danger_tiles"]
    )
    strategy_signals["pao_danger_tiles"] = sorted(combined_pao_danger)
    hand_quality = strategy_hand_quality(hand, pile_layouts["self"])
    meld_types = [
        column["type_hint"] for column in pile_layouts["self"]["columns"]
    ]
    bottom_codes = [code for code, _confidence in hand["bottom"]]
    trusted_codes = [code for code, _confidence in hand["top"] + hand["bottom"]]
    degraded_mode = bool(
        not hand_quality["strategy_ready"]
        and hand_quality["visible_total"] in (15, 16)
        and hand_quality["unknown_count"] == 0
    )
    if not hand_quality["strategy_ready"] and not degraded_mode:
        return {
            "point": None,
            "code": None,
            "confidence": 0.0,
            "strategy_ready": False,
            "status": "needs_review",
            "hand_codes": hand["codes"],
            "trusted_codes": [],
            "detected_count": hand["detected_count"],
            "unknown_count": hand["codes"].count("?"),
            "ranked_options": [],
            "hand_quality": hand_quality,
            "meld_pile_layouts": pile_layouts,
            "discard_piles": discard_piles,
            "strategy_signals": strategy_signals,
            "reason": "; ".join(hand_quality["reasons"]),
        }
    ranked = rank_discard_codes(
        trusted_codes,
        bottom_codes,
        pao_danger_codes=combined_pao_danger,
        visible_discard_counts=strategy_signals["visible_discard_counts"],
        visible_public_counts=strategy_signals["visible_public_counts"],
        meld_types=meld_types,
    )
    candidate_threshold = (
        MIN_DEGRADED_TILE_CONFIDENCE
        if degraded_mode else MIN_STRATEGY_TILE_CONFIDENCE
    )
    bottom_rows = list(zip(hand["bottom"], hand["positions"]["bottom"]))
    for option in ranked:
        candidates = [
            (index, confidence, position)
            for index, ((code, confidence), position) in enumerate(bottom_rows)
            if code == option["code"]
            and confidence >= candidate_threshold
        ]
        if not candidates:
            continue
        index, confidence, position = max(candidates, key=lambda row: row[1])
        point = (
            int(position["x"] + position["w"] / 2),
            int(position["y"] + position["h"] / 2),
        )
        return {
            "point": point,
            "code": option["code"],
            "confidence": round(float(confidence), 2),
            "strategy_ready": True,
            "status": "recommendation",
            "decision_mode": (
                "degraded_quad_turn"
                if degraded_mode and hand_quality["visible_total"] == 16
                else "degraded_complete_hand" if degraded_mode else "strict"
            ),
            "bottom_index": index,
            "hand_codes": hand["codes"],
            "trusted_codes": trusted_codes,
            "detected_count": hand["detected_count"],
            "unknown_count": hand["codes"].count("?"),
            "ranked_options": ranked,
            "hand_quality": hand_quality,
            "meld_pile_layouts": pile_layouts,
            "discard_piles": discard_piles,
            "strategy_signals": strategy_signals,
            "reason": (
                "complete hand with no unknown tiles; use degraded confidence "
                "fallback and collect for audit"
                if degraded_mode else
                "minimize shanten, avoid pao danger, prefer exposed dead tiles, "
                "then balance weak structure against live public draw capacity"
            ),
        }
    return {
        "point": None,
        "code": None,
        "confidence": 0.0,
        "strategy_ready": False,
        "status": "needs_review",
        "hand_codes": hand["codes"],
        "trusted_codes": trusted_codes,
        "detected_count": hand["detected_count"],
        "unknown_count": hand["codes"].count("?"),
        "ranked_options": ranked,
        "hand_quality": hand_quality,
        "meld_pile_layouts": pile_layouts,
        "discard_piles": discard_piles,
        "strategy_signals": strategy_signals,
        "reason": "no bottom tile reached the strategy confidence threshold",
    }


# Keep the pixel/ADB adapter API stable while making the engine module the
# single runtime owner of recognized-state strategy.
strategy_melds = _action_policy.strategy_melds
logical_meld_tile_count = _action_policy.logical_meld_tile_count
strategy_hand_quality = _action_policy.strategy_hand_quality
response_hand_quality = _action_policy.response_hand_quality
rank_discard_codes = _action_policy.rank_discard_codes
evaluate_peng_claim = _action_policy.evaluate_peng_claim
evaluate_chi_claim = _action_policy.evaluate_chi_claim
evaluate_chi_choice_options = _action_policy.evaluate_chi_choice_options
evaluate_bi_choice_options = _action_policy.evaluate_bi_choice_options
choose_chi_response_state = _action_policy.choose_chi_response_state
choose_peng_response_state = _action_policy.choose_peng_response_state
choose_strategy_discard_state = _action_policy.choose_strategy_discard_state


def baseline_recent_claim_discard_fallback(
    hand: dict,
    pile_layouts: dict,
    discard_piles: dict,
    decision: dict,
    recent_claim_floor: dict,
    *,
    additional_pao_danger_codes: set[str] | None = None,
) -> dict:
    """Bridge the brief visual gap after an event-confirmed chi or peng.

    The inference is baseline-only and can only repair the meld count. Closed
    tiles still need an exact, high-confidence read before strategy may act.
    """
    if (
        decision.get("point") is not None
        or decision.get("status") != "needs_review"
    ):
        return decision
    quality = decision.get("hand_quality") or {}
    reasons = list(quality.get("reasons") or [])
    if (
        len(reasons) != 1
        or "visible tile total is" not in reasons[0]
    ):
        return decision
    meld_tile_floor = recent_claim_floor.get("meld_tile_floor")
    group_floor = recent_claim_floor.get("group_floor")
    detected_count = hand.get("detected_count")
    if (
        not isinstance(meld_tile_floor, int)
        or isinstance(meld_tile_floor, bool)
        or not isinstance(group_floor, int)
        or isinstance(group_floor, bool)
        or not isinstance(detected_count, int)
        or isinstance(detected_count, bool)
        or detected_count + meld_tile_floor != 15
        or not 1 <= group_floor <= 4
    ):
        return decision

    self_layout = pile_layouts.get("self") or {}
    visual_meld_count = logical_meld_tile_count(self_layout)
    visual_columns = list(self_layout.get("columns") or [])
    if (
        visual_meld_count >= meld_tile_floor
        or len(visual_columns) > group_floor
    ):
        return decision

    expected_quad_count = meld_tile_floor - 3 * group_floor
    if not 0 <= expected_quad_count <= group_floor:
        return decision
    columns = [dict(column) for column in visual_columns]
    while len(columns) < group_floor:
        columns.append({
            "x": f"recent-claim-{len(columns)}",
            "visible_slots": 3,
            "face_count": 0,
            "back_count": 0,
            "type_hint": "recent_claim",
            "same_tile_group": False,
            "group_size": 3,
            "visible_tiles": [],
            "identity_candidates": [],
            "slots": [],
            "inferred_from_recent_claim": True,
        })

    quad_hints = {"pao", "ti", "ti_or_pao", "quad_unknown"}
    quad_indices = [
        index
        for index, column in enumerate(columns)
        if column.get("type_hint") in quad_hints
    ][:expected_quad_count]
    for index in range(max(0, group_floor - 1)):
        if len(quad_indices) >= expected_quad_count:
            break
        if index not in quad_indices:
            quad_indices.append(index)
    if len(quad_indices) != expected_quad_count:
        return decision

    normalized_columns = []
    for index, column in enumerate(columns):
        normalized = dict(column)
        normalized["inferred_from_recent_claim"] = True
        if index in quad_indices:
            normalized.update({
                "visible_slots": 4,
                "group_size": 4,
                "type_hint": "quad_unknown",
                "slots": [],
            })
        else:
            normalized.update({
                "visible_slots": 3,
                "group_size": 3,
            })
            if (
                normalized.get("type_hint") in quad_hints
                or not normalized.get("type_hint")
            ):
                normalized["type_hint"] = "recent_claim"
        normalized_columns.append(normalized)

    inferred_layouts = dict(pile_layouts)
    inferred_layouts["self"] = {
        **self_layout,
        "column_count": group_floor,
        "columns": normalized_columns,
        "recent_claim_floor_applied": True,
    }
    inferred = choose_strategy_discard_state(
        hand,
        inferred_layouts,
        discard_piles,
        additional_pao_danger_codes=additional_pao_danger_codes,
    )
    if (
        inferred.get("point") is None
        or inferred.get("decision_mode") != "strict"
    ):
        return decision
    return {
        **inferred,
        "decision_mode": "baseline_recent_claim_meld_floor",
        "base_decision_mode": "strict",
        "baseline_progress_safe": True,
        "recent_claim_inference": {
            **{
                key: value
                for key, value in recent_claim_floor.items()
                if not key.startswith("_")
            },
            "visual_meld_tile_count": visual_meld_count,
            "inferred_meld_tile_count": meld_tile_floor,
        },
        "reason": (
            "baseline-only event inference: the immediately preceding "
            f"{recent_claim_floor.get('claim_action')} was queued under the "
            "same controller epoch, the closed hand is exact, and only the "
            "new meld is temporarily absent from pixels"
        ),
    }


def baseline_pao_upgrade_discard_fallback(
    hand: dict,
    pile_layouts: dict,
    discard_piles: dict,
    decision: dict,
    receipt: dict,
    *,
    additional_pao_danger_codes: set[str] | None = None,
) -> dict:
    """Use an exact retained hand only across a proven pao upgrade."""
    degraded_complete = bool(
        decision.get("status") == "recommendation"
        and decision.get("decision_mode") == "degraded_complete_hand"
        and decision.get("point") is not None
    )
    if (
        not (
            degraded_complete
            or (
                decision.get("status") == "needs_review"
                and decision.get("point") is None
            )
        )
        or not isinstance(receipt, dict)
        or receipt.get("schema")
        != "mayou.strict-discard-event-receipt.v1"
        or receipt.get("event_progress_verified") is not True
        or receipt.get("transaction_identity_verified") is not True
        or not isinstance(receipt.get("transaction_key"), str)
        or not receipt.get("transaction_key")
        or not isinstance(receipt.get("event_gap"), int)
        or receipt["event_gap"] <= 0
    ):
        return decision

    quality = decision.get("hand_quality") or {}
    reasons = list(quality.get("reasons") or [])
    if (
        quality.get("visible_total") != 15
        or quality.get("closed_tile_count") != 2
        or quality.get("meld_tile_count") != 13
        or quality.get("unknown_count") not in {0, 1}
        or (
            quality.get("unknown_count") == 0
            and not degraded_complete
        )
        or receipt.get("prior_closed_tile_count") != 3
        or receipt.get("prior_meld_tile_count") != 12
        or not reasons
        or any(
            "unknown" not in reason
            and "minimum tile confidence" not in reason
            for reason in reasons
        )
    ):
        return decision

    top = list(hand.get("top") or [])
    bottom = list(hand.get("bottom") or [])
    positions = list((hand.get("positions") or {}).get("bottom") or [])
    retained_tiles = list(receipt.get("retained_tiles") or [])
    if (
        top
        or len(bottom) != 2
        or len(positions) != 2
        or len(retained_tiles) != 2
        or int(hand.get("detected_count", 0)) != 2
    ):
        return decision

    self_layout = pile_layouts.get("self") or {}
    current_columns = list(self_layout.get("columns") or [])
    prior_columns = list(receipt.get("prior_self_columns") or [])
    if (
        int(self_layout.get("column_count", 0)) != 4
        or len(current_columns) != 4
        or len(prior_columns) != 4
        or logical_meld_tile_count(self_layout) != 13
    ):
        return decision

    transition_indices = []
    for index, (prior, current) in enumerate(
        zip(prior_columns, current_columns, strict=False),
    ):
        current_summary = _column_receipt_summary(current)
        try:
            x_stable = abs(
                int(prior["x"]) - int(current_summary["x"])
            ) <= 2
            prior_slots = int(prior["visible_slots"])
        except (KeyError, TypeError, ValueError):
            return decision
        prior_quad = prior.get("proven_non_occluded_quad") is True
        current_quad = (
            current_summary["proven_non_occluded_quad"] is True
        )
        if not x_stable:
            return decision
        if (
            not prior_quad
            and prior_slots == 3
            and current_quad
            and current_summary["visible_slots"] == 4
        ):
            transition_indices.append(index)
            continue
        if (
            prior_slots != current_summary["visible_slots"]
            or prior_quad != current_quad
        ):
            return decision
    if len(transition_indices) != 1:
        return decision

    candidate_rows = []
    retained_codes = []
    observation_proof = []
    for index, (
        retained,
        (current_code, current_confidence),
        current_position,
    ) in enumerate(zip(retained_tiles, bottom, positions, strict=False)):
        prior_bbox = retained.get("bbox")
        recognition = current_position.get("recognition") or {}
        best_code = recognition.get("best_code")
        best_confidence = float(recognition.get("confidence", 0.0))
        margin = float(recognition.get("margin", 0.0))
        retained_code = retained.get("code")
        try:
            parsed = parse(str(retained_code)).code
            prior_x0 = int(prior_bbox["x"])
            prior_y0 = int(prior_bbox["y"])
            prior_x1 = prior_x0 + int(prior_bbox["w"])
            prior_y1 = prior_y0 + int(prior_bbox["h"])
            current_x0 = int(current_position["x"])
            current_y0 = int(current_position["y"])
            current_x1 = current_x0 + int(current_position["w"])
            current_y1 = current_y0 + int(current_position["h"])
        except (KeyError, TypeError, ValueError):
            return decision
        overlap_x0 = max(prior_x0, current_x0)
        overlap_y0 = max(prior_y0, current_y0)
        overlap_x1 = min(prior_x1, current_x1)
        overlap_y1 = min(prior_y1, current_y1)
        if (
            parsed != retained_code
            or best_code != retained_code
            or best_confidence < PAO_UPGRADE_MIN_CODE_CONFIDENCE
            or margin < PAO_UPGRADE_MIN_CODE_MARGIN
            or current_code not in {retained_code, "?"}
            or overlap_x1 - overlap_x0 < PAO_UPGRADE_MIN_X_OVERLAP
            or overlap_y1 - overlap_y0 < PAO_UPGRADE_MIN_Y_OVERLAP
        ):
            return decision
        point = (
            int((overlap_x0 + overlap_x1) / 2),
            int((overlap_y0 + overlap_y1) / 2),
        )
        if not (200 <= point[0] <= 950 and 610 <= point[1] <= 710):
            return decision
        retained_codes.append(retained_code)
        candidate_rows.append((
            index,
            retained_code,
            best_confidence,
            point,
        ))
        observation_proof.append({
            "index": index,
            "retained_code": retained_code,
            "current_emitted_code": current_code,
            "current_best_code": best_code,
            "current_best_confidence": round(best_confidence, 4),
            "current_margin": round(margin, 4),
            "prior_bbox": {
                "x": prior_x0,
                "y": prior_y0,
                "w": prior_x1 - prior_x0,
                "h": prior_y1 - prior_y0,
            },
            "current_bbox": {
                "x": current_x0,
                "y": current_y0,
                "w": current_x1 - current_x0,
                "h": current_y1 - current_y0,
            },
            "safe_overlap_point": list(point),
        })

    if (
        any(
            count > DECK_COUNT_PER_KIND
            for count in Counter(retained_codes).values()
        )
        or len(retained_codes) != 2
    ):
        return decision
    strategy_signals = pile_strategy_signals(
        pile_layouts,
        discard_piles,
    )
    combined_pao_danger = set(
        strategy_signals.get("pao_danger_tiles") or [],
    )
    combined_pao_danger.update(additional_pao_danger_codes or set())
    public_counts = (
        strategy_signals.get("visible_public_counts") or {}
    )
    closed_counts = Counter(retained_codes)
    if any(
        closed_counts[code] + int(public_counts.get(code, 0))
        > DECK_COUNT_PER_KIND
        for code in closed_counts
    ):
        return decision

    meld_types = [
        str(column.get("type_hint") or "")
        for column in current_columns
    ]
    ranked = rank_discard_codes(
        retained_codes,
        retained_codes,
        pao_danger_codes=combined_pao_danger,
        visible_discard_counts=(
            strategy_signals.get("visible_discard_counts") or {}
        ),
        visible_public_counts=public_counts,
        meld_types=meld_types,
    )
    by_code: dict[str, list[tuple]] = {}
    for candidate in candidate_rows:
        by_code.setdefault(candidate[1], []).append(candidate)
    selected = next(
        (
            max(by_code[option["code"]], key=lambda row: row[2])
            for option in ranked
            if option["code"] in by_code
        ),
        None,
    )
    if selected is None:
        return decision

    index, code, confidence, point = selected
    proof = {
        "controller_epoch": receipt.get("controller_epoch"),
        "prior_discard_event_id": receipt.get("discard_event_id"),
        "current_discard_event_id": receipt.get(
            "current_discard_event_id",
        ),
        "event_gap": receipt.get("event_gap"),
        "event_progress_verified": True,
        "legacy_event_window": receipt.get("legacy_event_window"),
        "transaction_key": receipt.get("transaction_key"),
        "transaction_identity_verified": True,
        "prior_command": receipt.get("command"),
        "prior_source_frame": receipt.get("source_frame"),
        "retained_codes": retained_codes,
        "upgraded_column_index": transition_indices[0],
        "upgraded_column_x": int(
            current_columns[transition_indices[0]].get("x", 0),
        ),
        "prior_meld_tile_count": 12,
        "current_meld_tile_count": 13,
        "observations": observation_proof,
        "selected_index": index,
        "selected_code": code,
        "selected_safe_overlap_point": list(point),
        "conservation_ok": True,
    }
    return {
        **decision,
        "point": point,
        "code": code,
        "confidence": round(confidence, 2),
        "strategy_ready": False,
        "status": "baseline_fallback",
        "decision_mode": "baseline_pao_upgrade_receipt",
        "baseline_progress_safe": True,
        "bottom_index": index,
        "trusted_codes": retained_codes,
        "ranked_options": ranked,
        "strategy_signals": {
            **strategy_signals,
            "pao_danger_tiles": sorted(combined_pao_danger),
        },
        "pao_upgrade_receipt_proof": proof,
        "reason": (
            "baseline-only pao recovery: a strict event-bound discard "
            "receipt proves the two retained identities, the controller "
            "event advanced, exactly one stable self meld changed from three "
            "to four non-occluded slots, both current best-code observations "
            "match their retained identities, and the click stays inside "
            "the prior/current bounding-box overlap"
        ),
    }


def baseline_compact_chi_receipt_discard_fallback(
    hand: dict,
    pile_layouts: dict,
    discard_piles: dict,
    decision: dict,
    recent_claim_floor: dict,
    *,
    img: np.ndarray | None = None,
    additional_pao_danger_codes: set[str] | None = None,
    frame_token: str | None = None,
) -> dict:
    """Recover a fourth-chi discard from an exact ordered claim receipt."""
    memory = recent_claim_floor.setdefault(
        "_compact_chi_receipt_memory", {},
    )
    if not isinstance(memory, dict):
        recent_claim_floor["_compact_chi_receipt_memory"] = {}
        memory = recent_claim_floor["_compact_chi_receipt_memory"]

    def reject() -> dict:
        memory.clear()
        return decision

    transaction = recent_claim_floor.get("compact_chi_transaction")
    if (
        recent_claim_floor.get("claim_action") != "chi"
        or recent_claim_floor.get("event_gap") not in {1, 2}
        or recent_claim_floor.get("prior_meld_tile_count") != 9
        or recent_claim_floor.get("meld_tile_floor") != 12
        or recent_claim_floor.get("group_floor") != 4
        or not isinstance(transaction, dict)
        or transaction.get("schema")
        != "mayou.compact-chi-transaction-receipt.v1"
        or transaction.get("ordered_result_invariant") is not True
        or not isinstance(frame_token, str)
        or not frame_token
    ):
        return reject()

    quality = decision.get("hand_quality") or {}
    reasons = list(quality.get("reasons") or [])
    if (
        decision.get("point") is not None
        or decision.get("status") != "needs_review"
        or quality.get("visible_total") != 15
        or quality.get("closed_tile_count") != 3
        or quality.get("meld_tile_count") != 12
        or int(quality.get("unknown_count") or 0) not in {1, 2, 3}
        or not reasons
        or any(
            "unknown" not in reason
            and "minimum tile confidence" not in reason
            for reason in reasons
        )
    ):
        return reject()

    self_layout = pile_layouts.get("self") or {}
    self_columns = list(self_layout.get("columns") or [])
    if (
        logical_meld_tile_count(self_layout) != 12
        or int(self_layout.get("column_count") or 0) != 4
        or len(self_columns) != 4
        or any(column.get("inferred_from_recent_claim") for column in self_columns)
    ):
        return reject()

    expected_rows = transaction.get("expected_rows") or {}
    expected_top = list(expected_rows.get("top") or [])
    expected_bottom = list(expected_rows.get("bottom") or [])
    expected_codes = expected_top + expected_bottom
    top = list(hand.get("top") or [])
    bottom = list(hand.get("bottom") or [])
    positions = hand.get("positions") or {}
    top_positions = list(positions.get("top") or [])
    bottom_positions = list(positions.get("bottom") or [])
    target_index = transaction.get("target_index")
    target_code = transaction.get("planned_discard")
    if (
        transaction.get("target_row") != "bottom"
        or not isinstance(target_index, int)
        or isinstance(target_index, bool)
        or len(expected_codes) != 3
        or Counter(expected_codes)
        != Counter(transaction.get("expected_codes") or [])
        or not 0 <= target_index < len(expected_bottom)
        or expected_bottom[target_index] != target_code
        or len(top) != len(expected_top)
        or len(bottom) != len(expected_bottom)
        or len(top_positions) != len(top)
        or len(bottom_positions) != len(bottom)
        or hand.get("detected_count") != 3
        or float(transaction.get("source_target_confidence") or 0.0)
        < MIN_STRATEGY_TILE_CONFIDENCE
    ):
        return reject()

    unresolved: list[tuple[str, int, str]] = []
    target_visual: tuple[float, float, dict] | None = None
    target_visually_resolved = False
    observed_rows = {
        "top": list(zip(top, top_positions, strict=True)),
        "bottom": list(zip(bottom, bottom_positions, strict=True)),
    }
    for row_name, expected_row in (
        ("top", expected_top),
        ("bottom", expected_bottom),
    ):
        for index, (expected_code, observed) in enumerate(
            zip(expected_row, observed_rows[row_name], strict=True),
        ):
            (observed_code, confidence), position = observed
            recognition = position.get("recognition") or {}
            best_code = recognition.get("best_code")
            margin = float(recognition.get("margin") or 0.0)
            numeric_confidence = float(confidence)
            if row_name == "bottom" and index == target_index:
                if (
                    observed_code == target_code
                    and best_code == target_code
                    and recognition.get("ambiguous") is not True
                    and numeric_confidence
                    >= COMPACT_CHI_RECEIPT_MIN_VISUAL_CONFIDENCE
                    and margin >= COMPACT_CHI_RECEIPT_MIN_VISUAL_MARGIN
                ):
                    target_visual = (
                        numeric_confidence,
                        margin,
                        position,
                    )
                    target_visually_resolved = True
                    continue
                if (
                    observed_code == "?"
                    and recognition.get("ambiguous") is True
                ):
                    unresolved.append((row_name, index, expected_code))
                    target_visual = (
                        numeric_confidence,
                        margin,
                        position,
                    )
                    continue
                else:
                    return reject()
            if (
                observed_code == expected_code
                and recognition.get("ambiguous") is not True
                and numeric_confidence >= MIN_STRATEGY_TILE_CONFIDENCE
            ):
                continue
            if observed_code == "?" and recognition.get("ambiguous") is True:
                unresolved.append((row_name, index, expected_code))
                continue
            return reject()
    if target_visual is None:
        return reject()

    target_is_unresolved = (
        "bottom", target_index, target_code
    ) in unresolved
    multi_ting_receipt = False
    stacked_top_multi_ting_receipt = False
    all_bottom_unknown_receipt = False
    receipt_mode_proof: dict = {}
    if target_visually_resolved:
        if (
            len(unresolved) != 1
            or unresolved[0][2] == target_code
        ):
            return reject()
    else:
        strict_receipt = recent_claim_floor.get(
            "strict_claim_hand_receipt",
        )
        sample_value = (
            strict_receipt.get("sample_frame")
            if isinstance(strict_receipt, dict)
            else None
        )
        sample_path = (
            Path(sample_value)
            if isinstance(sample_value, str) and sample_value
            else None
        )
        if sample_path is not None and not sample_path.is_absolute():
            sample_path = ROOT / sample_path
        receipt_sha = (
            strict_receipt.get("sample_sha256")
            if isinstance(strict_receipt, dict)
            else None
        )
        receipt_file_verified = bool(
            sample_path is not None
            and sample_path.is_file()
            and isinstance(receipt_sha, str)
            and len(receipt_sha) == 64
            and hashlib.sha256(sample_path.read_bytes()).hexdigest()
            == receipt_sha
        )
        unresolved_set = set(unresolved)
        expected_unresolved = {
            ("bottom", index, code)
            for index, code in enumerate(expected_bottom)
        }
        all_expected_unresolved = {
            *(('top', index, code) for index, code in enumerate(expected_top)),
            *(('bottom', index, code) for index, code in enumerate(expected_bottom)),
        }
        bottom_geometry = None
        if len(bottom_positions) in {2, 3}:
            try:
                boxes = [
                    {
                        key: int(position[key])
                        for key in ("x", "y", "w", "h")
                    }
                    for position in bottom_positions
                ]
                slot_gaps = [
                    right["x"] - (left["x"] + left["w"])
                    for left, right in zip(boxes, boxes[1:])
                ]
                bottom_geometry = {
                    "span": (
                        boxes[-1]["x"] + boxes[-1]["w"] - boxes[0]["x"]
                    ),
                    "same_row": (
                        max(box["y"] for box in boxes)
                        - min(box["y"] for box in boxes) <= 2
                        and max(box["h"] for box in boxes)
                        - min(box["h"] for box in boxes) <= 2
                    ),
                    "cell_widths": [box["w"] for box in boxes],
                }
                if len(slot_gaps) == 1:
                    bottom_geometry["slot_gap"] = slot_gaps[0]
                    bottom_geometry.pop("cell_widths", None)
                else:
                    bottom_geometry["slot_gaps"] = slot_gaps
            except (KeyError, TypeError, ValueError):
                bottom_geometry = None
        non_target_index = 1 - target_index
        non_target_position = (
            bottom_positions[non_target_index]
            if 0 <= non_target_index < len(bottom_positions)
            else {}
        )
        non_target_recognition = (
            non_target_position.get("recognition") or {}
        )
        target_position = target_visual[2]
        try:
            target_x = int(target_position["x"])
            target_y = int(target_position["y"])
            target_width = int(target_position["w"])
            target_height = int(target_position["h"])
        except (KeyError, TypeError, ValueError):
            target_x = target_y = target_width = target_height = 0
        target_cell = (
            img[
                target_y:target_y + target_height,
                target_x:target_x + target_width,
            ]
            if (
                img is not None
                and target_x >= 0
                and target_y >= 0
                and target_width > 0
                and target_height > 0
                and target_x + target_width <= img.shape[1]
                and target_y + target_height <= img.shape[0]
            )
            else None
        )
        target_badge_ratio = (
            float(hand_reader._tenpai_badge_ratio(target_cell))
            if target_cell is not None and target_cell.size
            else 0.0
        )
        target_pointer_ratio = (
            float(hand_reader._pointer_skin_ratio(target_cell))
            if target_cell is not None and target_cell.size
            else 1.0
        )
        target_recognition = target_position.get("recognition") or {}
        non_target_matches = []
        for index, code in enumerate(expected_bottom):
            if index == target_index:
                continue
            support_recognition = (
                bottom_positions[index].get("recognition") or {}
            )
            best_code = support_recognition.get("best_code")
            try:
                shared_rank = parse(str(best_code)).num == parse(code).num
            except ValueError:
                shared_rank = False
            non_target_matches.append({
                "index": index,
                "expected_code": code,
                "best_code": best_code,
                "confidence": round(float(
                    support_recognition.get("confidence") or 0.0
                ), 4),
                "shared_rank": shared_rank,
            })
        multi_ting_receipt = bool(
            target_is_unresolved
            and int(quality.get("unknown_count") or 0) == 2
            and unresolved_set == expected_unresolved
            and len(top) == 1
            and top[0][0] == expected_top[0]
            and top[0][1] >= MIN_STRATEGY_TILE_CONFIDENCE
            and len(bottom) == 2
            and all(code == "?" for code, _confidence in bottom)
            and isinstance(strict_receipt, dict)
            and strict_receipt.get("schema")
            == "mayou.strict-claim-hand-receipt.v1"
            and list(strict_receipt.get("codes") or [])
            == list(recent_claim_floor.get("pre_claim_hand_codes") or [])
            and list(strict_receipt.get("codes") or [])
            == list(transaction.get("previous_codes") or [])
            and receipt_file_verified
            and bottom_geometry is not None
            and bottom_geometry["same_row"]
            and abs(bottom_geometry["slot_gap"])
            <= COMPACT_CHI_MULTI_TING_MAX_SLOT_GAP
            and COMPACT_CHI_MULTI_TING_MIN_BOTTOM_SPAN
            <= bottom_geometry["span"]
            <= COMPACT_CHI_MULTI_TING_MAX_BOTTOM_SPAN
            and non_target_recognition.get("best_code")
            == expected_bottom[non_target_index]
            and float(non_target_recognition.get("confidence") or 0.0)
            >= COMPACT_CHI_MULTI_TING_MIN_SUPPORT_CONFIDENCE
            and target_badge_ratio
            >= COMPACT_CHI_MULTI_TING_MIN_BADGE_RATIO
            and target_pointer_ratio
            <= COMPACT_CHI_MULTI_TING_MAX_POINTER_RATIO
        )
        stacked_top_multi_ting_receipt = False
        if (
            target_is_unresolved
            and int(quality.get("unknown_count") or 0) == 3
            and unresolved_set == all_expected_unresolved
            and len(expected_top) == 1
            and len(expected_bottom) == 2
            and len(top) == 1
            and top[0][0] == "?"
            and len(bottom) == 2
            and all(code == "?" for code, _confidence in bottom)
            and isinstance(strict_receipt, dict)
            and strict_receipt.get("schema")
            == "mayou.strict-claim-hand-receipt.v1"
            and list(strict_receipt.get("codes") or [])
            == list(recent_claim_floor.get("pre_claim_hand_codes") or [])
            and list(strict_receipt.get("codes") or [])
            == list(transaction.get("previous_codes") or [])
            and receipt_file_verified
            and bottom_geometry is not None
            and bottom_geometry["same_row"]
            and abs(bottom_geometry["slot_gap"])
            <= COMPACT_CHI_MULTI_TING_MAX_SLOT_GAP
            and COMPACT_CHI_MULTI_TING_MIN_BOTTOM_SPAN
            <= bottom_geometry["span"]
            <= COMPACT_CHI_MULTI_TING_MAX_BOTTOM_SPAN
            and expected_top[0] == expected_bottom[non_target_index]
            and non_target_recognition.get("best_code")
            == expected_bottom[non_target_index]
            and float(non_target_recognition.get("confidence") or 0.0)
            >= COMPACT_CHI_MULTI_TING_MIN_SUPPORT_CONFIDENCE
            and target_badge_ratio >= COMPACT_CHI_MULTI_TING_MIN_BADGE_RATIO
            and target_pointer_ratio
            <= COMPACT_CHI_MULTI_TING_MAX_POINTER_RATIO
        ):
            top_position = top_positions[0]
            top_recognition = top_position.get("recognition") or {}
            top_cell = None
            try:
                top_x = int(top_position["x"])
                top_y = int(top_position["y"])
                top_width = int(top_position["w"])
                top_height = int(top_position["h"])
                top_cell = (
                    img[
                        top_y:top_y + top_height,
                        top_x:top_x + top_width,
                    ]
                    if (
                        img is not None
                        and top_x >= 0
                        and top_y >= 0
                        and top_width > 0
                        and top_height > 0
                        and top_x + top_width <= img.shape[1]
                        and top_y + top_height <= img.shape[0]
                    )
                    else None
                )
                top_center_x = top_x + top_width / 2.0
                support_center_x = (
                    int(non_target_position["x"])
                    + int(non_target_position["w"]) / 2.0
                )
            except (KeyError, TypeError, ValueError):
                top_center_x = support_center_x = -1000.0
            try:
                top_best_same_rank = (
                    parse(str(top_recognition.get("best_code"))).num
                    == parse(expected_top[0]).num
                )
            except ValueError:
                top_best_same_rank = False
            top_badge_ratio = (
                float(hand_reader._tenpai_badge_ratio(top_cell))
                if top_cell is not None and top_cell.size else 1.0
            )
            top_pointer_ratio = (
                float(hand_reader._pointer_skin_ratio(top_cell))
                if top_cell is not None and top_cell.size else 1.0
            )
            stacked_top_multi_ting_receipt = bool(
                abs(top_center_x - support_center_x)
                <= MAX_BASELINE_MULTI_TING_STACK_OFFSET
                and top_best_same_rank
                and float(top_recognition.get("confidence") or 0.0)
                >= MIN_BASELINE_DUPLICATE_TOP_CONFIDENCE
                and top_badge_ratio <= 0.10
                and top_pointer_ratio
                <= COMPACT_CHI_MULTI_TING_MAX_POINTER_RATIO
            )
        all_bottom_unknown_receipt = bool(
            target_is_unresolved
            and int(quality.get("unknown_count") or 0) == 3
            and unresolved_set == expected_unresolved
            and not expected_top
            and len(expected_bottom) == 3
            and not top
            and len(bottom) == 3
            and all(code == "?" for code, _confidence in bottom)
            and isinstance(strict_receipt, dict)
            and strict_receipt.get("schema")
            == "mayou.strict-claim-hand-receipt.v1"
            and list(strict_receipt.get("codes") or [])
            == list(recent_claim_floor.get("pre_claim_hand_codes") or [])
            and list(strict_receipt.get("codes") or [])
            == list(transaction.get("previous_codes") or [])
            and receipt_file_verified
            and bottom_geometry is not None
            and bottom_geometry["same_row"]
            and all(
                abs(gap) <= COMPACT_CHI_ALL_UNKNOWN_MAX_SLOT_GAP
                for gap in bottom_geometry.get("slot_gaps") or []
            )
            and COMPACT_CHI_ALL_UNKNOWN_MIN_BOTTOM_SPAN
            <= bottom_geometry["span"]
            <= COMPACT_CHI_ALL_UNKNOWN_MAX_BOTTOM_SPAN
            and min(bottom_geometry.get("cell_widths") or [0])
            >= COMPACT_CHI_ALL_UNKNOWN_MIN_CELL_WIDTH
            and target_recognition.get("best_code") == target_code
            and float(target_recognition.get("confidence") or 0.0)
            >= COMPACT_CHI_ALL_UNKNOWN_MIN_TARGET_CONFIDENCE
            and float(target_recognition.get("margin") or 0.0)
            >= COMPACT_CHI_ALL_UNKNOWN_MIN_TARGET_MARGIN
            and target_pointer_ratio
            <= COMPACT_CHI_ALL_UNKNOWN_MAX_TARGET_POINTER_RATIO
            and target_badge_ratio
            <= COMPACT_CHI_ALL_UNKNOWN_MAX_TARGET_BADGE_RATIO
            and any(
                (
                    item["best_code"] == item["expected_code"]
                    or item["shared_rank"]
                )
                and item["confidence"]
                >= COMPACT_CHI_ALL_UNKNOWN_MIN_SUPPORT_CONFIDENCE
                for item in non_target_matches
            )
        )
        if (
            not multi_ting_receipt
            and not stacked_top_multi_ting_receipt
            and not all_bottom_unknown_receipt
        ):
            return reject()
        receipt_mode_proof = {
            "mode": (
                "exact_ordered_multi_ting"
                if multi_ting_receipt
                else "exact_ordered_stacked_top_multi_ting"
                if stacked_top_multi_ting_receipt
                else "exact_ordered_all_bottom_pointer_segmented"
            ),
            "strict_claim_receipt_sha256": receipt_sha,
            "unresolved_positions": [
                {"row": row, "index": index, "expected_code": code}
                for row, index, code in unresolved
            ],
            "non_target_best_code": non_target_recognition.get(
                "best_code",
            ),
            "non_target_best_confidence": round(
                float(non_target_recognition.get("confidence") or 0.0),
                4,
            ),
            "target_visual_best_code": target_position.get(
                "recognition", {},
            ).get("best_code"),
            "target_visual_confidence": round(target_visual[0], 4),
            "target_tenpai_badge_ratio": round(target_badge_ratio, 4),
            "target_pointer_skin_ratio": round(target_pointer_ratio, 4),
            "top_best_code": (
                (top_positions[0].get("recognition") or {}).get("best_code")
                if stacked_top_multi_ting_receipt else None
            ),
            "top_best_confidence": (
                round(float(
                    (top_positions[0].get("recognition") or {}).get(
                        "confidence", 0.0,
                    )
                ), 4)
                if stacked_top_multi_ting_receipt else None
            ),
            "bottom_geometry": bottom_geometry,
            "non_target_matches": non_target_matches,
        }

    recovered_hand = {
        **hand,
        "top": [(code, 1.0) for code in expected_top],
        "bottom": [(code, 1.0) for code in expected_bottom],
        "codes": expected_codes,
        "detected_count": 3,
    }
    inferred = choose_strategy_discard_state(
        recovered_hand,
        pile_layouts,
        discard_piles,
        additional_pao_danger_codes=additional_pao_danger_codes,
    )
    target_confidence, target_margin, target_position = target_visual
    target_point = (
        int(target_position["x"] + target_position["w"] / 2),
        int(target_position["y"] + target_position["h"] / 2),
    )
    if (
        inferred.get("status") != "recommendation"
        or inferred.get("decision_mode") != "strict"
        or inferred.get("code") != target_code
        or inferred.get("bottom_index") != target_index
        or tuple(inferred.get("point") or ()) != target_point
        or not (
            200 <= target_point[0] <= 950
            and 610 <= target_point[1] <= 710
        )
    ):
        return reject()

    identity = json.dumps({
        "controller_epoch": recent_claim_floor.get("controller_epoch"),
        "claim_event_id": recent_claim_floor.get("claim_event_id"),
        "discard_event_id": recent_claim_floor.get("discard_event_id"),
        "expected_rows": expected_rows,
        "observed_codes": {
            "top": [code for code, _confidence in top],
            "bottom": [code for code, _confidence in bottom],
        },
        "position_keys": {
            "top": [position.get("position_key") for position in top_positions],
            "bottom": [
                position.get("position_key") for position in bottom_positions
            ],
        },
        "self_columns": [
            int(column.get("visible_slots") or 0)
            for column in self_columns
        ],
        "target": [target_code, target_index, list(target_point)],
    }, ensure_ascii=True, sort_keys=True)
    if memory.get("identity") != identity:
        memory.clear()
        memory.update({
            "identity": identity,
            "frames": 0,
            "first_frame_token": frame_token,
        })
    if memory.get("last_frame_token") == frame_token:
        return decision
    memory["last_frame_token"] = frame_token
    memory["frames"] = int(memory.get("frames", 0)) + 1
    if memory["frames"] < COMPACT_CHI_RECEIPT_CONFIRMATION_FRAMES:
        return decision

    proof = {
        "schema": "mayou.baseline-compact-chi-receipt-proof.v1",
        "controller_epoch": recent_claim_floor.get("controller_epoch"),
        "claim_event_id": recent_claim_floor.get("claim_event_id"),
        "discard_event_id": recent_claim_floor.get("discard_event_id"),
        "event_gap": recent_claim_floor.get("event_gap"),
        "receipt_source": recent_claim_floor.get(
            "strict_claim_hand_receipt_source",
        ),
        "previous_codes": transaction.get("previous_codes"),
        "consumed_codes": transaction.get("consumed_codes"),
        "expected_codes": expected_codes,
        "expected_rows": expected_rows,
        "unresolved_position": {
            "row": unresolved[0][0],
            "index": unresolved[0][1],
            "expected_code": unresolved[0][2],
        },
        "selected_code": target_code,
        "selected_bottom_index": target_index,
        "selected_point": list(target_point),
        "source_target_confidence": transaction.get(
            "source_target_confidence",
        ),
        "current_target_confidence": round(target_confidence, 4),
        "current_target_margin": round(target_margin, 4),
        "temporal_frames": int(memory["frames"]),
        "first_frame_token": memory.get("first_frame_token"),
        "last_frame_token": frame_token,
        "transaction_multiset_verified": True,
        "ordered_result_invariant": True,
        "visual_strategy_threshold_unchanged": MIN_STRATEGY_TILE_CONFIDENCE,
        "full_strategy_agreement": True,
        "multi_ting_receipt": (
            receipt_mode_proof if multi_ting_receipt else None
        ),
        "stacked_top_multi_ting_receipt": (
            receipt_mode_proof if stacked_top_multi_ting_receipt else None
        ),
        "all_bottom_unknown_receipt": (
            receipt_mode_proof if all_bottom_unknown_receipt else None
        ),
    }
    promoted_quality = dict(inferred.get("hand_quality") or {})
    promoted_quality.update({
        "strategy_ready": True,
        "strict_strategy_ready": False,
        "claim_transaction_confirmed": True,
        "compact_claim_temporal_confirmed": True,
        "confirmation_frames": int(memory["frames"]),
        "confirmation_frames_required": (
            COMPACT_CHI_RECEIPT_CONFIRMATION_FRAMES
        ),
        "visual_strategy_threshold_unchanged": MIN_STRATEGY_TILE_CONFIDENCE,
    })
    return {
        **inferred,
        "status": "baseline_fallback",
        "confidence": round(
            float(transaction.get("source_target_confidence"))
            if multi_ting_receipt or stacked_top_multi_ting_receipt
            else target_confidence,
            2,
        ),
        "strategy_ready": True,
        "decision_mode": (
            "baseline_compact_chi_multi_ting_receipt_temporal_full_ev"
            if multi_ting_receipt else
            "baseline_compact_chi_stacked_top_multi_ting_receipt_temporal_full_ev"
            if stacked_top_multi_ting_receipt else
            "baseline_compact_chi_all_bottom_unknown_receipt_temporal_full_ev"
            if all_bottom_unknown_receipt else
            "baseline_compact_chi_receipt_temporal_full_ev"
        ),
        "base_decision_mode": "strict_transaction_reconstruction",
        "baseline_progress_safe": True,
        "hand_quality": promoted_quality,
        "compact_chi_receipt_proof": proof,
        "reason": (
            (
                "baseline-only compact chi multi-tenpai recovery: a SHA-backed "
                "exact event receipt proves the ordered three-tile remainder, "
                "both bottom slots remain stable for five distinct frames, "
                "the target carries a tenpai badge away from the pointer, and "
                "full strategy uniquely agrees with the pre-claim plan"
            )
            if multi_ting_receipt else
            (
                "baseline-only compact chi stacked-top recovery: a SHA-backed "
                "exact event receipt proves the ordered three-tile remainder, "
                "the duplicated top/bottom tile stays vertically aligned, "
                "the target carries a tenpai badge away from the pointer, "
                "five distinct frames preserve the geometry, and full "
                "strategy agrees with the pre-claim plan"
            )
            if stacked_top_multi_ting_receipt else
            (
                "baseline-only fourth-chi compact-hand recovery: a SHA-backed "
                "exact event receipt proves all three ordered bottom tiles, "
                "the planned target retains a high-confidence matching visual "
                "candidate away from the pointer and tenpai badge, five "
                "distinct frames preserve the geometry, and full strategy "
                "agrees"
            )
            if all_bottom_unknown_receipt else
            (
                "baseline-only compact chi recovery: a strict event-bound "
                "claim receipt proves the ordered three-tile remainder, five "
                "distinct frames preserve the target position, and full "
                "strategy agrees"
            )
        ),
    }


def baseline_partial_discard_fallback(
    hand: dict,
    decision: dict,
    *,
    recent_claim_floor: dict | None = None,
    img: np.ndarray | None = None,
    pile_layouts: dict | None = None,
    discard_piles: dict | None = None,
    additional_pao_danger_codes: set[str] | None = None,
    frame_token: str | None = None,
) -> dict:
    """Keep baseline seats moving through pointer-only recognition gaps.

    This intentionally lives in the ADB baseline adapter, not the shared
    strategy engine. Mayou's production seat must still have an exact ledger.
    """
    if decision.get("point") is not None:
        return decision
    quality = decision.get("hand_quality") or {}
    unknown_count = int(quality.get("unknown_count") or 0)
    compact_all_unknown_candidate = bool(
        unknown_count == 3
        and recent_claim_floor is not None
        and recent_claim_floor.get("claim_action") == "chi"
        and recent_claim_floor.get("prior_meld_tile_count") == 9
        and isinstance(
            recent_claim_floor.get("compact_chi_transaction"), dict,
        )
    )
    if (
        decision.get("status") != "needs_review"
        or quality.get("visible_total") not in (15, 16)
        or not (
            1 <= unknown_count <= MAX_BASELINE_PARTIAL_UNKNOWNS
            or compact_all_unknown_candidate
        )
    ):
        return decision

    # Three unknown tiles remain globally out of scope.  The only exception
    # is the fully gated fourth-chi receipt path below; if any of its proof
    # conditions fails, do not cascade into another baseline fallback.
    if compact_all_unknown_candidate:
        if pile_layouts is None or discard_piles is None:
            return decision
        return baseline_compact_chi_receipt_discard_fallback(
            hand,
            pile_layouts,
            discard_piles,
            decision,
            recent_claim_floor,
            img=img,
            additional_pao_danger_codes=additional_pao_danger_codes,
            frame_token=frame_token,
        )

    reasons = list(quality.get("reasons") or [])
    if (
        recent_claim_floor is not None
        and pile_layouts is not None
        and discard_piles is not None
    ):
        bi_ting_recovered = baseline_recent_chi_bi_ting_fallback(
            hand,
            pile_layouts,
            discard_piles,
            decision,
            recent_claim_floor,
            img=img,
            additional_pao_danger_codes=additional_pao_danger_codes,
            frame_token=frame_token,
        )
        if bi_ting_recovered.get("point") is not None:
            return bi_ting_recovered
        multi_ting_recovered = (
            baseline_recent_claim_multi_ting_stack_fallback(
                hand,
                pile_layouts,
                discard_piles,
                decision,
                recent_claim_floor,
                img=img,
                additional_pao_danger_codes=(
                    additional_pao_danger_codes
                ),
            )
        )
        if multi_ting_recovered.get("point") is not None:
            return multi_ting_recovered
        multiset_recovered = (
            baseline_recent_claim_multiset_receipt_fallback(
                hand,
                pile_layouts,
                discard_piles,
                decision,
                recent_claim_floor,
                img=img,
                additional_pao_danger_codes=(
                    additional_pao_danger_codes
                ),
                frame_token=frame_token,
            )
        )
        if multiset_recovered.get("point") is not None:
            return multiset_recovered
        planned_receipt_recovered = (
            baseline_recent_peng_planned_discard_fallback(
                hand,
                pile_layouts,
                discard_piles,
                decision,
                recent_claim_floor,
                additional_pao_danger_codes=(
                    additional_pao_danger_codes
                ),
            )
        )
        if planned_receipt_recovered.get("point") is not None:
            return planned_receipt_recovered
        receipt_recovered = baseline_compact_chi_receipt_discard_fallback(
            hand,
            pile_layouts,
            discard_piles,
            decision,
            recent_claim_floor,
            img=img,
            additional_pao_danger_codes=additional_pao_danger_codes,
            frame_token=frame_token,
        )
        if receipt_recovered.get("point") is not None:
            return receipt_recovered
    claim_recovered = baseline_recent_claim_top_duplicate_fallback(
        hand,
        decision,
        recent_claim_floor,
        img=img,
    )
    if claim_recovered is not None:
        return claim_recovered
    if recent_claim_floor is not None:
        if (
            img is not None
            and pile_layouts is not None
            and discard_piles is not None
        ):
            hypothesis_recovered = (
                baseline_recent_claim_hypothesis_invariant_fallback(
                    img,
                    hand,
                    pile_layouts,
                    discard_piles,
                    decision,
                    recent_claim_floor,
                    additional_pao_danger_codes=(
                        additional_pao_danger_codes
                    ),
                    frame_token=frame_token,
                )
            )
            if hypothesis_recovered.get("point") is not None:
                return hypothesis_recovered
        return decision
    return _baseline_partial_discard_without_receipt(
        hand,
        decision,
        reasons=reasons,
        quality=quality,
        unknown_count=unknown_count,
    )


def baseline_recent_peng_planned_discard_fallback(
    hand: dict,
    pile_layouts: dict,
    discard_piles: dict,
    decision: dict,
    recent_claim_floor: dict,
    *,
    additional_pao_danger_codes: set[str] | None = None,
) -> dict:
    """Execute an exact post-peng plan through one unrelated OCR substitution.

    A verified peng transaction already fixes the post-claim closed multiset and
    the intended discard.  The normal multiset recovery deliberately rejects a
    frame when another known tile is misclassified.  This narrower receipt path
    permits exactly one such substitution, but only when the peng itself is
    visibly exact and the planned bottom tile has independent strong evidence.
    """
    quality = decision.get("hand_quality") or {}
    reasons = list(quality.get("reasons") or [])
    event_gap = recent_claim_floor.get("event_gap")
    if (
        decision.get("point") is not None
        or decision.get("status") != "needs_review"
        or recent_claim_floor.get("claim_action") != "peng"
        or recent_claim_floor.get("pre_claim_hand_is_exact") is not True
        or event_gap not in {1, 2}
        or int(quality.get("unknown_count") or 0) != 1
        or not reasons
        or any(
            "unknown" not in reason
            and "minimum tile confidence" not in reason
            for reason in reasons
        )
    ):
        return decision

    receipt = recent_claim_floor.get("strict_claim_hand_receipt")
    previous_codes = list(
        recent_claim_floor.get("pre_claim_hand_codes") or [],
    )
    support_codes = list(
        recent_claim_floor.get("claim_support_tiles") or [],
    )
    planned_discard = recent_claim_floor.get("planned_post_claim_discard")
    claim_code = recent_claim_floor.get("claim_code")
    try:
        previous_codes = [parse(str(code)).code for code in previous_codes]
        support_codes = [parse(str(code)).code for code in support_codes]
        planned_discard = parse(str(planned_discard)).code
        claim_code = parse(str(claim_code)).code
    except (TypeError, ValueError):
        return decision
    receipt_codes = list((receipt or {}).get("codes") or [])
    receipt_sha = (receipt or {}).get("sample_sha256")
    receipt_rows = (receipt or {}).get("rows") or {}
    planned_receipt_confidences = [
        float(tile.get("confidence"))
        for row_name in ("top", "bottom")
        for tile in list(receipt_rows.get(row_name) or [])
        if isinstance(tile, dict)
        and tile.get("code") == planned_discard
        and isinstance(tile.get("confidence"), (int, float))
        and not isinstance(tile.get("confidence"), bool)
    ]
    if (
        not isinstance(receipt, dict)
        or receipt.get("schema") != "mayou.strict-claim-hand-receipt.v1"
        or receipt_codes != previous_codes
        or not isinstance(receipt_sha, str)
        or len(receipt_sha) != 64
        or len(support_codes) != 2
        or Counter(support_codes) != Counter({claim_code: 2})
        or not planned_receipt_confidences
        or max(planned_receipt_confidences)
        < MIN_STRATEGY_TILE_CONFIDENCE
    ):
        return decision

    expected_counts = Counter(previous_codes)
    support_counts = Counter(support_codes)
    if support_counts - expected_counts:
        return decision
    expected_counts.subtract(support_counts)
    expected_counts += Counter()
    if expected_counts[planned_discard] <= 0:
        return decision

    top = list(hand.get("top") or [])
    bottom = list(hand.get("bottom") or [])
    positions = hand.get("positions") or {}
    bottom_positions = list(positions.get("bottom") or [])
    expected_closed_count = sum(expected_counts.values())
    if (
        len(bottom) != len(bottom_positions)
        or len(top) + len(bottom) != expected_closed_count
        or int(quality.get("closed_tile_count") or 0)
        != expected_closed_count
    ):
        return decision

    known_counts = Counter(
        code for code, _confidence in top + bottom if code != "?"
    )
    unexpected_count = sum((known_counts - expected_counts).values())
    missing_count = sum((expected_counts - known_counts).values())
    unexplained_missing = max(
        0,
        missing_count - int(quality.get("unknown_count") or 0),
    )
    if (
        unexpected_count != unexplained_missing
        or unexpected_count != 1
    ):
        return decision

    self_layout = pile_layouts.get("self") or {}
    columns = list(self_layout.get("columns") or [])
    group_floor = recent_claim_floor.get("group_floor")
    meld_tile_floor = recent_claim_floor.get("meld_tile_floor")
    if (
        not isinstance(group_floor, int)
        or isinstance(group_floor, bool)
        or not isinstance(meld_tile_floor, int)
        or isinstance(meld_tile_floor, bool)
        or int(self_layout.get("column_count") or 0) != group_floor
        or len(columns) != group_floor
        or logical_meld_tile_count(self_layout) != meld_tile_floor
        or int(quality.get("proven_visible_quad_count") or 0) != 0
        or int(quality.get("inferred_occluded_quad_count") or 0) != 0
    ):
        return decision
    exact_peng_columns = [
        column
        for column in columns
        if (
            column.get("type_hint") == "peng"
            and int(column.get("visible_slots") or 0) == 3
            and int(column.get("face_count") or 0) == 3
            and int(column.get("back_count") or 0) == 0
            and Counter(
                tile.get("code")
                for tile in column.get("visible_tiles") or []
                if float(tile.get("confidence") or 0.0)
                >= MIN_STRATEGY_TILE_CONFIDENCE
                and tile.get("ambiguous") is not True
            ) == Counter({claim_code: 3})
            and (column.get("identity_resolution") or {}).get(
                "clear_top_choice",
            ) is True
        )
    ]
    if len(exact_peng_columns) != 1:
        return decision

    strategy_signals = pile_strategy_signals(pile_layouts, discard_piles)
    combined_danger = set(strategy_signals.get("pao_danger_tiles") or [])
    combined_danger.update(additional_pao_danger_codes or set())
    if planned_discard in combined_danger:
        return decision

    planned_candidates = []
    for index, ((code, confidence), position) in enumerate(
        zip(bottom, bottom_positions, strict=False),
    ):
        recognition = position.get("recognition") or {}
        margin = recognition.get("margin")
        if (
            code == planned_discard
            and confidence >= MIN_STRATEGY_TILE_CONFIDENCE
            and recognition.get("best_code") == planned_discard
            and recognition.get("ambiguous") is False
            and isinstance(margin, (int, float))
            and float(margin)
            >= MIN_BASELINE_CLAIM_RECEIPT_SELECTED_MARGIN
        ):
            point = (
                int(position["x"] + position["w"] / 2),
                int(position["y"] + position["h"] / 2),
            )
            if 200 <= point[0] <= 950 and 610 <= point[1] <= 710:
                planned_candidates.append(
                    (index, float(confidence), float(margin), position, point),
                )
    if not planned_candidates:
        return decision
    index, confidence, margin, position, point = max(
        planned_candidates,
        key=lambda item: (item[1], item[2]),
    )

    proof = {
        "kind": "post_peng_exact_plan_single_ocr_substitution",
        "claim_event_id": recent_claim_floor.get("claim_event_id"),
        "discard_event_id": recent_claim_floor.get("discard_event_id"),
        "event_gap": event_gap,
        "strict_claim_receipt_sha256": receipt_sha,
        "claim_code": claim_code,
        "planned_discard": planned_discard,
        "planned_receipt_confidence": round(
            max(planned_receipt_confidences), 4,
        ),
        "selected_position_key": position.get("position_key"),
        "selected_confidence": round(confidence, 4),
        "selected_margin": round(margin, 4),
        "unexpected_known_tile_count": unexpected_count,
        "unexplained_missing_tile_count": unexplained_missing,
        "exact_peng_group_visible": True,
        "pao_danger_rejected": False,
    }
    return {
        **decision,
        "point": point,
        "code": planned_discard,
        "confidence": round(confidence, 2),
        "status": "baseline_fallback",
        "decision_mode": "baseline_recent_peng_planned_receipt",
        "base_decision_mode": "exact_pre_claim_plan",
        "strategy_ready": False,
        "baseline_progress_safe": True,
        "bottom_index": index,
        "trusted_codes": [
            code for code, _confidence in top + bottom if code != "?"
        ],
        "ambiguity_recovery": proof,
        "reason": (
            "post-peng receipt recovery: the exact pre-claim hand, same-epoch "
            "claim event, fully visible peng group, and independently clear "
            "planned bottom tile agree; one unrelated OCR substitution is "
            "quarantined without relaxing the shared confidence threshold"
        ),
    }


def _baseline_partial_discard_without_receipt(
    hand: dict,
    decision: dict,
    *,
    reasons: list[str],
    quality: dict,
    unknown_count: int,
) -> dict:
    if not reasons or any(
        "unknown" not in reason
        and "minimum tile confidence" not in reason
        for reason in reasons
    ):
        return decision

    bottom = list(hand.get("bottom") or [])
    positions = list((hand.get("positions") or {}).get("bottom") or [])
    top = list(hand.get("top") or [])
    self_layout = (decision.get("meld_pile_layouts") or {}).get("self") or {}
    self_columns = list(self_layout.get("columns") or [])
    four_meld_short_hand = bool(
        quality.get("visible_total") == 15
        and unknown_count == 1
        and int(quality.get("closed_tile_count") or 0) == 3
        and int(quality.get("meld_tile_count") or 0) == 12
        and int(self_layout.get("column_count") or 0) == 4
        and len(self_columns) == 4
        and len(top) == 1
        and top[0][0] == "?"
        and len(bottom) == 2
    )
    if (
        len(bottom) != len(positions)
        or (len(bottom) < 5 and not four_meld_short_hand)
        or any(code == "?" for code, _confidence in bottom)
        or any(
            confidence < MIN_STRATEGY_TILE_CONFIDENCE
            for _code, confidence in bottom
        )
    ):
        return decision

    candidates = []
    for index, ((code, confidence), position) in enumerate(
        zip(bottom, positions, strict=False),
    ):
        if confidence < MIN_BASELINE_PARTIAL_TILE_CONFIDENCE:
            continue
        point = (
            int(position["x"] + position["w"] / 2),
            int(position["y"] + position["h"] / 2),
        )
        if not (200 <= point[0] <= 950 and 610 <= point[1] <= 710):
            continue
        candidates.append((index, code, float(confidence), point))
    # A two-meld hand has only five bottom-row tiles. Permit exactly one of
    # them to be selection-ineligible while keeping the chosen tile at the
    # stricter baseline threshold. A four-meld short hand needs one independently
    # safe bottom-row candidate; the unknown raised tile remains ineligible.
    required_candidates = (
        1
        if four_meld_short_hand
        else 4
        if len(bottom) == 5
        else 5
    )
    if len(candidates) < required_candidates:
        return decision

    trusted_codes = [
        code
        for code, confidence in (hand.get("top") or [])
        if (
            code != "?"
            and confidence >= MIN_STRATEGY_TILE_CONFIDENCE
        )
    ]
    trusted_codes.extend(code for code, _confidence in bottom)
    signals = decision.get("strategy_signals") or {}
    meld_types = [
        column.get("type_hint")
        for column in self_layout.get("columns", [])
        if column.get("type_hint")
    ]
    ranked = rank_discard_codes(
        trusted_codes,
        [code for code, _confidence in bottom],
        pao_danger_codes=set(signals.get("pao_danger_tiles") or []),
        visible_discard_counts=signals.get("visible_discard_counts") or {},
        visible_public_counts=signals.get("visible_public_counts") or {},
        meld_types=meld_types,
    )
    by_code: dict[str, list[tuple[int, str, float, tuple[int, int]]]] = {}
    for candidate in candidates:
        by_code.setdefault(candidate[1], []).append(candidate)
    selected = next(
        (
            max(by_code[option["code"]], key=lambda row: row[2])
            for option in ranked
            if option["code"] in by_code
        ),
        None,
    )
    if selected is None:
        return decision

    index, code, confidence, point = selected
    return {
        **decision,
        "point": point,
        "code": code,
        "confidence": round(confidence, 2),
        "strategy_ready": False,
        "status": "baseline_fallback",
        "decision_mode": "baseline_partial_observation",
        "baseline_progress_safe": True,
        "bottom_index": index,
        "trusted_codes": trusted_codes,
        "ranked_options": ranked,
        "reason": (
            "baseline-only fallback: the 15/16-tile structure is complete, "
            "unknown or strategy-subthreshold tiles are confined to the "
            "raised top stack, and the selected bottom tile is independently "
            "high-confidence"
        ),
    }


def _add_baseline_opening_guide_evidence(
    evidence: dict,
    code: str,
    confidence: float,
) -> None:
    current = evidence.setdefault(
        code,
        {"hits": 0, "confidence_sum": 0.0},
    )
    current["hits"] = int(current["hits"]) + 1
    current["confidence_sum"] = (
        float(current["confidence_sum"]) + float(confidence)
    )


def _dominant_baseline_opening_guide_code(
    position: dict,
) -> dict | None:
    ranked = sorted(
        (position.get("accepted") or {}).items(),
        key=lambda item: (
            -int(item[1].get("hits", 0)),
            -float(item[1].get("confidence_sum", 0.0)),
            item[0],
        ),
    )
    if not ranked:
        return None
    code, evidence = ranked[0]
    hits = int(evidence.get("hits", 0))
    second_hits = (
        int(ranked[1][1].get("hits", 0))
        if len(ranked) > 1 else 0
    )
    average = (
        float(evidence.get("confidence_sum", 0.0)) / hits
        if hits else 0.0
    )
    if (
        hits < BASELINE_OPENING_GUIDE_MIN_POSITION_HITS
        or average < BASELINE_OPENING_GUIDE_MIN_POSITION_CONFIDENCE
        or (second_hits and hits < second_hits * 4)
    ):
        return None
    return {
        "code": code,
        "hits": hits,
        "average_confidence": average,
        "second_hits": second_hits,
    }


def _rightmost_bottom_pointer_ratio(
    img: np.ndarray,
    bottom_positions: list[dict],
) -> float:
    if not bottom_positions:
        return 0.0
    position = bottom_positions[-1]
    try:
        x0 = int(position["x"])
        y0 = int(position["y"])
        x1 = x0 + int(position["w"])
        y1 = y0 + int(position["h"])
    except (KeyError, TypeError, ValueError):
        return 0.0
    cell = img[y0:y1, x0:x1]
    return float(hand_reader._pointer_skin_ratio(cell))


def _bottom_position_pointer_ratio(
    img: np.ndarray,
    position: dict,
) -> float:
    x = int(position.get("x", 0))
    y = int(position.get("y", 0))
    w = int(position.get("w", 0))
    h = int(position.get("h", 0))
    if w <= 0 or h <= 0:
        return 0.0
    cell = img[y:y + h, x:x + w]
    if cell.size == 0:
        return 0.0
    return float(hand_reader._pointer_skin_ratio(cell))


def _opening_guide_same_stack_reference_frame_proof(
    img: np.ndarray,
    top_position: dict,
    bottom_position: dict,
    inferred_code: str,
) -> dict | None:
    """Prove the exact aligned lower-four stack with curated references."""
    if inferred_code != "L4":
        return None
    templates = hand_reader.load_templates(
        str(BASELINE_OPENING_GUIDE_SAME_STACK_REFERENCE_DIR)
    )
    if set(templates) != {"lower_4"}:
        return None

    results = {}
    for row, position in (
        ("top", top_position),
        ("bottom", bottom_position),
    ):
        try:
            x = int(position["x"])
            y = int(position["y"])
            width = int(position["w"])
            height = int(position["h"])
        except (KeyError, TypeError, ValueError):
            return None
        if (
            x < 0
            or y < 0
            or width <= 0
            or height <= 0
            or x + width > img.shape[1]
            or y + height > img.shape[0]
        ):
            return None
        result = hand_reader.rank_cell(
            img[y:y + height, x:x + width],
            templates,
        )
        if (
            result.ambiguous
            or result.code != inferred_code
            or result.score
            < BASELINE_OPENING_GUIDE_SAME_STACK_MIN_REFERENCE_CONFIDENCE
        ):
            return None
        results[row] = {
            "code": result.code,
            "confidence": float(result.score),
            "margin": float(result.margin),
        }
    return {
        "code": inferred_code,
        "top": results["top"],
        "bottom": results["bottom"],
        "confidence": min(
            results["top"]["confidence"],
            results["bottom"]["confidence"],
        ),
    }


def _opening_guide_same_stack_current_frame_proof(
    img: np.ndarray,
    top_positions: list[dict],
    bottom_positions: list[dict],
    observations: list[dict],
) -> dict | None:
    position_rows = {}
    for row, positions in (
        ("top", top_positions),
        ("bottom", bottom_positions),
    ):
        for position in positions:
            key = position.get("position_key")
            if not isinstance(key, str) or not key or key in position_rows:
                return None
            position_rows[key] = (row, position)
    current_observations = {}
    for observation in observations:
        key = observation.get("position_key")
        if key not in position_rows or key in current_observations:
            return None
        current_observations[key] = observation
    if set(current_observations) != set(position_rows):
        return None

    unknown_bottom = [
        (key, observation)
        for key, observation in current_observations.items()
        if (
            position_rows[key][0] == "bottom"
            and observation.get("code") == "?"
            and observation.get("ambiguous") is True
        )
    ]
    if len(unknown_bottom) != 1:
        return None
    bottom_key, bottom_observation = unknown_bottom[0]
    bottom_position = position_rows[bottom_key][1]
    bottom_center_x = (
        float(bottom_position.get("x", 0))
        + float(bottom_position.get("w", 0)) / 2.0
    )
    aligned_top = [
        (key, current_observations[key], position)
        for key, (row, position) in position_rows.items()
        if (
            row == "top"
            and abs(
                float(position.get("x", 0))
                + float(position.get("w", 0)) / 2.0
                - bottom_center_x
            ) <= BASELINE_OPENING_GUIDE_SAME_STACK_MAX_X_DELTA
        )
    ]
    if len(aligned_top) != 1:
        return None
    top_key, top_observation, top_position = aligned_top[0]
    try:
        top_code = parse(str(top_observation.get("code"))).code
        bottom_best_code = parse(
            str(bottom_observation.get("best_code"))
        ).code
    except (TypeError, ValueError):
        return None
    if (
        top_code != bottom_best_code
        or top_observation.get("ambiguous") is not False
        or float(top_observation.get("confidence", 0.0))
        < MIN_STRATEGY_TILE_CONFIDENCE
    ):
        return None
    reference = _opening_guide_same_stack_reference_frame_proof(
        img,
        top_position,
        bottom_position,
        top_code,
    )
    if reference is None:
        return None
    return {
        "signature": f"{top_key}|{bottom_key}|{top_code}",
        "top_position_key": top_key,
        "bottom_position_key": bottom_key,
        "code": top_code,
        "top_observation_confidence": float(
            top_observation.get("confidence", 0.0)
        ),
        "reference": reference,
    }


def _opening_guide_layouts_have_public_progress(pile_layouts: dict) -> bool:
    """Reject real melds while ignoring concealed backs in opponent hand ROIs."""
    self_layout = pile_layouts.get("self") or {}
    if int(self_layout.get("column_count", 0)) != 0:
        return True

    for seat in ("left", "top", "right"):
        layout = pile_layouts.get(seat) or {}
        columns = list(layout.get("columns") or [])
        if int(layout.get("column_count", 0)) != len(columns):
            return True
        for column in columns:
            visible_slots = int(column.get("visible_slots", 0))
            back_count = int(column.get("back_count", 0))
            face_count = int(column.get("face_count", 0))
            occupied = [
                slot.get("state")
                for slot in column.get("slots", [])
                if slot.get("state") != "empty"
            ]
            if (
                visible_slots < 2
                or face_count != 0
                or back_count != visible_slots
                or len(occupied) != visible_slots
                or any(state != "back" for state in occupied)
                or column.get("visible_tiles")
            ):
                return True
    return False


def _opening_guide_top_discard_is_hud_text(
    img: np.ndarray,
    discard_piles: dict,
) -> bool:
    """Recognize the exact two-cell top HUD artifact seen before first play."""
    top = discard_piles.get("top") or {}
    tiles = list(top.get("tiles") or [])
    recognized_count = int(top.get("recognized_count", 0))
    unknown_count = int(top.get("unknown_count", 0))
    if (
        int(top.get("detected_count", 0)) != 2
        or recognized_count not in (0, 1)
        or unknown_count != 2 - recognized_count
        or len(tiles) != recognized_count
        or any(
            float(tile.get("confidence", 0.0))
            >= BASELINE_OPENING_GUIDE_TOP_HUD_MAX_TILE_CONFIDENCE
            for tile in tiles
        )
    ):
        return False

    cells = _discard_cells(
        img,
        TABLE_REGIONS["discard_top"],
        horizontal=True,
    )
    if len(cells) != 2:
        return False
    neutral_light_ratios = []
    for cell in cells:
        if cell.size == 0:
            return False
        mean = cell.mean(axis=2)
        spread = (
            cell.max(axis=2).astype(np.int16)
            - cell.min(axis=2).astype(np.int16)
        )
        neutral_light_ratios.append(
            float(((mean > 180) & (spread < 35)).mean())
        )
    return all(
        ratio < BASELINE_OPENING_GUIDE_TOP_HUD_MAX_NEUTRAL_LIGHT
        for ratio in neutral_light_ratios
    )


def baseline_opening_guide_pointer_fallback(
    img: np.ndarray,
    hand: dict,
    pile_layouts: dict,
    discard_piles: dict,
    decision: dict,
    *,
    memory: dict,
    identity: tuple[str | None, int | None],
    frame_token: str | None = None,
) -> dict:
    """Choose only a proven visible tile while the opening pointer occludes."""
    controller_epoch, action_event_id = identity
    if (
        not isinstance(controller_epoch, str)
        or not controller_epoch
        or not isinstance(action_event_id, int)
        or isinstance(action_event_id, bool)
    ):
        return decision
    normalized_identity = (controller_epoch, action_event_id)
    if memory.get("identity") != normalized_identity:
        memory.clear()
        memory.update({
            "identity": normalized_identity,
            "frames": 0,
            "positions": {},
        })

    quality = decision.get("hand_quality") or {}
    reasons = list(quality.get("reasons") or [])
    positions = hand.get("positions") or {}
    top_positions = list(positions.get("top") or [])
    bottom_positions = list(positions.get("bottom") or [])
    observations = list(hand.get("observations") or [])
    rightmost_pointer_ratio = _rightmost_bottom_pointer_ratio(
        img,
        bottom_positions,
    )
    second_trailing_pointer_ratio = (
        _bottom_position_pointer_ratio(img, bottom_positions[-2])
        if len(bottom_positions) >= 2 else 0.0
    )
    rightmost_top_pointer_ratio = (
        _bottom_position_pointer_ratio(img, top_positions[-1])
        if top_positions else 0.0
    )
    # Some opening-guide animations place the hand immediately to the right
    # of the final tile instead of over its crop.  The shared action detector
    # proves the complete guide (both cyan endpoints plus the animated hand),
    # so keep that evidence separate from the legacy in-tile skin ratio.
    opening_guide_visual = bool(detect_actions(img).discard_guide)
    same_stack_frame_proof = (
        _opening_guide_same_stack_current_frame_proof(
            img,
            top_positions,
            bottom_positions,
            observations,
        )
        if isinstance(frame_token, str) and frame_token
        else None
    )
    ignored_top_hud = _opening_guide_top_discard_is_hud_text(
        img,
        discard_piles,
    )
    current_unknown_keys = {
        str(observation.get("position_key"))
        for observation in observations
        if (
            observation.get("ambiguous", False)
            or observation.get("code") in {None, "?"}
        )
    }
    current_untrusted_keys = current_unknown_keys | {
        str(observation.get("position_key"))
        for observation in observations
        if float(observation.get("confidence", 0.0))
        < MIN_STRATEGY_TILE_CONFIDENCE
    }
    trailing_bottom_keys = {
        str(position.get("position_key"))
        for position in bottom_positions[-2:]
    }
    rightmost_top_key = (
        str(top_positions[-1].get("position_key"))
        if top_positions else None
    )
    rightmost_bottom_key = (
        str(bottom_positions[-1].get("position_key"))
        if bottom_positions else None
    )
    guide_zone_keys = trailing_bottom_keys | (
        {rightmost_top_key} if rightmost_top_key else set()
    )
    non_guide_untrusted_keys = current_untrusted_keys - guide_zone_keys
    moving_right_guide_shape = bool(
        len(bottom_positions) == 10
        and len(current_untrusted_keys) in {3, 4}
        and trailing_bottom_keys <= current_untrusted_keys
        and len(non_guide_untrusted_keys) <= 1
        and all(key.startswith("top:") for key in non_guide_untrusted_keys)
        and rightmost_pointer_ratio
        >= BASELINE_OPENING_GUIDE_MIN_POINTER_RATIO
        and max(
            second_trailing_pointer_ratio,
            rightmost_top_pointer_ratio,
        ) >= BASELINE_OPENING_GUIDE_MIN_SECONDARY_POINTER_RATIO
        and opening_guide_visual
    )
    aligned_rightmost_guide_keys = {
        key for key in (rightmost_top_key, rightmost_bottom_key) if key
    }
    upper_right_non_guide_untrusted_keys = (
        current_untrusted_keys - aligned_rightmost_guide_keys
    )
    moving_upper_right_guide_shape = bool(
        len(top_positions) == 5
        and len(bottom_positions) == 10
        and len(current_untrusted_keys) in {2, 3}
        and len(aligned_rightmost_guide_keys) == 2
        and aligned_rightmost_guide_keys <= current_untrusted_keys
        and len(upper_right_non_guide_untrusted_keys) <= 1
        and all(
            key.startswith("top:")
            for key in upper_right_non_guide_untrusted_keys
        )
        and abs(
            (
                float(top_positions[-1].get("x", 0))
                + float(top_positions[-1].get("w", 0)) / 2.0
            )
            - (
                float(bottom_positions[-1].get("x", 0))
                + float(bottom_positions[-1].get("w", 0)) / 2.0
            )
        ) <= BASELINE_OPENING_GUIDE_SAME_STACK_MAX_X_DELTA
        and rightmost_top_pointer_ratio
        >= BASELINE_OPENING_GUIDE_MIN_POINTER_RATIO
        and opening_guide_visual
    )
    discard_public_progress = any(
        int((discard_piles.get(seat) or {}).get("detected_count", 0))
        != 0
        for seat in ("self", "left", "right")
    ) or (
        int((discard_piles.get("top") or {}).get("detected_count", 0))
        != 0
        and not ignored_top_hud
    )
    if (
        decision.get("status") != "needs_review"
        or decision.get("point") is not None
        or quality.get("visible_total") != 15
        or int(quality.get("unknown_count") or 0) not in {1, 2, 3}
        or (
            int(quality.get("unknown_count") or 0) == 3
            and not (
                moving_right_guide_shape
                or moving_upper_right_guide_shape
            )
        )
        or (
            int(quality.get("unknown_count") or 0) == 4
            and not moving_right_guide_shape
        )
        or not reasons
        or any(
            "unknown" not in reason
            and "minimum tile confidence" not in reason
            for reason in reasons
        )
        or int(hand.get("detected_count", 0)) != 15
        or (len(top_positions), len(bottom_positions))
        not in {(5, 10), (6, 9)}
        or len(observations) != 15
        or _opening_guide_layouts_have_public_progress(pile_layouts)
        or discard_public_progress
        or (
            rightmost_pointer_ratio
            < BASELINE_OPENING_GUIDE_MIN_POINTER_RATIO
            and not opening_guide_visual
            and same_stack_frame_proof is None
        )
    ):
        return decision

    position_rows: dict[str, tuple[str, dict]] = {}
    for row, row_positions in (
        ("top", top_positions),
        ("bottom", bottom_positions),
    ):
        for position in row_positions:
            key = position.get("position_key")
            if not isinstance(key, str) or not key:
                return decision
            position_rows[key] = (row, position)
    if len(position_rows) != 15:
        return decision
    current_keys = tuple(sorted(position_rows))
    if memory.get("position_keys") is None:
        memory["position_keys"] = current_keys
    elif tuple(memory["position_keys"]) != current_keys:
        memory.clear()
        memory.update({
            "identity": normalized_identity,
            "frames": 0,
            "positions": {},
            "position_keys": current_keys,
        })

    position_memory = memory.setdefault("positions", {})
    current_observations = {}
    for observation in observations:
        key = observation.get("position_key")
        if key not in position_rows or key in current_observations:
            return decision
        current_observations[key] = observation
        row, position = position_rows[key]
        evidence = position_memory.setdefault(
            key,
            {
                "row": row,
                "center_x": (
                    float(position.get("x", 0))
                    + float(position.get("w", 0)) / 2.0
                ),
                "accepted": {},
            },
        )
        code = observation.get("code")
        confidence = float(observation.get("confidence", 0.0))
        try:
            parsed_code = parse(str(code)).code
        except (TypeError, ValueError):
            parsed_code = None
        if (
            parsed_code is not None
            and not observation.get("ambiguous", False)
        ):
            _add_baseline_opening_guide_evidence(
                evidence["accepted"],
                parsed_code,
                confidence,
            )

    if same_stack_frame_proof is None:
        memory.pop("same_stack_reference", None)
    else:
        signature = same_stack_frame_proof["signature"]
        reference_memory = memory.get("same_stack_reference")
        if not isinstance(reference_memory, dict) or (
            reference_memory.get("signature") != signature
        ):
            reference_memory = {
                "signature": signature,
                "top_position_key": same_stack_frame_proof[
                    "top_position_key"
                ],
                "bottom_position_key": same_stack_frame_proof[
                    "bottom_position_key"
                ],
                "code": same_stack_frame_proof["code"],
                "frame_tokens": [],
                "confidence_sum": 0.0,
                "min_reference_confidence": 1.0,
                "min_top_observation_confidence": 1.0,
            }
            memory["same_stack_reference"] = reference_memory
        frame_tokens = reference_memory["frame_tokens"]
        if frame_token not in frame_tokens:
            frame_tokens.append(frame_token)
            reference_confidence = float(
                same_stack_frame_proof["reference"]["confidence"]
            )
            reference_memory["confidence_sum"] = (
                float(reference_memory["confidence_sum"])
                + reference_confidence
            )
            reference_memory["min_reference_confidence"] = min(
                float(reference_memory["min_reference_confidence"]),
                reference_confidence,
            )
            reference_memory["min_top_observation_confidence"] = min(
                float(reference_memory["min_top_observation_confidence"]),
                float(
                    same_stack_frame_proof[
                        "top_observation_confidence"
                    ]
                ),
            )

    memory["frames"] = int(memory.get("frames", 0)) + 1
    memory["pointer_frames"] = int(memory.get("pointer_frames", 0)) + 1
    if ignored_top_hud:
        memory["ignored_top_hud_frames"] = (
            int(memory.get("ignored_top_hud_frames", 0)) + 1
        )
    if memory["frames"] < BASELINE_OPENING_GUIDE_MIN_FRAMES:
        return decision

    dominant = {
        key: _dominant_baseline_opening_guide_code(evidence)
        for key, evidence in position_memory.items()
    }
    unresolved = [
        key for key in current_keys
        if dominant.get(key) is None
    ]
    rightmost_key = bottom_positions[-1].get("position_key")
    right_guide_unresolved_keys = [
        key
        for key in unresolved
        if float(
            position_memory.get(str(key), {}).get("center_x", 0.0),
        ) >= BASELINE_OPENING_GUIDE_DETACHED_MIN_CENTER_X
    ]
    detached_guide_key = None
    if right_guide_unresolved_keys:
        rightmost_center = max(
            float(position_memory[key].get("center_x", 0.0))
            for key in right_guide_unresolved_keys
        )
        rightmost_unresolved = [
            key
            for key in right_guide_unresolved_keys
            if float(position_memory[key].get("center_x", 0.0))
            == rightmost_center
        ]
        if len(rightmost_unresolved) == 1:
            detached_guide_key = rightmost_unresolved[0]
    pointer_unresolved_proven = bool(
        1 <= len(unresolved) <= BASELINE_OPENING_GUIDE_MAX_UNRESOLVED
        and rightmost_key in unresolved
        and all(
            position_memory[key].get("row") == "bottom"
            for key in unresolved
        )
        and float(
            position_memory.get(str(rightmost_key), {}).get(
                "center_x", 0.0,
            )
        ) >= 900.0
        and rightmost_pointer_ratio
        >= BASELINE_OPENING_GUIDE_MIN_POINTER_RATIO
    )
    detached_pointer_unresolved_proven = bool(
        1 <= len(unresolved) <= BASELINE_OPENING_GUIDE_MAX_UNRESOLVED
        and detached_guide_key is not None
        and all(
            key == detached_guide_key
            or position_memory[key].get("row") == "top"
            for key in unresolved
        )
        and sum(
            position_memory[key].get("row") == "top"
            for key in unresolved
            if key != detached_guide_key
        ) <= 1
        and opening_guide_visual
    )
    moving_right_guide_unresolved_proven = bool(
        moving_right_guide_shape
        and len(unresolved) in {3, 4}
        and trailing_bottom_keys <= set(unresolved)
        and set(unresolved) == current_untrusted_keys
        and len(set(unresolved) - guide_zone_keys) <= 1
        and all(
            position_memory[key].get("row") == "top"
            for key in set(unresolved) - trailing_bottom_keys
        )
    )
    moving_upper_right_guide_unresolved_proven = bool(
        moving_upper_right_guide_shape
        and len(unresolved) in {2, 3}
        and aligned_rightmost_guide_keys <= set(unresolved)
        and set(unresolved) == current_untrusted_keys
        and len(set(unresolved) - aligned_rightmost_guide_keys) <= 1
        and all(
            position_memory[key].get("row") == "top"
            for key in set(unresolved) - aligned_rightmost_guide_keys
        )
    )

    same_stack_proof = None
    reference_memory = memory.get("same_stack_reference") or {}
    reference_tokens = list(reference_memory.get("frame_tokens") or [])
    reference_hits = len(reference_tokens)
    reference_average = (
        float(reference_memory.get("confidence_sum", 0.0))
        / reference_hits
        if reference_hits else 0.0
    )
    same_stack_bottom_key = reference_memory.get("bottom_position_key")
    same_stack_top_key = reference_memory.get("top_position_key")
    same_stack_code = reference_memory.get("code")
    top_proof = dominant.get(same_stack_top_key)
    if (
        len(unresolved) == 1
        and unresolved[0] == same_stack_bottom_key
        and position_memory[unresolved[0]].get("row") == "bottom"
        and reference_hits >= BASELINE_OPENING_GUIDE_MIN_FRAMES
        and len(set(reference_tokens)) == reference_hits
        and reference_average
        >= BASELINE_OPENING_GUIDE_SAME_STACK_MIN_REFERENCE_CONFIDENCE
        and float(
            reference_memory.get("min_reference_confidence", 0.0)
        ) >= BASELINE_OPENING_GUIDE_SAME_STACK_MIN_REFERENCE_CONFIDENCE
        and float(
            reference_memory.get("min_top_observation_confidence", 0.0)
        ) >= MIN_STRATEGY_TILE_CONFIDENCE
        and isinstance(top_proof, dict)
        and top_proof.get("code") == same_stack_code
        and float(top_proof.get("average_confidence", 0.0))
        >= MIN_STRATEGY_TILE_CONFIDENCE
    ):
        same_stack_proof = {
            "type": "same_stack_exact_reference",
            "top_position_key": same_stack_top_key,
            "bottom_position_key": same_stack_bottom_key,
            "inferred_code": same_stack_code,
            "distinct_frames": reference_hits,
            "average_reference_confidence": round(reference_average, 4),
            "min_reference_confidence": round(
                float(reference_memory["min_reference_confidence"]),
                4,
            ),
            "min_top_observation_confidence": round(
                float(
                    reference_memory["min_top_observation_confidence"]
                ),
                4,
            ),
            "unknown_identity_metric_resolved": False,
            "strict_metric_increment": 0,
        }

    if (
        not pointer_unresolved_proven
        and not detached_pointer_unresolved_proven
        and not moving_right_guide_unresolved_proven
        and not moving_upper_right_guide_unresolved_proven
        and same_stack_proof is None
    ):
        return decision

    strategy_dominant = dict(dominant)
    if same_stack_proof is not None:
        strategy_dominant[str(same_stack_bottom_key)] = {
            "code": str(same_stack_code),
            "hits": reference_hits,
            "average_confidence": (
                BASELINE_OPENING_GUIDE_SAME_STACK_MIN_REFERENCE_CONFIDENCE
            ),
            "second_hits": 0,
        }
    trusted_codes = [
        str(proof["code"])
        for key in current_keys
        if (proof := strategy_dominant.get(key)) is not None
    ]
    expected_trusted_count = (
        15 if same_stack_proof is not None else 15 - len(unresolved)
    )
    if (
        len(trusted_codes) != expected_trusted_count
        or any(
            count > DECK_COUNT_PER_KIND
            for count in Counter(trusted_codes).values()
        )
    ):
        return decision

    candidates = []
    resolved_bottom_codes = []
    unavailable_candidate_keys = []
    unresolved_set = set(unresolved)
    for index, ((code, confidence), position) in enumerate(
        zip(hand.get("bottom") or [], bottom_positions, strict=False),
    ):
        key = position.get("position_key")
        proof = strategy_dominant.get(key)
        if proof is not None:
            resolved_bottom_codes.append(str(proof["code"]))
        if key in unresolved_set or proof is None:
            continue
        point = (
            int(position["x"] + position["w"] / 2),
            int(position["y"] + position["h"] / 2),
        )
        if (
            code != proof.get("code")
            or float(confidence) < MIN_BASELINE_PARTIAL_TILE_CONFIDENCE
            or not (200 <= point[0] <= 950 and 610 <= point[1] <= 710)
        ):
            unavailable_candidate_keys.append(key)
            continue
        candidates.append((index, code, float(confidence), point, key))
    if not candidates or len(unavailable_candidate_keys) > 1:
        return decision

    signals = decision.get("strategy_signals") or {}
    ranked = rank_discard_codes(
        trusted_codes,
        resolved_bottom_codes,
        pao_danger_codes=set(signals.get("pao_danger_tiles") or []),
        visible_discard_counts=signals.get("visible_discard_counts") or {},
        visible_public_counts=signals.get("visible_public_counts") or {},
        meld_types=[],
    )
    by_code: dict[str, list[tuple]] = {}
    for candidate in candidates:
        by_code.setdefault(candidate[1], []).append(candidate)
    selected = next(
        (
            max(by_code[option["code"]], key=lambda row: row[2])
            for option in ranked
            if option["code"] in by_code
        ),
        None,
    )
    if selected is None:
        return decision

    index, code, confidence, point, position_key = selected
    proof_payload = {
        "type": (
            same_stack_proof["type"]
            if same_stack_proof is not None
            else "moving_right_guide_pointer"
            if moving_right_guide_unresolved_proven
            else "moving_upper_right_guide_pointer"
            if moving_upper_right_guide_unresolved_proven
            else "detached_rightmost_pointer"
            if detached_pointer_unresolved_proven
            else "rightmost_pointer"
        ),
        "controller_epoch": controller_epoch,
        "controller_action_event_id": action_event_id,
        "frames": int(memory["frames"]),
        "pointer_frames": int(memory["pointer_frames"]),
        "ignored_top_hud_false_positive_frames": int(
            memory.get("ignored_top_hud_frames", 0)
        ),
        "rightmost_pointer_ratio": round(rightmost_pointer_ratio, 4),
        "second_trailing_pointer_ratio": round(
            second_trailing_pointer_ratio,
            4,
        ),
        "rightmost_top_pointer_ratio": round(
            rightmost_top_pointer_ratio,
            4,
        ),
        "opening_guide_visual": opening_guide_visual,
        "unresolved_position_keys": unresolved,
        "strategy_inferred_position_keys": (
            [str(same_stack_bottom_key)]
            if same_stack_proof is not None
            else []
        ),
        "same_stack_reference": same_stack_proof,
        "unknown_identity_metric_resolved": False,
        "strict_metric_increment": 0,
        "unavailable_candidate_position_keys": unavailable_candidate_keys,
        "selected_position_key": position_key,
        "selected_confidence": round(confidence, 4),
        "trusted_position_count": len(trusted_codes),
    }
    memory.update({
        "proven": True,
        "proof": proof_payload,
    })
    return {
        **decision,
        "point": point,
        "code": code,
        "confidence": round(confidence, 2),
        "strategy_ready": False,
        "status": "baseline_fallback",
        "decision_mode": "baseline_opening_guide_pointer",
        "baseline_progress_safe": True,
        "bottom_index": index,
        "trusted_codes": trusted_codes,
        "ranked_options": ranked,
        "opening_guide_proof": proof_payload,
        "reason": (
            (
                "baseline-only opening recovery: 12 distinct same-event "
                "zero-public frames prove one aligned middle L4 stack with "
                "the existing >=0.90 exact reference; the lower identity "
                "remains unknown and click-ineligible"
            )
            if same_stack_proof is not None
            else (
                "baseline-only opening recovery: the same controller action "
                "event has 12 qualifying zero-public frames with 15 stable "
                "physical slots; the guide visibly covers both trailing "
                "bottom slots, at most one additional top identity remains "
                "unknown, and only an independent current >=0.75 bottom "
                "tile is click-eligible"
            )
            if moving_right_guide_unresolved_proven
            else (
                "baseline-only opening recovery: the same controller action "
                "event has 12 qualifying zero-public frames with 15 stable "
                "physical slots; the guide visibly covers the aligned "
                "rightmost top and bottom slots, at most one additional top "
                "identity remains unknown, and only an independent current "
                ">=0.75 bottom tile is click-eligible"
            )
            if moving_upper_right_guide_unresolved_proven
            else (
                "baseline-only opening recovery: the same controller action "
                "event has 12 qualifying zero-public frames with 15 stable "
                "physical slots; opponent back-only hand columns and "
                "pointer-obscured positions are excluded from public "
                "evidence, strategy, and click selection"
            )
        ),
    }


def _recent_claim_top_duplicate_event_chain(
    recent_claim_floor: dict,
) -> dict | None:
    """Accept a direct claim, chi choice, or verified mandatory-bi chain."""
    claim_event_id = recent_claim_floor.get("claim_event_id")
    discard_event_id = recent_claim_floor.get("discard_event_id")
    event_gap = recent_claim_floor.get("event_gap")
    if (
        not isinstance(claim_event_id, int)
        or isinstance(claim_event_id, bool)
        or not isinstance(discard_event_id, int)
        or isinstance(discard_event_id, bool)
        or not isinstance(event_gap, int)
        or isinstance(event_gap, bool)
        or discard_event_id - claim_event_id != event_gap
    ):
        return None
    if event_gap in {1, 2}:
        return {
            "mode": "direct_claim_window",
            "claim_event_id": claim_event_id,
            "discard_event_id": discard_event_id,
            "claim_to_discard_event_gap": event_gap,
        }
    if (
        recent_claim_floor.get("claim_action") != "chi"
        or event_gap not in range(3, RECENT_CLAIM_MAX_EVENT_GAP + 1)
    ):
        return None
    choice_event_id = recent_claim_floor.get("selected_choice_event_id")
    choice_index = recent_claim_floor.get("selected_choice_index")
    if (
        not isinstance(choice_event_id, int)
        or isinstance(choice_event_id, bool)
        or not isinstance(choice_index, int)
        or isinstance(choice_index, bool)
        or choice_index not in {0, 1, 2}
    ):
        return None
    claim_to_choice_gap = choice_event_id - claim_event_id
    choice_to_discard_gap = discard_event_id - choice_event_id
    if recent_claim_floor.get("bi_choice_verified") is True:
        bi_event_id = recent_claim_floor.get("bi_choice_event_id")
        bi_choice_index = recent_claim_floor.get("bi_choice_index")
        if (
            not isinstance(bi_event_id, int)
            or isinstance(bi_event_id, bool)
            or not isinstance(bi_choice_index, int)
            or isinstance(bi_choice_index, bool)
            or bi_choice_index not in {0, 1, 2}
        ):
            return None
        choice_to_bi_gap = bi_event_id - choice_event_id
        bi_to_discard_gap = discard_event_id - bi_event_id
        if (
            claim_to_choice_gap not in {1, 2}
            or choice_to_bi_gap not in {1, 2}
            or bi_to_discard_gap not in {1, 2}
        ):
            return None
        return {
            "mode": "verified_chi_bi_choice",
            "claim_event_id": claim_event_id,
            "choice_event_id": choice_event_id,
            "bi_choice_event_id": bi_event_id,
            "discard_event_id": discard_event_id,
            "selected_choice_index": choice_index,
            "bi_choice_index": bi_choice_index,
            "claim_to_choice_event_gap": claim_to_choice_gap,
            "choice_to_bi_event_gap": choice_to_bi_gap,
            "bi_to_discard_event_gap": bi_to_discard_gap,
            "claim_to_discard_event_gap": event_gap,
        }
    if (
        claim_to_choice_gap not in {1, 2}
        or choice_to_discard_gap not in {1, 2}
    ):
        return None
    return {
        "mode": "verified_chi_choice",
        "claim_event_id": claim_event_id,
        "choice_event_id": choice_event_id,
        "discard_event_id": discard_event_id,
        "selected_choice_index": choice_index,
        "claim_to_choice_event_gap": claim_to_choice_gap,
        "choice_to_discard_event_gap": choice_to_discard_gap,
        "claim_to_discard_event_gap": event_gap,
    }


def baseline_recent_claim_top_duplicate_fallback(
    hand: dict,
    decision: dict,
    recent_claim_floor: dict | None,
    *,
    img: np.ndarray | None = None,
) -> dict | None:
    """Recover one ambiguous raised tile after an event-bound claim."""
    if not isinstance(recent_claim_floor, dict):
        return None
    event_chain = _recent_claim_top_duplicate_event_chain(
        recent_claim_floor,
    )
    if (
        recent_claim_floor.get("claim_action") not in CLAIM_ACTIONS
        or event_chain is None
    ):
        return None

    quality = decision.get("hand_quality") or {}
    reasons = list(quality.get("reasons") or [])
    if (
        decision.get("status") != "needs_review"
        or quality.get("visible_total") not in (15, 16)
        or int(quality.get("unknown_count") or 0) != 1
        or not reasons
        or any(
            "unknown" not in reason and "minimum tile confidence" not in reason
            for reason in reasons
        )
    ):
        return None

    pile_layouts = decision.get("meld_pile_layouts") or {}
    self_layout = pile_layouts.get("self") or {}
    meld_tile_floor = recent_claim_floor.get("meld_tile_floor")
    if (
        not isinstance(meld_tile_floor, int)
        or isinstance(meld_tile_floor, bool)
        or logical_meld_tile_count(self_layout) < meld_tile_floor
    ):
        return None

    top = list(hand.get("top") or [])
    bottom = list(hand.get("bottom") or [])
    positions = hand.get("positions") or {}
    top_positions = list(positions.get("top") or [])
    bottom_positions = list(positions.get("bottom") or [])
    if (
        len(top) != len(top_positions)
        or len(bottom) != len(bottom_positions)
        or any(code == "?" for code, _confidence in bottom)
    ):
        return None
    unknown_indices = [
        index for index, (code, _confidence) in enumerate(top) if code == "?"
    ]
    if len(unknown_indices) != 1:
        return None

    unknown_index = unknown_indices[0]
    unknown_position = top_positions[unknown_index]
    recognition = unknown_position.get("recognition") or {}
    if not recognition.get("ambiguous"):
        return None

    inferred_code = recognition.get("best_code")
    inferred_confidence = recognition.get("confidence")
    try:
        inferred_tile = parse(str(inferred_code))
    except (TypeError, ValueError):
        return None
    if (
        inferred_tile.code != inferred_code
        or not isinstance(inferred_confidence, (int, float))
        or inferred_confidence < MIN_BASELINE_DUPLICATE_TOP_CONFIDENCE
    ):
        return None

    unknown_x = unknown_position.get("x")
    same_top_stack_support = any(
        index != unknown_index
        and code == inferred_code
        and confidence >= MIN_BASELINE_PARTIAL_TILE_CONFIDENCE
        and isinstance(unknown_x, (int, float))
        and isinstance(position.get("x"), (int, float))
        and abs(float(position["x"]) - float(unknown_x)) <= 3.0
        for index, ((code, confidence), position) in enumerate(
            zip(top, top_positions, strict=False),
        )
    )

    aligned_bottom_support = None
    badge_ratio = None
    candidate_rank = None
    candidate_confidence = None
    if img is not None and unknown_position.get("level") == 1:
        try:
            x = int(unknown_position["x"])
            y = int(unknown_position["y"])
            width = int(unknown_position["w"])
            height = int(unknown_position["h"])
        except (KeyError, TypeError, ValueError):
            x = y = width = height = 0
        if (
            x >= 0
            and y >= 0
            and width > 0
            and height > 0
            and x + width <= img.shape[1]
            and y + height <= img.shape[0]
        ):
            top_center = float(x) + float(width) / 2.0
            aligned = [
                (index, tile, position)
                for index, (tile, position) in enumerate(
                    zip(bottom, bottom_positions, strict=False)
                )
                if isinstance(position.get("x"), (int, float))
                and isinstance(position.get("w"), (int, float))
                and abs(
                    float(position["x"])
                    + float(position["w"]) / 2.0
                    - top_center
                ) <= MAX_BASELINE_MULTI_TING_STACK_OFFSET
            ]
            if len(aligned) == 1:
                (
                    bottom_index,
                    (bottom_code, bottom_confidence),
                    bottom_position,
                ) = aligned[0]
                candidates = list(recognition.get("candidates") or [])
                candidate_rank = next(
                    (
                        index + 1
                        for index, candidate in enumerate(candidates)
                        if candidate.get("code") == bottom_code
                    ),
                    None,
                )
                candidate = (
                    candidates[candidate_rank - 1]
                    if isinstance(candidate_rank, int)
                    and 1 <= candidate_rank <= len(candidates)
                    else None
                )
                candidate_confidence = (
                    candidate.get("confidence")
                    if isinstance(candidate, dict)
                    else None
                )
                badge_ratio = hand_reader._tenpai_badge_ratio(
                    img[y:y + height, x:x + width],
                )
                group_floor = recent_claim_floor.get("group_floor")
                pre_claim_codes = list(
                    recent_claim_floor.get("pre_claim_hand_codes") or [],
                )
                support_codes = list(
                    recent_claim_floor.get("claim_support_tiles") or [],
                )
                claim_code = recent_claim_floor.get("claim_code")
                planned_discard = recent_claim_floor.get(
                    "planned_post_claim_discard",
                )
                recognition_margin = recognition.get("margin")
                try:
                    normalized_pre_claim = [
                        parse(str(code)).code for code in pre_claim_codes
                    ]
                    normalized_support = [
                        parse(str(code)).code for code in support_codes
                    ]
                    normalized_claim = parse(str(claim_code)).code
                except (TypeError, ValueError):
                    normalized_pre_claim = []
                    normalized_support = []
                    normalized_claim = None
                expected_closed_lower_bound = (
                    len(normalized_pre_claim) - len(normalized_support)
                )
                current_closed_count = len(top) + len(bottom)
                pre_claim_counter = Counter(normalized_pre_claim)
                support_counter = Counter(normalized_support)
                support_is_subset = all(
                    pre_claim_counter[code] >= count
                    for code, count in support_counter.items()
                )
                expected_exact_counter = (
                    pre_claim_counter - support_counter
                    if support_is_subset
                    else Counter()
                )
                strict_claim_receipt = recent_claim_floor.get(
                    "strict_claim_hand_receipt",
                )
                receipt_codes = list(
                    (strict_claim_receipt or {}).get("codes") or [],
                )
                receipt_rows = (
                    (strict_claim_receipt or {}).get("rows") or {}
                )
                receipt_tiles = [
                    tile
                    for row_name in ("top", "bottom")
                    for tile in list(receipt_rows.get(row_name) or [])
                    if isinstance(tile, dict)
                ]
                planned_receipt_confidences = [
                    float(tile.get("confidence"))
                    for tile in receipt_tiles
                    if tile.get("code") == planned_discard
                    and isinstance(tile.get("confidence"), (int, float))
                    and not isinstance(tile.get("confidence"), bool)
                ]
                planned_receipt_confidence = (
                    max(planned_receipt_confidences)
                    if planned_receipt_confidences
                    else 0.0
                )
                pre_claim_receipt_exact = bool(
                    isinstance(strict_claim_receipt, dict)
                    and strict_claim_receipt.get("schema")
                    == "mayou.strict-claim-hand-receipt.v1"
                    and receipt_codes == normalized_pre_claim
                    and planned_receipt_confidence
                    >= MIN_BASELINE_PARTIAL_TILE_CONFIDENCE
                    and isinstance(
                        strict_claim_receipt.get("sample_sha256"), str,
                    )
                    and len(strict_claim_receipt["sample_sha256"]) == 64
                )
                reconstructed_current_counter = Counter(
                    code if code != "?" else bottom_code
                    for code, _confidence in top + bottom
                )
                exact_receipt_multiset_match = bool(
                    recent_claim_floor.get("pre_claim_hand_is_exact") is True
                    and pre_claim_receipt_exact
                    and support_is_subset
                    and current_closed_count == expected_closed_lower_bound
                    and reconstructed_current_counter
                    == expected_exact_counter
                )
                lower_bound_plus_one_match = bool(
                    current_closed_count
                    == expected_closed_lower_bound + 1
                )
                expected_claim_group = Counter(
                    normalized_support + (
                        [normalized_claim] if normalized_claim else []
                    ),
                )
                claim_columns = list(self_layout.get("columns") or [])
                claim_group_visible = bool(
                    len(normalized_support) == 2
                    and normalized_claim is not None
                    and any(
                        int(column.get("visible_slots") or 0) == 3
                        and Counter(
                            tile.get("code")
                            for tile in column.get("visible_tiles") or []
                            if tile.get("code") != "?"
                        ) == expected_claim_group
                        for column in claim_columns
                    )
                )
                chi_choice_support_only_columns = [
                    column
                    for column in claim_columns
                    if (
                        int(column.get("visible_slots") or 0) == 3
                        and int(column.get("face_count") or 0) == 3
                        and int(column.get("back_count") or 0) == 0
                        and column.get("type_hint")
                        in {"chi", "exposed_group_unknown"}
                        and Counter(
                            tile.get("code")
                            for tile in column.get("visible_tiles") or []
                            if (
                                tile.get("code") != "?"
                                and float(tile.get("confidence") or 0.0)
                                >= MIN_STRATEGY_TILE_CONFIDENCE
                            )
                        ) == support_counter
                        and len(column.get("identity_candidates") or []) == 3
                        and sum(
                            candidate.get("ambiguous") is True
                            for candidate in (
                                column.get("identity_candidates") or []
                            )
                        ) == 1
                        and Counter(
                            candidate.get("code")
                            for candidate in (
                                column.get("identity_candidates") or []
                            )
                            if (
                                candidate.get("ambiguous") is not True
                                and float(candidate.get("confidence") or 0.0)
                                >= MIN_STRATEGY_TILE_CONFIDENCE
                            )
                        ) == support_counter
                    )
                ]
                chi_choice_support_only_group_confirmed = bool(
                    exact_receipt_multiset_match
                    and recent_claim_floor.get("claim_action") == "chi"
                    and event_chain.get("mode") == "verified_chi_choice"
                    and len(normalized_support) == 2
                    and normalized_claim is not None
                    and len(chi_choice_support_only_columns) == 1
                    and isinstance(group_floor, int)
                    and not isinstance(group_floor, bool)
                    and int(self_layout.get("column_count") or 0)
                    == group_floor
                    and logical_meld_tile_count(self_layout)
                    == meld_tile_floor
                    and len(claim_columns) == group_floor
                    and current_closed_count == expected_closed_lower_bound
                    and planned_receipt_confidence
                    >= MIN_BASELINE_PARTIAL_TILE_CONFIDENCE
                    and int(quality.get("proven_visible_quad_count") or 0)
                    == 0
                    and int(quality.get("inferred_occluded_quad_count") or 0)
                    == 0
                )
                guide_occluded_claim_column = bool(
                    exact_receipt_multiset_match
                    and recent_claim_floor.get("claim_action") == "chi"
                    and recent_claim_floor.get("prior_meld_tile_count") == 0
                    and group_floor == 1
                    and int(self_layout.get("column_count") or 0) == 1
                    and len(claim_columns) == 1
                    and self_layout.get("tile_identity_pending") is True
                    and claim_columns[0].get("type_hint") == "quad_unknown"
                    and int(claim_columns[0].get("visible_slots") or 0) == 4
                    and int(claim_columns[0].get("face_count") or 0) == 2
                    and int(claim_columns[0].get("back_count") or 0) == 1
                    and int(quality.get("proven_visible_quad_count") or 0)
                    == 0
                    and int(quality.get("inferred_occluded_quad_count") or 0)
                    == 0
                )
                peng_pair_columns = [
                    column
                    for column in claim_columns
                    if (
                        int(column.get("visible_slots") or 0) == 2
                        and int(column.get("face_count") or 0) == 2
                        and int(column.get("back_count") or 0) == 0
                        and column.get("type_hint") == "group_unknown"
                        and Counter(
                            tile.get("code")
                            for tile in column.get("visible_tiles") or []
                            if (
                                tile.get("code") != "?"
                                and float(tile.get("confidence") or 0.0)
                                >= MIN_STRATEGY_TILE_CONFIDENCE
                            )
                        ) == Counter({normalized_claim: 2})
                    )
                ]
                peng_group_structurally_confirmed = bool(
                    exact_receipt_multiset_match
                    and recent_claim_floor.get("claim_action") == "peng"
                    and event_chain.get("mode") == "direct_claim_window"
                    and event_chain.get("claim_to_discard_event_gap")
                    in {1, 2}
                    and normalized_claim is not None
                    and Counter(normalized_support)
                    == Counter({normalized_claim: 2})
                    and len(peng_pair_columns) == 1
                    and isinstance(group_floor, int)
                    and not isinstance(group_floor, bool)
                    and int(self_layout.get("column_count") or 0)
                    == group_floor
                    and logical_meld_tile_count(self_layout)
                    == meld_tile_floor
                    and len(claim_columns) == group_floor
                    and current_closed_count == expected_closed_lower_bound
                    and planned_receipt_confidence
                    >= MIN_BASELINE_PARTIAL_TILE_CONFIDENCE
                    and int(quality.get("proven_visible_quad_count") or 0)
                    == 0
                    and int(quality.get("inferred_occluded_quad_count") or 0)
                    == 0
                )
                peng_receipt_aligned_identity = bool(
                    peng_group_structurally_confirmed
                    and bottom_code == planned_discard
                    and bottom_confidence
                    >= MIN_BASELINE_PARTIAL_TILE_CONFIDENCE
                )
                raw_candidate_aligned_identity = bool(
                    candidate_rank in {1, 2}
                    and isinstance(candidate_confidence, (int, float))
                    and float(candidate_confidence)
                    >= MIN_BASELINE_DUPLICATE_TOP_CONFIDENCE
                )
                chi_receipt_aligned_identity = bool(
                    exact_receipt_multiset_match
                    and recent_claim_floor.get("claim_action") == "chi"
                    and event_chain.get("mode") == "verified_chi_choice"
                    and candidate_rank is None
                    and claim_group_visible
                    and bottom_code == planned_discard
                    and bottom_confidence
                    >= MIN_BASELINE_PARTIAL_TILE_CONFIDENCE
                )
                aligned_bottom_support = bool(
                    bottom_code != "?"
                    and bottom_confidence
                    >= MIN_BASELINE_PARTIAL_TILE_CONFIDENCE
                    and (
                        raw_candidate_aligned_identity
                        or chi_receipt_aligned_identity
                        or peng_receipt_aligned_identity
                    )
                    and isinstance(recognition_margin, (int, float))
                    and float(recognition_margin)
                    <= MAX_BASELINE_CLAIM_TOP_CASE_SCORE_GAP
                    and badge_ratio
                    >= MIN_BASELINE_CLAIM_TING_BADGE_RATIO
                    and len(normalized_pre_claim) >= 1
                    and len(normalized_support) == 2
                    and (
                        lower_bound_plus_one_match
                        or exact_receipt_multiset_match
                    )
                    and (
                        event_chain.get("mode")
                        != "verified_chi_choice"
                        or pre_claim_receipt_exact
                    )
                    and (
                        claim_group_visible
                        or chi_choice_support_only_group_confirmed
                        or guide_occluded_claim_column
                        or peng_group_structurally_confirmed
                    )
                    and isinstance(planned_discard, str)
                    and planned_discard
                    and logical_meld_tile_count(self_layout)
                    == meld_tile_floor
                    and isinstance(group_floor, int)
                    and not isinstance(group_floor, bool)
                    and int(self_layout.get("column_count") or 0)
                    == group_floor
                    and (
                        guide_occluded_claim_column
                        or peng_group_structurally_confirmed
                        or all(
                            code == "?"
                            or confidence >= MIN_STRATEGY_TILE_CONFIDENCE
                            for code, confidence in top + bottom
                        )
                    )
                )
                if aligned_bottom_support:
                    inferred_code = bottom_code
                    inferred_confidence = max(
                        MIN_BASELINE_PARTIAL_TILE_CONFIDENCE,
                        float(
                            candidate_confidence
                            if raw_candidate_aligned_identity
                            else bottom_confidence
                        ),
                    )
                    aligned_bottom_support = {
                        "bottom_index": bottom_index,
                        "position_key": bottom_position.get(
                            "position_key",
                        ),
                        "confidence": float(bottom_confidence),
                    }

    if (
        event_chain.get("mode") == "verified_chi_choice"
        and not aligned_bottom_support
    ):
        return None
    if not same_top_stack_support and not aligned_bottom_support:
        return None

    known_counts = Counter(
        code for code, _confidence in top + bottom if code != "?"
    )
    if known_counts[inferred_code] >= DECK_COUNT_PER_KIND:
        return None

    recovered_top = list(top)
    recovered_top[unknown_index] = (
        inferred_code,
        float(inferred_confidence),
    )
    recovered_hand = {
        **hand,
        "top": recovered_top,
        "codes": [code for code, _confidence in recovered_top + bottom],
    }
    inferred = choose_strategy_discard_state(
        recovered_hand,
        pile_layouts,
        decision.get("discard_piles") or {},
    )
    selected_current_confidence = float(
        inferred.get("confidence") or 0.0
    )
    selected_confidence_proven = bool(
        selected_current_confidence
        >= MIN_BASELINE_PARTIAL_TILE_CONFIDENCE
        or (
            aligned_bottom_support
            and exact_receipt_multiset_match
            and planned_receipt_confidence
            >= MIN_BASELINE_PARTIAL_TILE_CONFIDENCE
            and selected_current_confidence >= MIN_STRATEGY_TILE_CONFIDENCE
        )
    )
    selected_matches_plan = bool(
        inferred.get("code")
        == recent_claim_floor.get("planned_post_claim_discard")
    )
    current_strict_receipt_authority = bool(
        aligned_bottom_support
        and exact_receipt_multiset_match
        and (
            guide_occluded_claim_column
            or peng_group_structurally_confirmed
        )
        and selected_current_confidence
        >= MIN_BASELINE_PARTIAL_TILE_CONFIDENCE
    )
    if (
        inferred.get("point") is None
        or inferred.get("decision_mode") != "strict"
        or not selected_confidence_proven
        or (
            aligned_bottom_support
            and not selected_matches_plan
            and not current_strict_receipt_authority
        )
    ):
        return None

    recovery_kind = (
        "recent_claim_tenpai_aligned_bottom_duplicate"
        if aligned_bottom_support
        else "recent_claim_same_stack_top_duplicate"
    )
    promoted_quality = dict(inferred.get("hand_quality") or {})
    if aligned_bottom_support:
        promoted_quality.update({
            "strategy_ready": True,
            "strict_strategy_ready": False,
            "claim_transaction_confirmed": True,
            "tenpai_aligned_stack_confirmed": True,
            "visual_strategy_threshold_unchanged": (
                MIN_STRATEGY_TILE_CONFIDENCE
            ),
        })
    recovery_proof = {
        "kind": recovery_kind,
        "position_key": unknown_position.get("position_key"),
        "inferred_code": inferred_code,
        "inferred_confidence": round(float(inferred_confidence), 4),
        "claim_event_id": recent_claim_floor.get("claim_event_id"),
        "discard_event_id": recent_claim_floor.get("discard_event_id"),
    }
    if aligned_bottom_support:
        recovery_proof.update({
            "event_gap": recent_claim_floor.get("event_gap"),
            "claim_choice_event_chain": event_chain,
            "tenpai_badge_ratio": round(float(badge_ratio), 4),
            "candidate_rank": candidate_rank,
            "candidate_confidence": round(
                float(
                    candidate_confidence
                    if raw_candidate_aligned_identity
                    else selected_current_confidence
                ),
                4,
            ),
            "aligned_identity_source": (
                "raw_top_candidate"
                if raw_candidate_aligned_identity
                else (
                    "strict_chi_receipt_multiset_and_bottom_duplicate"
                    if chi_receipt_aligned_identity
                    else "strict_receipt_multiset_and_bottom_duplicate"
                )
            ),
            "chi_choice_exact_receipt_aligned_identity": (
                chi_receipt_aligned_identity
            ),
            "aligned_bottom_support": aligned_bottom_support,
            "pre_claim_expected_closed_lower_bound": (
                expected_closed_lower_bound
            ),
            "observed_closed_count": current_closed_count,
            "lower_bound_gap": (
                current_closed_count - expected_closed_lower_bound
            ),
            "receipt_mode": (
                "exact_multiset"
                if exact_receipt_multiset_match
                else "lower_bound_plus_one"
            ),
            "pre_claim_hand_is_exact": bool(
                recent_claim_floor.get("pre_claim_hand_is_exact") is True
            ),
            "receipt_multiset_exact": exact_receipt_multiset_match,
            "strict_claim_receipt_sha256": (
                strict_claim_receipt.get("sample_sha256")
                if exact_receipt_multiset_match
                else None
            ),
            "planned_discard_pre_claim_confidence": round(
                float(planned_receipt_confidence), 4,
            ),
            "selected_current_confidence": round(
                selected_current_confidence, 4,
            ),
            "claim_group_visible": claim_group_visible,
            "chi_choice_support_only_group_confirmed": (
                chi_choice_support_only_group_confirmed
            ),
            "guide_occluded_claim_column": (
                guide_occluded_claim_column
            ),
            "peng_group_structurally_confirmed": (
                peng_group_structurally_confirmed
            ),
            "planned_discard": recent_claim_floor.get(
                "planned_post_claim_discard",
            ),
            "selected_matches_plan": selected_matches_plan,
            "decision_authority": (
                "current_strict_exact_multiset"
                if current_strict_receipt_authority
                else "pre_claim_plan_exact_multiset"
            ),
            "visual_strategy_threshold_unchanged": (
                MIN_STRATEGY_TILE_CONFIDENCE
            ),
        })
    return {
        **inferred,
        "status": "baseline_fallback",
        "decision_mode": (
            "baseline_recent_claim_tenpai_aligned_stack"
            if aligned_bottom_support
            else "baseline_partial_observation"
        ),
        "base_decision_mode": (
            "strict_transaction_reconstruction"
            if aligned_bottom_support
            else "strict"
        ),
        "strategy_ready": False,
        "baseline_progress_safe": True,
        "hand_quality": promoted_quality,
        "ambiguity_recovery": recovery_proof,
        "reason": (
            (
                "baseline-only post-claim recovery: one tenpai-badge "
                "obscured upper tile is corroborated by either a near-tied "
                "raw candidate or an exact claim-receipt multiset matching "
                "its aligned high-confidence lower duplicate; the exact "
                "claim event and meld floors hold, and a SHA-backed exact "
                "hand reconstruction selects an independently "
                "high-confidence current strict discard"
            )
            if aligned_bottom_support
            else (
                "baseline-only post-claim recovery: one raised tile has a "
                "same-stack high-confidence duplicate, the 15/16-tile "
                "structure is conserved, and the selected bottom tile is "
                "independently high-confidence"
            )
        ),
    }


def baseline_recent_chi_bi_ting_fallback(
    hand: dict,
    pile_layouts: dict,
    discard_piles: dict,
    decision: dict,
    recent_claim_floor: dict,
    *,
    img: np.ndarray | None = None,
    additional_pao_danger_codes: set[str] | None = None,
    frame_token: str | None = None,
) -> dict:
    """Recover one stable tenpai-masked tile after chi plus mandatory bi.

    The ordinary claim receipt describes one exposed group.  A mandatory bi
    creates a second group before the discard window, so this path requires
    the complete claim/choice/bi event chain, the exact structural meld delta,
    an exact closed-tile count, an aligned high-confidence lower duplicate,
    and three distinct masked-glyph frames.  Existing groups may precede the
    two new face-up groups, but at least one new group must visually corroborate
    its event-bound identity.  The selected discard must remain an
    independently readable lower-row tile and match the precomputed plan.
    """
    event_chain = _recent_claim_top_duplicate_event_chain(
        recent_claim_floor,
    )
    if (
        decision.get("point") is not None
        or decision.get("status") != "needs_review"
        or recent_claim_floor.get("claim_action") != "chi"
        or recent_claim_floor.get("bi_choice_verified") is not True
        or not isinstance(event_chain, dict)
        or event_chain.get("mode") != "verified_chi_bi_choice"
        or img is None
        or not isinstance(frame_token, str)
        or not frame_token
    ):
        return decision

    quality = decision.get("hand_quality") or {}
    reasons = list(quality.get("reasons") or [])
    previous_codes = list(
        recent_claim_floor.get("pre_claim_hand_codes") or [],
    )
    primary_support = list(
        recent_claim_floor.get("primary_claim_support_tiles") or [],
    )
    bi_support = list(
        recent_claim_floor.get("bi_support_tiles") or [],
    )
    combined_support = list(
        recent_claim_floor.get("claim_support_tiles") or [],
    )
    claim_code = recent_claim_floor.get("claim_code")
    bi_offered = recent_claim_floor.get("bi_offered_tile")
    try:
        previous_codes = [parse(str(code)).code for code in previous_codes]
        primary_support = [
            parse(str(code)).code for code in primary_support
        ]
        bi_support = [parse(str(code)).code for code in bi_support]
        combined_support = [
            parse(str(code)).code for code in combined_support
        ]
        claim_code = parse(str(claim_code)).code
        bi_offered = parse(str(bi_offered)).code
    except (TypeError, ValueError):
        return decision
    expected_closed_count = len(previous_codes) - len(combined_support)
    if (
        int(quality.get("unknown_count") or 0) != 1
        or quality.get("visible_total") != 15
        or quality.get("closed_tile_count") != expected_closed_count
        or expected_closed_count <= 0
        or len(primary_support) != 2
        or len(bi_support) != 2
        or combined_support != [*primary_support, *bi_support]
        or bi_offered != claim_code
        or bool(Counter(combined_support) - Counter(previous_codes))
        or not reasons
        or any(
            "unknown" not in reason
            and "minimum tile confidence" not in reason
            for reason in reasons
        )
    ):
        return decision

    prior_meld_tile_count = recent_claim_floor.get(
        "prior_meld_tile_count",
    )
    meld_tile_floor = recent_claim_floor.get("meld_tile_floor")
    group_floor = recent_claim_floor.get("group_floor")
    if (
        not isinstance(prior_meld_tile_count, int)
        or isinstance(prior_meld_tile_count, bool)
        or prior_meld_tile_count not in VALID_PRECLAIM_MELD_COUNTS
    ):
        return decision
    prior_group_count = prior_meld_tile_count // 3
    expected_meld_tile_floor = prior_meld_tile_count + 6
    expected_group_floor = prior_group_count + 2
    self_layout = pile_layouts.get("self") or {}
    columns = sorted(
        list(self_layout.get("columns") or []),
        key=lambda column: int(column.get("x") or 0),
    )
    if (
        meld_tile_floor != expected_meld_tile_floor
        or group_floor != expected_group_floor
        or logical_meld_tile_count(self_layout) != meld_tile_floor
        or int(self_layout.get("column_count") or 0) != group_floor
        or len(columns) != group_floor
        or any(
            int(column.get("visible_slots") or 0) != 3
            or int(column.get("face_count") or 0)
            + int(column.get("back_count") or 0) != 3
            for column in columns
        )
    ):
        return decision

    def group_key(codes: list[str]) -> tuple[tuple[str, int], ...]:
        return tuple(sorted(Counter(codes).items()))

    expected_groups = Counter([
        group_key([claim_code, *primary_support]),
        group_key([bi_offered, *bi_support]),
    ])
    new_columns = columns[prior_group_count:]
    if (
        len(new_columns) != 2
        or any(
            int(column.get("face_count") or 0) != 3
            or int(column.get("back_count") or 0) != 0
            for column in new_columns
        )
    ):
        return decision

    observed_groups = []
    for column in new_columns:
        visible_tiles = list(column.get("visible_tiles") or [])
        if len(visible_tiles) != 3 or any(
            tile.get("code") in {None, "?"}
            for tile in visible_tiles
        ):
            observed_groups.append(None)
            continue
        observed_groups.append(group_key([
            str(tile["code"]) for tile in visible_tiles
        ]))
    observed_group_counts = Counter(
        group for group in observed_groups if group is not None
    )
    visually_bound_group_count = sum(
        min(count, observed_group_counts.get(group, 0))
        for group, count in expected_groups.items()
    )
    if visually_bound_group_count < 1:
        return decision

    top = list(hand.get("top") or [])
    bottom = list(hand.get("bottom") or [])
    positions = hand.get("positions") or {}
    top_positions = list(positions.get("top") or [])
    bottom_positions = list(positions.get("bottom") or [])
    if (
        len(top) != len(top_positions)
        or len(bottom) != len(bottom_positions)
        or len(top) + len(bottom) != expected_closed_count
        or any(code == "?" for code, _confidence in bottom)
        or any(
            code != "?" and confidence < MIN_STRATEGY_TILE_CONFIDENCE
            for code, confidence in top + bottom
        )
    ):
        return decision
    unknown_indices = [
        index for index, (code, _confidence) in enumerate(top)
        if code == "?"
    ]
    if len(unknown_indices) != 1:
        return decision
    unknown_index = unknown_indices[0]
    unknown_position = top_positions[unknown_index]
    recognition = unknown_position.get("recognition") or {}
    if (
        recognition.get("ambiguous") is not True
        or unknown_position.get("level") != 1
    ):
        return decision
    try:
        x = int(unknown_position["x"])
        y = int(unknown_position["y"])
        width = int(unknown_position["w"])
        height = int(unknown_position["h"])
    except (KeyError, TypeError, ValueError):
        return decision
    if (
        x < 0
        or y < 0
        or width <= 0
        or height <= 0
        or x + width > img.shape[1]
        or y + height > img.shape[0]
    ):
        return decision
    top_center = float(x) + float(width) / 2.0
    aligned = [
        (index, tile, position)
        for index, (tile, position) in enumerate(
            zip(bottom, bottom_positions, strict=False),
        )
        if isinstance(position.get("x"), (int, float))
        and isinstance(position.get("w"), (int, float))
        and abs(
            float(position["x"])
            + float(position["w"]) / 2.0
            - top_center
        ) <= MAX_BASELINE_MULTI_TING_STACK_OFFSET
    ]
    if len(aligned) != 1:
        return decision
    bottom_index, (inferred_code, bottom_confidence), bottom_position = (
        aligned[0]
    )
    cell = img[y:y + height, x:x + width]
    badge_ratio = hand_reader._tenpai_badge_ratio(cell)
    masked = hand_reader.rank_glyph(
        hand_reader._suppress_tenpai_corner(cell),
        hand_reader.load_templates(),
        context="baseline_claim_bi_ting",
        template_contexts=("hand_ting", "hand_top", "hand"),
    )
    temporal_candidate = bool(
        inferred_code != "?"
        and bottom_confidence >= MIN_BASELINE_PARTIAL_TILE_CONFIDENCE
        and badge_ratio >= MIN_BASELINE_CLAIM_TING_BADGE_RATIO
        and not masked.ambiguous
        and masked.code == inferred_code
        and masked.score >= MIN_BASELINE_CLAIM_TING_TEMPORAL_CONFIDENCE
        and masked.margin >= MIN_BASELINE_CLAIM_TING_TEMPORAL_MARGIN
        and Counter(code for code, _confidence in top + bottom)[
            inferred_code
        ] < DECK_COUNT_PER_KIND
    )
    memory = recent_claim_floor.setdefault("_bi_ting_memory", {})
    if not temporal_candidate or not isinstance(memory, dict):
        if isinstance(memory, dict):
            memory.clear()
        return decision
    temporal_identity = json.dumps({
        "controller_epoch": recent_claim_floor.get("controller_epoch"),
        "claim_event_id": recent_claim_floor.get("claim_event_id"),
        "choice_event_id": recent_claim_floor.get(
            "selected_choice_event_id",
        ),
        "bi_choice_event_id": recent_claim_floor.get(
            "bi_choice_event_id",
        ),
        "discard_event_id": recent_claim_floor.get("discard_event_id"),
        "unknown_position_key": unknown_position.get("position_key"),
        "inferred_code": inferred_code,
        "bottom_position_key": bottom_position.get("position_key"),
        "expected_groups": sorted(expected_groups.elements()),
    }, ensure_ascii=True, sort_keys=True)
    if memory.get("identity") != temporal_identity:
        memory.clear()
        memory.update({
            "identity": temporal_identity,
            "frames": 0,
            "first_frame_token": frame_token,
        })
    if memory.get("last_frame_token") != frame_token:
        memory["last_frame_token"] = frame_token
        memory["frames"] = int(memory.get("frames", 0)) + 1
    temporal_frames = int(memory.get("frames", 0))
    if temporal_frames < RECENT_CLAIM_TING_TEMPORAL_MIN_FRAMES:
        return decision

    recovered_top = list(top)
    recovered_top[unknown_index] = (
        inferred_code,
        max(
            MIN_STRATEGY_TILE_CONFIDENCE,
            min(float(bottom_confidence), float(masked.score)),
        ),
    )
    recovered_hand = {
        **hand,
        "top": recovered_top,
        "codes": [
            code for code, _confidence in recovered_top + bottom
        ],
    }
    inferred = choose_strategy_discard_state(
        recovered_hand,
        pile_layouts,
        discard_piles,
        additional_pao_danger_codes=additional_pao_danger_codes,
    )
    planned_discard = recent_claim_floor.get("planned_post_claim_discard")
    strict_selected_index = inferred.get("bottom_index")
    selected_matches_plan = bool(inferred.get("code") == planned_discard)
    receipt_remaining = Counter(previous_codes)
    receipt_remaining.subtract(combined_support)
    receipt_remaining += Counter()
    recovered_counts = Counter(
        code for code, _confidence in recovered_top + bottom
    )
    receipt_plan_override = bool(
        prior_group_count > 0
        and planned_discard == inferred_code
        and bottom[bottom_index][0] == planned_discard
        and sum(receipt_remaining.values()) == expected_closed_count
        and receipt_remaining.get(str(planned_discard), 0) > 0
        and receipt_remaining.get(str(planned_discard), 0)
        == recovered_counts.get(str(planned_discard), 0)
    )
    if (
        inferred.get("point") is None
        or inferred.get("decision_mode") != "strict"
        or not (selected_matches_plan or receipt_plan_override)
    ):
        return decision
    selected_index = (
        strict_selected_index if selected_matches_plan else bottom_index
    )
    if (
        not isinstance(selected_index, int)
        or isinstance(selected_index, bool)
        or not 0 <= selected_index < len(bottom)
        or bottom[selected_index][0] != planned_discard
        or bottom[selected_index][1] < MIN_BASELINE_PARTIAL_TILE_CONFIDENCE
    ):
        return decision
    selected_position = bottom_positions[selected_index]
    selected_point = (
        int(selected_position["x"] + selected_position["w"] / 2),
        int(selected_position["y"] + selected_position["h"] / 2),
    )
    selected_confidence = float(bottom[selected_index][1])

    promoted_quality = dict(inferred.get("hand_quality") or {})
    promoted_quality.update({
        "strategy_ready": True,
        "strict_strategy_ready": False,
        "claim_transaction_confirmed": True,
        "chi_bi_ting_temporal_confirmed": True,
        "visual_strategy_threshold_unchanged": (
            MIN_STRATEGY_TILE_CONFIDENCE
        ),
    })
    return {
        **inferred,
        "point": selected_point,
        "code": planned_discard,
        "confidence": round(selected_confidence, 2),
        "bottom_index": selected_index,
        "selected_tile_evidence": {
            "position_key": selected_position.get("position_key"),
            "point": list(selected_point),
            "code": planned_discard,
            "confidence": round(selected_confidence, 4),
            "best_code": (
                selected_position.get("recognition") or {}
            ).get("best_code"),
            "runner_up_code": (
                selected_position.get("recognition") or {}
            ).get("runner_up_code"),
            "runner_up_confidence": (
                selected_position.get("recognition") or {}
            ).get("runner_up_confidence"),
            "margin": (
                selected_position.get("recognition") or {}
            ).get("margin"),
            "ambiguous": (
                selected_position.get("recognition") or {}
            ).get("ambiguous"),
        },
        "status": "baseline_fallback",
        "decision_mode": "baseline_recent_chi_bi_ting_temporal",
        "base_decision_mode": "strict_transaction_reconstruction",
        "strategy_ready": False,
        "baseline_progress_safe": True,
        "hand_quality": promoted_quality,
        "chi_bi_ting_proof": {
            "schema": "mayou.baseline-chi-bi-ting-temporal.v1",
            "event_chain": event_chain,
            "pre_claim_codes": previous_codes,
            "primary_support_tiles": primary_support,
            "bi_support_tiles": bi_support,
            "expected_closed_count": expected_closed_count,
            "observed_closed_count": len(top) + len(bottom),
        "prior_meld_tile_count": prior_meld_tile_count,
        "prior_group_count": prior_group_count,
        "expected_groups": sorted(expected_groups.elements()),
        "observed_new_groups": [
            group for group in observed_groups if group is not None
        ],
        "visually_bound_new_group_count": visually_bound_group_count,
        "new_group_structure_confirmed": True,
            "unknown_position_key": unknown_position.get("position_key"),
            "inferred_code": inferred_code,
            "tenpai_badge_ratio": round(float(badge_ratio), 4),
            "masked_code": masked.code,
            "masked_confidence": round(float(masked.score), 4),
            "masked_margin": round(float(masked.margin), 4),
            "temporal_frames": temporal_frames,
            "temporal_min_frames": (
                RECENT_CLAIM_TING_TEMPORAL_MIN_FRAMES
            ),
            "aligned_bottom_index": bottom_index,
            "aligned_bottom_position_key": bottom_position.get(
                "position_key",
            ),
            "aligned_bottom_confidence": round(
                float(bottom_confidence), 4,
            ),
            "planned_discard": recent_claim_floor.get(
                "planned_post_claim_discard",
            ),
            "strict_strategy_discard": inferred.get("code"),
            "selected_discard": planned_discard,
            "selected_matches_plan": selected_matches_plan,
            "receipt_plan_override": receipt_plan_override,
            "receipt_planned_code_count": receipt_remaining.get(
                str(planned_discard), 0,
            ),
            "recovered_planned_code_count": recovered_counts.get(
                str(planned_discard), 0,
            ),
            "selected_bottom_index": selected_index,
            "selected_confidence": round(
                selected_confidence, 4,
            ),
            "visual_strategy_threshold_unchanged": (
                MIN_STRATEGY_TILE_CONFIDENCE
            ),
        },
        "reason": (
            "baseline-only event recovery: exact chi, selected chi, and "
            "mandatory bi receipts prove the two new groups after an "
            "existing meld; three distinct frames agree on the tenpai-"
            "masked upper identity and its aligned high-confidence lower "
            "duplicate, whose count matches the exact transaction receipt "
            "and the event-bound planned discard"
            if receipt_plan_override else
            "baseline-only event recovery: the exact chi, selected chi, "
            "and mandatory bi events bind two exposed groups; three "
            "distinct frames agree on the tenpai-masked upper identity "
            "and its aligned lower duplicate, while strict strategy "
            "selects that independently high-confidence lower tile "
            "exactly as planned"
        ),
    }


def _normalize_exact_claim_no_quad_layout(
    pile_layouts: dict,
    recent_claim_floor: dict,
) -> tuple[dict, bool]:
    """Reject one false visual quad when an exact claim receipt proves triples."""
    meld_tile_floor = recent_claim_floor.get("meld_tile_floor")
    group_floor = recent_claim_floor.get("group_floor")
    if (
        not isinstance(meld_tile_floor, int)
        or isinstance(meld_tile_floor, bool)
        or not isinstance(group_floor, int)
        or isinstance(group_floor, bool)
    ):
        return pile_layouts, False

    self_layout = pile_layouts.get("self") or {}
    visual_columns = list(self_layout.get("columns") or [])
    quad_hints = {"pao", "ti", "ti_or_pao", "quad_unknown"}
    if not (
        recent_claim_floor.get("pre_claim_hand_is_exact") is True
        and recent_claim_floor.get("claim_action") in CLAIM_ACTIONS
        and recent_claim_floor.get("prior_meld_tile_count")
        == 3 * (group_floor - 1)
        and meld_tile_floor == 3 * group_floor
        and len(visual_columns) == group_floor
        and logical_meld_tile_count(self_layout) == meld_tile_floor + 1
        and sum(
            column.get("type_hint") in quad_hints
            and _column_receipt_summary(column)[
                "proven_non_occluded_quad"
            ]
            for column in visual_columns
        )
        == 1
    ):
        return pile_layouts, False

    normalized_columns = []
    for column in visual_columns:
        normalized = dict(column)
        if normalized.get("type_hint") in quad_hints:
            normalized.update({
                "visible_slots": 3,
                "group_size": 3,
                "type_hint": "recent_claim",
                "receipt_normalized_from_quad": True,
            })
        normalized_columns.append(normalized)
    normalized_self_layout = {
        **self_layout,
        "columns": normalized_columns,
        "receipt_normalized_no_quad": True,
    }
    if logical_meld_tile_count(normalized_self_layout) != meld_tile_floor:
        return pile_layouts, False
    return {
        **pile_layouts,
        "self": normalized_self_layout,
    }, True


def baseline_recent_claim_multi_ting_stack_fallback(
    hand: dict,
    pile_layouts: dict,
    discard_piles: dict,
    decision: dict,
    recent_claim_floor: dict,
    *,
    img: np.ndarray | None = None,
    additional_pao_danger_codes: set[str] | None = None,
) -> dict:
    """Recover two badge-obscured upper tiles from a strict claim receipt.

    This is deliberately event-bound. Each unknown upper tile must carry a
    tenpai badge, align with a high-confidence lower tile of the inferred
    identity, and have either raw or corner-masked glyph corroboration. The
    two assignments must exactly equal the unique post-claim multiset gap.
    """
    if (
        decision.get("point") is not None
        or decision.get("status") != "needs_review"
        or recent_claim_floor.get("claim_action") not in CLAIM_ACTIONS
        or recent_claim_floor.get("event_gap") not in {1, 2}
        or img is None
    ):
        return decision

    quality = decision.get("hand_quality") or {}
    reasons = list(quality.get("reasons") or [])
    if (
        int(quality.get("unknown_count") or 0) != 2
        or quality.get("visible_total") not in (15, 16)
        or not reasons
        or any(
            "unknown" not in reason
            and "minimum tile confidence" not in reason
            for reason in reasons
        )
    ):
        return decision

    previous_codes = list(
        recent_claim_floor.get("pre_claim_hand_codes") or [],
    )
    support_codes = list(
        recent_claim_floor.get("claim_support_tiles") or [],
    )
    try:
        previous_codes = [parse(str(code)).code for code in previous_codes]
        support_codes = [parse(str(code)).code for code in support_codes]
    except (TypeError, ValueError):
        return decision
    if len(support_codes) != 2:
        return decision

    expected_counts = Counter(previous_codes)
    support_counts = Counter(support_codes)
    if support_counts - expected_counts:
        return decision
    expected_counts.subtract(support_counts)
    expected_counts += Counter()
    top = list(hand.get("top") or [])
    bottom = list(hand.get("bottom") or [])
    positions = hand.get("positions") or {}
    top_positions = list(positions.get("top") or [])
    bottom_positions = list(positions.get("bottom") or [])
    expected_closed_count = sum(expected_counts.values())
    if (
        len(top) != len(top_positions)
        or len(bottom) != len(bottom_positions)
        or len(top) + len(bottom) != expected_closed_count
        or quality.get("closed_tile_count") != expected_closed_count
        or any(code == "?" for code, _confidence in bottom)
        or any(
            code != "?" and confidence < MIN_STRATEGY_TILE_CONFIDENCE
            for code, confidence in top + bottom
        )
    ):
        return decision

    unknown_indices = [
        index for index, (code, _confidence) in enumerate(top)
        if code == "?"
    ]
    if len(unknown_indices) != 2:
        return decision

    known_counts = Counter(
        code for code, _confidence in top + bottom if code != "?"
    )
    if known_counts - expected_counts:
        return decision
    missing_counts = expected_counts - known_counts
    if sum(missing_counts.values()) != 2:
        return decision

    meld_tile_floor = recent_claim_floor.get("meld_tile_floor")
    group_floor = recent_claim_floor.get("group_floor")
    effective_pile_layouts, _meld_layout_receipt_normalized = (
        _normalize_exact_claim_no_quad_layout(
            pile_layouts,
            recent_claim_floor,
        )
    )
    self_layout = effective_pile_layouts.get("self") or {}
    if (
        not isinstance(meld_tile_floor, int)
        or isinstance(meld_tile_floor, bool)
        or not isinstance(group_floor, int)
        or isinstance(group_floor, bool)
        or logical_meld_tile_count(self_layout) != meld_tile_floor
        or int(self_layout.get("column_count") or 0) != group_floor
    ):
        return decision

    templates = hand_reader.load_templates()
    recovered_top = list(top)
    assigned_counts: Counter[str] = Counter()
    tile_proofs = []
    for unknown_index in unknown_indices:
        position = top_positions[unknown_index]
        recognition = position.get("recognition") or {}
        if not recognition.get("ambiguous"):
            return decision
        try:
            x = int(position["x"])
            y = int(position["y"])
            width = int(position["w"])
            height = int(position["h"])
        except (KeyError, TypeError, ValueError):
            return decision
        if (
            x < 0
            or y < 0
            or width <= 0
            or height <= 0
            or x + width > img.shape[1]
            or y + height > img.shape[0]
        ):
            return decision

        top_center = float(x) + float(width) / 2.0
        aligned = [
            (index, tile, bottom_position)
            for index, (tile, bottom_position) in enumerate(
                zip(bottom, bottom_positions, strict=False)
            )
            if isinstance(bottom_position.get("x"), (int, float))
            and isinstance(bottom_position.get("w"), (int, float))
            and abs(
                float(bottom_position["x"])
                + float(bottom_position["w"]) / 2.0
                - top_center
            ) <= MAX_BASELINE_MULTI_TING_STACK_OFFSET
        ]
        if len(aligned) != 1:
            return decision
        bottom_index, (inferred_code, support_confidence), bottom_position = (
            aligned[0]
        )
        if (
            inferred_code == "?"
            or support_confidence < MIN_BASELINE_PARTIAL_TILE_CONFIDENCE
            or assigned_counts[inferred_code] >= missing_counts[inferred_code]
        ):
            return decision

        cell = img[y:y + height, x:x + width]
        badge_ratio = hand_reader._tenpai_badge_ratio(cell)
        if badge_ratio < MIN_BASELINE_CLAIM_TING_BADGE_RATIO:
            return decision
        masked = hand_reader.rank_glyph(
            hand_reader._suppress_tenpai_corner(cell),
            templates,
            context="baseline_claim_multi_ting_stack",
            template_contexts=("hand_ting", "hand_top", "hand"),
        )
        raw_confidence = recognition.get("confidence")
        raw_match = bool(
            recognition.get("best_code") == inferred_code
            and isinstance(raw_confidence, (int, float))
            and float(raw_confidence)
            >= MIN_BASELINE_MULTI_TING_RAW_CONFIDENCE
        )
        masked_match = bool(
            not masked.ambiguous
            and masked.code == inferred_code
            and masked.score >= MIN_BASELINE_CLAIM_TING_MASKED_CONFIDENCE
            and masked.margin >= MIN_BASELINE_CLAIM_TING_MASKED_MARGIN
        )
        if not (raw_match or masked_match):
            return decision

        visual_confidence = max(
            float(raw_confidence) if raw_match else 0.0,
            float(masked.score) if masked_match else 0.0,
        )
        recovered_confidence = max(
            MIN_BASELINE_PARTIAL_TILE_CONFIDENCE,
            min(float(support_confidence), visual_confidence),
        )
        recovered_top[unknown_index] = (
            inferred_code,
            recovered_confidence,
        )
        assigned_counts[inferred_code] += 1
        tile_proofs.append({
            "unknown_index": unknown_index,
            "position_key": position.get("position_key"),
            "inferred_code": inferred_code,
            "badge_ratio": round(float(badge_ratio), 4),
            "raw_best_code": recognition.get("best_code"),
            "raw_confidence": (
                round(float(raw_confidence), 4)
                if isinstance(raw_confidence, (int, float))
                else None
            ),
            "raw_match": raw_match,
            "masked_code": masked.code,
            "masked_confidence": round(float(masked.score), 4),
            "masked_margin": round(float(masked.margin), 4),
            "masked_match": masked_match,
            "aligned_bottom_index": bottom_index,
            "aligned_bottom_position_key": bottom_position.get(
                "position_key",
            ),
            "aligned_bottom_confidence": round(
                float(support_confidence), 4,
            ),
            "recovered_confidence": round(
                float(recovered_confidence), 4,
            ),
        })

    if assigned_counts != missing_counts:
        return decision

    recovered_hand = {
        **hand,
        "top": recovered_top,
        "codes": [
            code for code, _confidence in recovered_top + bottom
        ],
    }
    inferred = choose_strategy_discard_state(
        recovered_hand,
        effective_pile_layouts,
        discard_piles,
        additional_pao_danger_codes=additional_pao_danger_codes,
    )
    selected_index = inferred.get("bottom_index")
    planned_discard = recent_claim_floor.get(
        "planned_post_claim_discard",
    )
    ranked_options = list(inferred.get("ranked_options") or [])
    selected_option = next(
        (
            option for option in ranked_options
            if option.get("code") == inferred.get("code")
        ),
        None,
    )
    planned_option = next(
        (
            option for option in ranked_options
            if option.get("code") == planned_discard
        ),
        None,
    )
    recomputed_plan_safe = bool(
        isinstance(selected_option, dict)
        and isinstance(planned_option, dict)
        and selected_option.get("pao_danger") is False
        and planned_option.get("pao_danger") is False
        and isinstance(selected_option.get("shanten_after"), int)
        and isinstance(planned_option.get("shanten_after"), int)
        and selected_option["shanten_after"]
        <= planned_option["shanten_after"]
    )
    if (
        inferred.get("point") is None
        or inferred.get("decision_mode") != "strict"
        or not recomputed_plan_safe
        or not isinstance(selected_index, int)
        or isinstance(selected_index, bool)
        or not 0 <= selected_index < len(bottom)
        or bottom[selected_index][0] != inferred.get("code")
        or bottom[selected_index][1]
        < MIN_BASELINE_PARTIAL_TILE_CONFIDENCE
    ):
        return decision

    promoted_quality = dict(inferred.get("hand_quality") or {})
    promoted_quality.update({
        "strategy_ready": True,
        "strict_strategy_ready": False,
        "claim_transaction_confirmed": True,
        "multi_ting_stack_confirmed": True,
        "visual_strategy_threshold_unchanged": (
            MIN_STRATEGY_TILE_CONFIDENCE
        ),
    })
    return {
        **inferred,
        "status": "baseline_fallback",
        "decision_mode": "baseline_recent_claim_multi_ting_stack_receipt",
        "base_decision_mode": "strict_transaction_reconstruction",
        "strategy_ready": False,
        "baseline_progress_safe": True,
        "hand_quality": promoted_quality,
        "multi_ting_stack_receipt_proof": {
            "schema": "mayou.baseline-claim-multi-ting-stack.v1",
            "controller_epoch": recent_claim_floor.get(
                "controller_epoch",
            ),
            "claim_event_id": recent_claim_floor.get("claim_event_id"),
            "discard_event_id": recent_claim_floor.get(
                "discard_event_id",
            ),
            "event_gap": recent_claim_floor.get("event_gap"),
            "claim_action": recent_claim_floor.get("claim_action"),
            "pre_claim_codes": previous_codes,
            "consumed_codes": support_codes,
            "expected_post_claim_counts": dict(expected_counts),
            "observed_known_counts": dict(known_counts),
            "missing_counts": dict(missing_counts),
            "assigned_counts": dict(assigned_counts),
            "tile_proofs": tile_proofs,
            "planned_discard": planned_discard,
            "selected_discard": inferred.get("code"),
            "selected_matches_plan": (
                inferred.get("code") == planned_discard
            ),
            "recomputed_plan_safe": recomputed_plan_safe,
            "selected_shanten_after": selected_option.get(
                "shanten_after",
            ),
            "planned_shanten_after": planned_option.get(
                "shanten_after",
            ),
            "selected_bottom_index": selected_index,
            "selected_confidence": round(
                float(bottom[selected_index][1]), 4,
            ),
            "visual_strategy_threshold_unchanged": (
                MIN_STRATEGY_TILE_CONFIDENCE
            ),
        },
        "reason": (
            "baseline-only event receipt: the exact pre-claim hand minus "
            "the consumed support tiles leaves two unique identities; each "
            "badge-obscured upper tile aligns with a high-confidence lower "
            "duplicate and has raw or masked glyph corroboration; strict "
            "strategy selects an independent high-confidence lower tile "
            "without worsening the pre-claim plan's shanten"
        ),
    }


def baseline_recent_claim_multiset_receipt_fallback(
    hand: dict,
    pile_layouts: dict,
    discard_piles: dict,
    decision: dict,
    recent_claim_floor: dict,
    *,
    img: np.ndarray | None = None,
    additional_pao_danger_codes: set[str] | None = None,
    frame_token: str | None = None,
) -> dict:
    """Recover one obscured identity from an exact claim receipt."""
    event_gap = recent_claim_floor.get("event_gap")
    if (
        decision.get("point") is not None
        or decision.get("status") != "needs_review"
        or recent_claim_floor.get("claim_action") not in CLAIM_ACTIONS
        or not isinstance(event_gap, int)
        or isinstance(event_gap, bool)
        or event_gap not in range(1, RECENT_CLAIM_MAX_EVENT_GAP + 1)
    ):
        return decision

    quality = decision.get("hand_quality") or {}
    reasons = list(quality.get("reasons") or [])
    if (
        int(quality.get("unknown_count") or 0) != 1
        or not reasons
        or any(
            "unknown" not in reason
            and "minimum tile confidence" not in reason
            for reason in reasons
        )
    ):
        return decision

    previous_codes = list(
        recent_claim_floor.get("pre_claim_hand_codes") or [],
    )
    support_codes = list(
        recent_claim_floor.get("claim_support_tiles") or [],
    )
    try:
        previous_codes = [parse(str(code)).code for code in previous_codes]
        support_codes = [parse(str(code)).code for code in support_codes]
    except (TypeError, ValueError):
        return decision
    if len(support_codes) != 2:
        return decision

    expected_counts = Counter(previous_codes)
    support_counts = Counter(support_codes)
    if support_counts - expected_counts:
        return decision
    expected_counts.subtract(support_counts)
    expected_counts += Counter()

    top = list(hand.get("top") or [])
    bottom = list(hand.get("bottom") or [])
    positions = hand.get("positions") or {}
    top_positions = list(positions.get("top") or [])
    bottom_positions = list(positions.get("bottom") or [])
    expected_closed_count = sum(expected_counts.values())
    planned_discard = recent_claim_floor.get(
        "planned_post_claim_discard",
    )
    try:
        planned_discard = parse(str(planned_discard)).code
    except (TypeError, ValueError):
        return decision

    sub_strict_tiles = [
        (row_name, index, code, confidence, position)
        for row_name, tiles, tile_positions in (
            ("top", top, top_positions),
            ("bottom", bottom, bottom_positions),
        )
        for index, ((code, confidence), position) in enumerate(
            zip(tiles, tile_positions, strict=False)
        )
        if code != "?" and confidence < MIN_STRATEGY_TILE_CONFIDENCE
    ]
    selected_receipt_evidence = None
    if len(sub_strict_tiles) == 1:
        row_name, index, code, confidence, position = sub_strict_tiles[0]
        recognition = position.get("recognition") or {}
        margin = recognition.get("margin")
        if (
            row_name == "bottom"
            and code == planned_discard
            and confidence
            >= MIN_BASELINE_CLAIM_RECEIPT_SELECTED_CONFIDENCE
            and recognition.get("best_code") == code
            and recognition.get("ambiguous") is False
            and isinstance(margin, (int, float))
            and float(margin)
            >= MIN_BASELINE_CLAIM_RECEIPT_SELECTED_MARGIN
        ):
            selected_receipt_evidence = {
                "bottom_index": index,
                "position_key": position.get("position_key"),
                "code": code,
                "confidence": float(confidence),
                "margin": float(margin),
            }
    if (
        len(top) != len(top_positions)
        or len(bottom) != len(bottom_positions)
        or len(top) + len(bottom) != expected_closed_count
        or quality.get("closed_tile_count") != expected_closed_count
        or (
            bool(sub_strict_tiles)
            and selected_receipt_evidence is None
        )
    ):
        return decision

    claim_code = recent_claim_floor.get("claim_code")
    try:
        claim_code = parse(str(claim_code)).code
    except (TypeError, ValueError):
        return decision
    exact_chi_transaction = bool(
        recent_claim_floor.get("claim_action") == "chi"
        and any(code != claim_code for code in support_codes)
    )
    if event_gap > 2 and not exact_chi_transaction:
        return decision

    unknown_positions = [
        (row_name, index, position)
        for row_name, tiles, tile_positions in (
            ("top", top, top_positions),
            ("bottom", bottom, bottom_positions),
        )
        for index, ((code, _confidence), position) in enumerate(
            zip(tiles, tile_positions, strict=False)
        )
        if code == "?"
    ]
    if len(unknown_positions) != 1:
        return decision
    unknown_row, unknown_index, unknown_position = unknown_positions[0]

    known_counts = Counter(
        code for code, _confidence in top + bottom if code != "?"
    )
    if known_counts - expected_counts:
        return decision
    missing_counts = expected_counts - known_counts
    if sum(missing_counts.values()) != 1:
        return decision
    inferred_code = next(iter(missing_counts))

    recognition = unknown_position.get("recognition") or {}
    candidate = next(
        (
            item for item in recognition.get("candidates") or []
            if item.get("code") == inferred_code
        ),
        None,
    )
    candidate_confidence = (
        candidate.get("confidence") if isinstance(candidate, dict) else None
    )
    recognition_margin = recognition.get("margin")
    top_case_receipt_resolution = False
    if (
        unknown_row == "top"
        and recognition.get("best_code") != inferred_code
        and isinstance(candidate_confidence, (int, float))
    ):
        candidates = list(recognition.get("candidates") or [])
        best_candidate = candidates[0] if candidates else None
        inferred_candidate_index = next(
            (
                index for index, item in enumerate(candidates)
                if item.get("code") == inferred_code
            ),
            None,
        )
        try:
            best_tile = parse(str(recognition.get("best_code")))
            inferred_tile = parse(str(inferred_code))
        except (TypeError, ValueError):
            best_tile = None
            inferred_tile = None
        best_confidence = (
            best_candidate.get("confidence")
            if isinstance(best_candidate, dict)
            else None
        )
        top_case_receipt_resolution = bool(
            recognition.get("ambiguous")
            and inferred_candidate_index == 1
            and isinstance(best_confidence, (int, float))
            and isinstance(recognition_margin, (int, float))
            and best_tile is not None
            and inferred_tile is not None
            and best_tile.num == inferred_tile.num
            and best_tile.case != inferred_tile.case
            and float(best_confidence) - float(candidate_confidence)
            <= MAX_BASELINE_CLAIM_TOP_CASE_SCORE_GAP
            and float(recognition_margin)
            <= MAX_BASELINE_CLAIM_TOP_CASE_SCORE_GAP
        )
    top_ting_receipt_resolution = False
    top_ting_temporal_candidate = False
    top_ting_temporal_resolution = False
    top_ting_temporal_frames = 0
    top_ting_badge_ratio = None
    top_ting_masked = None
    if (
        unknown_row == "top"
        and not top_case_receipt_resolution
        and recognition.get("ambiguous")
        and img is not None
    ):
        try:
            x = int(unknown_position["x"])
            y = int(unknown_position["y"])
            width = int(unknown_position["w"])
            height = int(unknown_position["h"])
        except (KeyError, TypeError, ValueError):
            x = y = width = height = 0
        if (
            x >= 0
            and y >= 0
            and width > 0
            and height > 0
            and x + width <= img.shape[1]
            and y + height <= img.shape[0]
        ):
            cell = img[y:y + height, x:x + width]
            top_ting_badge_ratio = hand_reader._tenpai_badge_ratio(cell)
            if (
                top_ting_badge_ratio
                >= MIN_BASELINE_CLAIM_TING_BADGE_RATIO
            ):
                top_ting_masked = hand_reader.rank_glyph(
                    hand_reader._suppress_tenpai_corner(cell),
                    hand_reader.load_templates(),
                    context="baseline_claim_ting_receipt",
                    template_contexts=("hand_ting", "hand_top", "hand"),
                )
                top_ting_receipt_resolution = bool(
                    not top_ting_masked.ambiguous
                    and top_ting_masked.code == inferred_code
                    and top_ting_masked.score
                    >= MIN_BASELINE_CLAIM_TING_MASKED_CONFIDENCE
                    and top_ting_masked.margin
                    >= MIN_BASELINE_CLAIM_TING_MASKED_MARGIN
                )
                if top_ting_receipt_resolution:
                    candidate_confidence = top_ting_masked.score
                temporal_memory = recent_claim_floor.setdefault(
                    "_multiset_ting_memory", {},
                )
                top_ting_temporal_candidate = bool(
                    not top_ting_receipt_resolution
                    and not top_ting_masked.ambiguous
                    and top_ting_masked.code == inferred_code
                    and top_ting_masked.score
                    >= MIN_BASELINE_CLAIM_TING_TEMPORAL_CONFIDENCE
                    and top_ting_masked.margin
                    >= MIN_BASELINE_CLAIM_TING_TEMPORAL_MARGIN
                    and isinstance(frame_token, str)
                    and bool(frame_token)
                )
                if (
                    top_ting_temporal_candidate
                    and isinstance(temporal_memory, dict)
                ):
                    temporal_identity = json.dumps(
                        {
                            "controller_epoch": recent_claim_floor.get(
                                "controller_epoch",
                            ),
                            "claim_event_id": recent_claim_floor.get(
                                "claim_event_id",
                            ),
                            "discard_event_id": recent_claim_floor.get(
                                "discard_event_id",
                            ),
                            "unknown_position_key": unknown_position.get(
                                "position_key",
                            ),
                            "inferred_code": inferred_code,
                            "known_counts": sorted(known_counts.items()),
                            "expected_counts": sorted(
                                expected_counts.items(),
                            ),
                            "bottom_codes": [
                                code for code, _confidence in bottom
                            ],
                            "bottom_position_keys": [
                                position.get("position_key")
                                for position in bottom_positions
                            ],
                        },
                        ensure_ascii=True,
                        sort_keys=True,
                    )
                    if temporal_memory.get("identity") != temporal_identity:
                        temporal_memory.clear()
                        temporal_memory.update({
                            "identity": temporal_identity,
                            "frames": 0,
                            "first_frame_token": frame_token,
                        })
                    if temporal_memory.get("last_frame_token") != frame_token:
                        temporal_memory["last_frame_token"] = frame_token
                        temporal_memory["frames"] = (
                            int(temporal_memory.get("frames", 0)) + 1
                        )
                    top_ting_temporal_frames = int(
                        temporal_memory.get("frames", 0),
                    )
                    top_ting_temporal_resolution = bool(
                        top_ting_temporal_frames
                        >= RECENT_CLAIM_TING_TEMPORAL_MIN_FRAMES
                    )
                    if top_ting_temporal_resolution:
                        candidate_confidence = top_ting_masked.score
                elif isinstance(temporal_memory, dict):
                    temporal_memory.clear()
    if (
        not top_ting_receipt_resolution
        and not top_ting_temporal_candidate
    ):
        temporal_memory = recent_claim_floor.setdefault(
            "_multiset_ting_memory", {},
        )
        if isinstance(temporal_memory, dict):
            temporal_memory.clear()
    pointer_ratio = None
    top_pointer_receipt_resolution = False
    strict_claim_receipt = recent_claim_floor.get(
        "strict_claim_hand_receipt",
    )
    strict_receipt_codes = (
        list(strict_claim_receipt.get("codes") or [])
        if isinstance(strict_claim_receipt, dict)
        else []
    )
    strict_receipt_sha256 = (
        strict_claim_receipt.get("sample_sha256")
        if isinstance(strict_claim_receipt, dict)
        else None
    )
    if (
        unknown_row == "top"
        and recognition.get("ambiguous") is True
        and recognition.get("best_code") == "?"
        and not recognition.get("candidates")
        and recent_claim_floor.get("claim_action") == "peng"
        and recent_claim_floor.get("event_gap") == 2
        and recent_claim_floor.get("pre_claim_hand_is_exact") is True
        and isinstance(strict_claim_receipt, dict)
        and strict_claim_receipt.get("schema")
        == "mayou.strict-claim-hand-receipt.v1"
        and strict_receipt_codes == previous_codes
        and isinstance(strict_receipt_sha256, str)
        and len(strict_receipt_sha256) == 64
        and int(known_counts.get(inferred_code) or 0) >= 1
        and int(unknown_position.get("level") or 0) == 1
        and img is not None
    ):
        try:
            x = int(unknown_position["x"])
            y = int(unknown_position["y"])
            width = int(unknown_position["w"])
            height = int(unknown_position["h"])
        except (KeyError, TypeError, ValueError):
            x = y = width = height = 0
        if (
            x >= 0
            and y >= 0
            and width > 0
            and height > 0
            and x + width <= img.shape[1]
            and y + height <= img.shape[0]
        ):
            pointer_ratio = hand_reader._pointer_skin_ratio(
                img[y:y + height, x:x + width]
            )
            top_pointer_receipt_resolution = bool(
                pointer_ratio >= MIN_BASELINE_CLAIM_TOP_POINTER_RATIO
            )
            if top_pointer_receipt_resolution:
                candidate_confidence = MIN_STRATEGY_TILE_CONFIDENCE
    if unknown_row == "bottom":
        try:
            x = int(unknown_position["x"])
            y = int(unknown_position["y"])
            width = int(unknown_position["w"])
            height = int(unknown_position["h"])
        except (KeyError, TypeError, ValueError):
            return decision
        if (
            img is None
            or x < 0
            or y < 0
            or width <= 0
            or height <= 0
            or x + width > img.shape[1]
            or y + height > img.shape[0]
        ):
            return decision
        pointer_ratio = hand_reader._pointer_skin_ratio(
            img[y:y + height, x:x + width]
        )
    if (
        not recognition.get("ambiguous")
        or (
            recognition.get("best_code") != inferred_code
            and not (
                top_case_receipt_resolution
                or top_ting_receipt_resolution
                or top_ting_temporal_resolution
                or top_pointer_receipt_resolution
            )
        )
        or not isinstance(candidate_confidence, (int, float))
        or (
            unknown_row == "top"
            and float(candidate_confidence)
            < MIN_BASELINE_DUPLICATE_TOP_CONFIDENCE
        )
        or (
            unknown_row == "bottom"
            and (
                float(candidate_confidence)
                < MIN_BASELINE_CLAIM_POINTER_CONFIDENCE
                or not isinstance(recognition_margin, (int, float))
                or float(recognition_margin)
                < MIN_BASELINE_CLAIM_POINTER_MARGIN
                or pointer_ratio is None
                or pointer_ratio < MIN_BASELINE_CLAIM_POINTER_RATIO
            )
        )
    ):
        return decision

    meld_tile_floor = recent_claim_floor.get("meld_tile_floor")
    group_floor = recent_claim_floor.get("group_floor")
    effective_pile_layouts, meld_layout_receipt_normalized = (
        _normalize_exact_claim_no_quad_layout(
            pile_layouts,
            recent_claim_floor,
        )
    )
    self_layout = effective_pile_layouts.get("self") or {}
    if (
        not isinstance(meld_tile_floor, int)
        or isinstance(meld_tile_floor, bool)
        or not isinstance(group_floor, int)
        or isinstance(group_floor, bool)
        or logical_meld_tile_count(self_layout) != meld_tile_floor
        or int(self_layout.get("column_count") or 0) != group_floor
    ):
        return decision

    recovered_top = list(top)
    recovered_bottom = list(bottom)
    recovered_row = (
        recovered_top if unknown_row == "top" else recovered_bottom
    )
    recovered_row[unknown_index] = (
        inferred_code,
        max(
            MIN_STRATEGY_TILE_CONFIDENCE,
            float(candidate_confidence),
        ),
    )
    if isinstance(selected_receipt_evidence, dict):
        receipt_index = selected_receipt_evidence["bottom_index"]
        receipt_code, receipt_confidence = recovered_bottom[receipt_index]
        recovered_bottom[receipt_index] = (
            receipt_code,
            max(MIN_STRATEGY_TILE_CONFIDENCE, receipt_confidence),
        )
    recovered_hand = {
        **hand,
        "top": recovered_top,
        "bottom": recovered_bottom,
        "codes": [
            code
            for code, _confidence in recovered_top + recovered_bottom
        ],
    }
    inferred = choose_strategy_discard_state(
        recovered_hand,
        effective_pile_layouts,
        discard_piles,
        additional_pao_danger_codes=additional_pao_danger_codes,
    )
    selected_index = inferred.get("bottom_index")
    ranked_options = list(inferred.get("ranked_options") or [])
    selected_option = next(
        (
            option for option in ranked_options
            if option.get("code") == inferred.get("code")
        ),
        None,
    )
    planned_option = next(
        (
            option for option in ranked_options
            if option.get("code") == planned_discard
        ),
        None,
    )
    planned_bottom = next(
        (
            (index, confidence)
            for index, (code, confidence) in enumerate(bottom)
            if code == planned_discard
            and confidence >= MIN_BASELINE_PARTIAL_TILE_CONFIDENCE
        ),
        None,
    )
    recomputed_plan_safe = bool(
        (
            (
                unknown_row == "top"
                and (
                    inferred.get("code") == planned_discard
                    or exact_chi_transaction
                )
            )
            or (
                unknown_row == "bottom"
                and planned_bottom is not None
                and planned_bottom[0] != unknown_index
            )
        )
        and isinstance(selected_option, dict)
        and isinstance(planned_option, dict)
        and selected_option.get("pao_danger") is False
        and planned_option.get("pao_danger") is False
        and isinstance(selected_option.get("shanten_after"), int)
        and isinstance(planned_option.get("shanten_after"), int)
        and selected_option["shanten_after"]
        <= planned_option["shanten_after"]
    )
    selected_receipt_safe = bool(
        isinstance(selected_receipt_evidence, dict)
        and unknown_row == "top"
        and inferred.get("code") == planned_discard
        and selected_receipt_evidence.get("code") == planned_discard
        and selected_receipt_evidence.get("bottom_index") == selected_index
    )
    top_pointer_selected_evidence = None
    if (
        top_pointer_receipt_resolution
        and isinstance(selected_index, int)
        and not isinstance(selected_index, bool)
        and 0 <= selected_index < len(bottom_positions)
    ):
        selected_position = bottom_positions[selected_index]
        selected_recognition = selected_position.get("recognition") or {}
        selected_margin = selected_recognition.get("margin")
        selected_code, selected_confidence = bottom[selected_index]
        if (
            selected_code == planned_discard
            and selected_code == inferred.get("code")
            and selected_code != inferred_code
            and selected_confidence
            >= MIN_BASELINE_CLAIM_TOP_POINTER_SELECTED_CONFIDENCE
            and selected_recognition.get("best_code") == selected_code
            and selected_recognition.get("ambiguous") is False
            and isinstance(selected_margin, (int, float))
            and float(selected_margin)
            >= MIN_BASELINE_CLAIM_TOP_POINTER_SELECTED_MARGIN
        ):
            top_pointer_selected_evidence = {
                "bottom_index": selected_index,
                "position_key": selected_position.get("position_key"),
                "code": selected_code,
                "confidence": round(float(selected_confidence), 4),
                "margin": round(float(selected_margin), 4),
            }
    if (
        inferred.get("point") is None
        or inferred.get("decision_mode") != "strict"
        or not recomputed_plan_safe
        or not isinstance(selected_index, int)
        or isinstance(selected_index, bool)
        or not 0 <= selected_index < len(bottom)
        or (unknown_row == "bottom" and selected_index == unknown_index)
        or bottom[selected_index][0] != inferred.get("code")
        or (
            bottom[selected_index][1]
            < MIN_BASELINE_PARTIAL_TILE_CONFIDENCE
            and not selected_receipt_safe
        )
        or (
            top_pointer_receipt_resolution
            and top_pointer_selected_evidence is None
        )
    ):
        return decision

    return {
        **inferred,
        "status": "baseline_fallback",
        "decision_mode": "baseline_recent_claim_multiset_receipt",
        "base_decision_mode": "strict",
        "strategy_ready": False,
        "baseline_progress_safe": True,
        "multiset_receipt_proof": {
            "schema": "mayou.baseline-claim-multiset-receipt.v1",
            "controller_epoch": recent_claim_floor.get(
                "controller_epoch",
            ),
            "claim_event_id": recent_claim_floor.get("claim_event_id"),
            "discard_event_id": recent_claim_floor.get(
                "discard_event_id",
            ),
            "event_gap": recent_claim_floor.get("event_gap"),
            "claim_action": recent_claim_floor.get("claim_action"),
            "pre_claim_codes": previous_codes,
            "consumed_codes": support_codes,
            "expected_post_claim_counts": dict(expected_counts),
            "observed_known_counts": dict(known_counts),
            "unknown_row": unknown_row,
            "unknown_index": unknown_index,
            "unknown_position_key": unknown_position.get("position_key"),
            "inferred_code": inferred_code,
            "candidate_confidence": round(
                float(candidate_confidence), 4,
            ),
            "candidate_rank": next(
                (
                    index + 1
                    for index, item in enumerate(
                        recognition.get("candidates") or []
                    )
                    if item.get("code") == inferred_code
                ),
                None,
            ),
            "visual_best_code": recognition.get("best_code"),
            "top_case_receipt_resolution": top_case_receipt_resolution,
            "top_ting_receipt_resolution": top_ting_receipt_resolution,
            "top_ting_temporal_resolution": (
                top_ting_temporal_resolution
            ),
            "top_ting_temporal_frames": top_ting_temporal_frames,
            "top_pointer_receipt_resolution": (
                top_pointer_receipt_resolution
            ),
            "top_ting_temporal_min_frames": (
                RECENT_CLAIM_TING_TEMPORAL_MIN_FRAMES
            ),
            "top_ting_badge_ratio": (
                round(float(top_ting_badge_ratio), 4)
                if top_ting_badge_ratio is not None
                else None
            ),
            "top_ting_masked_code": (
                top_ting_masked.code if top_ting_masked is not None else None
            ),
            "top_ting_masked_confidence": (
                round(float(top_ting_masked.score), 4)
                if top_ting_masked is not None
                else None
            ),
            "top_ting_masked_margin": (
                round(float(top_ting_masked.margin), 4)
                if top_ting_masked is not None
                else None
            ),
            "candidate_margin": (
                round(float(recognition_margin), 4)
                if isinstance(recognition_margin, (int, float))
                else None
            ),
            "pointer_skin_ratio": (
                round(float(pointer_ratio), 4)
                if pointer_ratio is not None
                else None
            ),
            "planned_discard": planned_discard,
            "selected_matches_plan": (
                inferred.get("code") == planned_discard
            ),
            "strict_strategy_recomputed": True,
            "recomputed_plan_safe": recomputed_plan_safe,
            "selected_shanten_after": (
                selected_option.get("shanten_after")
                if isinstance(selected_option, dict)
                else None
            ),
            "planned_shanten_after": (
                planned_option.get("shanten_after")
                if isinstance(planned_option, dict)
                else None
            ),
            "selected_bottom_index": selected_index,
            "selected_confidence": round(
                float(bottom[selected_index][1]), 4,
            ),
            "selected_receipt_safe": selected_receipt_safe,
            "selected_receipt_evidence": selected_receipt_evidence,
            "top_pointer_selected_evidence": (
                top_pointer_selected_evidence
            ),
            "meld_layout_receipt_normalized": (
                meld_layout_receipt_normalized
            ),
            "visual_strategy_threshold_unchanged": (
                MIN_STRATEGY_TILE_CONFIDENCE
            ),
            "receipt_selected_confidence_floor": (
                MIN_BASELINE_CLAIM_RECEIPT_SELECTED_CONFIDENCE
            ),
            "receipt_selected_margin_floor": (
                MIN_BASELINE_CLAIM_RECEIPT_SELECTED_MARGIN
            ),
            "top_pointer_ratio_floor": (
                MIN_BASELINE_CLAIM_TOP_POINTER_RATIO
            ),
            "top_pointer_selected_confidence_floor": (
                MIN_BASELINE_CLAIM_TOP_POINTER_SELECTED_CONFIDENCE
            ),
            "top_pointer_selected_margin_floor": (
                MIN_BASELINE_CLAIM_TOP_POINTER_SELECTED_MARGIN
            ),
        },
        "reason": (
            "baseline-only event receipt: the exact pre-claim hand minus "
            "the two consumed support tiles leaves one unique obscured "
            "identity, the claimed meld is visible, and the planned slot is "
            "selected by strict strategy with receipt-gated visual evidence "
            "without worsening the pre-claim plan's shanten; a tenpai-corner mask "
            "may corroborate only that uniquely inferred identity, with "
            "weaker masked evidence requiring repeated distinct frames"
        ),
    }


def baseline_recent_claim_hypothesis_invariant_fallback(
    img: np.ndarray,
    hand: dict,
    pile_layouts: dict,
    discard_piles: dict,
    decision: dict,
    recent_claim_floor: dict,
    *,
    additional_pao_danger_codes: set[str] | None = None,
    frame_token: str | None = None,
) -> dict:
    """Recover an event-bound post-peng discard without naming an unknown tile."""
    memory = recent_claim_floor.setdefault(
        "_hypothesis_invariant_memory",
        {},
    )
    if not isinstance(memory, dict):
        recent_claim_floor["_hypothesis_invariant_memory"] = {}
        memory = recent_claim_floor["_hypothesis_invariant_memory"]

    def reject() -> dict:
        memory.clear()
        return decision

    if (
        recent_claim_floor.get("claim_action") != "peng"
        or recent_claim_floor.get("event_gap") != 1
        or recent_claim_floor.get("prior_meld_tile_count") != 6
        or recent_claim_floor.get("meld_tile_floor") != 9
        or recent_claim_floor.get("group_floor") != 3
        or not isinstance(frame_token, str)
        or not frame_token
    ):
        return reject()

    quality = decision.get("hand_quality") or {}
    reasons = list(quality.get("reasons") or [])
    if (
        decision.get("point") is not None
        or decision.get("status") != "needs_review"
        or quality.get("visible_total") != 15
        or quality.get("closed_tile_count") != 6
        or quality.get("meld_tile_count") != 9
        or int(quality.get("unknown_count") or 0) != 1
        or not reasons
        or any(
            "unknown" not in reason
            and "minimum tile confidence" not in reason
            for reason in reasons
        )
    ):
        return reject()

    self_layout = pile_layouts.get("self") or {}
    self_columns = list(self_layout.get("columns") or [])
    if (
        logical_meld_tile_count(self_layout) != 9
        or int(self_layout.get("column_count") or 0) != 3
        or len(self_columns) != 3
        or any(
            int(column.get("visible_slots") or 0) != 3
            or column.get("inferred_from_recent_claim")
            for column in self_columns
        )
    ):
        return reject()

    top = list(hand.get("top") or [])
    bottom = list(hand.get("bottom") or [])
    positions = hand.get("positions") or {}
    top_positions = list(positions.get("top") or [])
    bottom_positions = list(positions.get("bottom") or [])
    if (
        len(top) != 3
        or len(bottom) != 3
        or len(top_positions) != 3
        or len(bottom_positions) != 3
        or hand.get("detected_count") != 6
        or any(code == "?" for code, _confidence in bottom)
        or any(
            code != "?" and confidence < MIN_STRATEGY_TILE_CONFIDENCE
            for code, confidence in top + bottom
        )
    ):
        return reject()

    unknown_indices = [
        index for index, (code, _confidence) in enumerate(top) if code == "?"
    ]
    if len(unknown_indices) != 1:
        return reject()
    unknown_index = unknown_indices[0]
    unknown_position = top_positions[unknown_index]
    if (
        unknown_index != 2
        or unknown_position.get("level") != 1
        or unknown_position.get("position_key") is None
    ):
        return reject()

    unknown_center_x = (
        float(unknown_position.get("x") or 0)
        + float(unknown_position.get("w") or 0) / 2.0
    )
    aligned_bottom = bottom_positions[unknown_index]
    aligned_bottom_center_x = (
        float(aligned_bottom.get("x") or 0)
        + float(aligned_bottom.get("w") or 0) / 2.0
    )
    if abs(unknown_center_x - aligned_bottom_center_x) > 4.0:
        return reject()

    recognition = unknown_position.get("recognition") or {}
    candidate_codes = [
        candidate.get("code")
        for candidate in recognition.get("candidates") or []
    ]
    recognition_confidence = recognition.get("confidence")
    if (
        not recognition.get("ambiguous")
        or recognition.get("best_code") not in RECENT_CLAIM_RED_CODES
        or len(candidate_codes) < 3
        or any(code not in RECENT_CLAIM_RED_CODES for code in candidate_codes)
        or not isinstance(recognition_confidence, (int, float))
        or not (
            MIN_BASELINE_DUPLICATE_TOP_CONFIDENCE
            <= float(recognition_confidence)
            < MIN_STRATEGY_TILE_CONFIDENCE
        )
    ):
        return reject()

    try:
        x = int(unknown_position["x"])
        y = int(unknown_position["y"])
        width = int(unknown_position["w"])
        height = int(unknown_position["h"])
    except (KeyError, TypeError, ValueError):
        return reject()
    if (
        x < 0
        or y < 0
        or width <= 0
        or height <= 0
        or x + width > img.shape[1]
        or y + height > img.shape[0]
    ):
        return reject()
    cell = img[y:y + height, x:x + width]
    glyph_core = cell[
        int(height * 0.18):int(height * 0.93),
        int(width * 0.08):int(width * 0.72),
    ]
    glyph_redness = ss.cell_redness(glyph_core)
    pointer_ratio = hand_reader._pointer_skin_ratio(cell)
    if (
        glyph_redness < RECENT_CLAIM_HYPOTHESIS_MIN_REDNESS
        or pointer_ratio < RECENT_CLAIM_HYPOTHESIS_MIN_POINTER_RATIO
    ):
        return reject()

    signals = decision.get("strategy_signals") or {}
    public_counts = Counter(signals.get("visible_public_counts") or {})
    known_counts = Counter(
        code for code, _confidence in top + bottom if code != "?"
    )
    legal_hypothesis_codes = tuple(
        code for code in RECENT_CLAIM_RED_CODES
        if known_counts[code] + int(public_counts.get(code, 0))
        < DECK_COUNT_PER_KIND
    )
    excluded_hypothesis_codes = tuple(
        code for code in RECENT_CLAIM_RED_CODES
        if code not in legal_hypothesis_codes
    )
    if len(legal_hypothesis_codes) < 2:
        return reject()

    hypothesis_results = []
    for code in legal_hypothesis_codes:
        recovered_top = list(top)
        recovered_top[unknown_index] = (
            code,
            MIN_STRATEGY_TILE_CONFIDENCE,
        )
        recovered_hand = {
            **hand,
            "top": recovered_top,
            "codes": [
                tile_code
                for tile_code, _confidence in recovered_top + bottom
            ],
        }
        inferred = choose_strategy_discard_state(
            recovered_hand,
            pile_layouts,
            discard_piles,
            additional_pao_danger_codes=additional_pao_danger_codes,
        )
        point = inferred.get("point")
        bottom_index = inferred.get("bottom_index")
        if (
            inferred.get("status") != "recommendation"
            or inferred.get("decision_mode") != "strict"
            or not isinstance(bottom_index, int)
            or isinstance(bottom_index, bool)
            or not isinstance(point, (list, tuple))
            or len(point) != 2
        ):
            return reject()
        selected_option = next(
            (
                option
                for option in inferred.get("ranked_options") or []
                if option.get("code") == inferred.get("code")
            ),
            {},
        )
        hypothesis_results.append({
            "hypothesis": code,
            "selected_code": inferred.get("code"),
            "selected_bottom_index": bottom_index,
            "selected_point": [int(point[0]), int(point[1])],
            "selected_confidence": round(
                float(inferred.get("confidence") or 0.0),
                4,
            ),
            "shanten_after": selected_option.get("shanten_after"),
        })

    action_signatures = {
        (
            result["selected_code"],
            result["selected_bottom_index"],
            tuple(result["selected_point"]),
        )
        for result in hypothesis_results
    }
    if len(action_signatures) != 1:
        return reject()
    selected_code, selected_index, selected_point = next(
        iter(action_signatures),
    )
    if not 0 <= selected_index < len(bottom):
        return reject()
    selected_position = bottom_positions[selected_index]
    expected_point = (
        int(selected_position["x"] + selected_position["w"] / 2),
        int(selected_position["y"] + selected_position["h"] / 2),
    )
    selected_hand_code, selected_confidence = bottom[selected_index]
    if (
        selected_code != selected_hand_code
        or selected_confidence < MIN_BASELINE_PARTIAL_TILE_CONFIDENCE
        or tuple(selected_point) != expected_point
        or not (
            200 <= expected_point[0] <= 950
            and 610 <= expected_point[1] <= 710
        )
    ):
        return reject()

    identity = json.dumps(
        {
            "controller_epoch": (
                recent_claim_floor.get("controller_epoch") or "legacy"
            ),
            "claim_event_id": recent_claim_floor.get("claim_event_id"),
            "discard_event_id": recent_claim_floor.get("discard_event_id"),
            "unknown_position_key": unknown_position.get("position_key"),
            "top_codes": [code for code, _confidence in top],
            "bottom_codes": [code for code, _confidence in bottom],
            "bottom_position_keys": [
                position.get("position_key")
                for position in bottom_positions
            ],
            "self_columns": [
                [
                    column.get("type_hint"),
                    int(column.get("visible_slots") or 0),
                ]
                for column in self_columns
            ],
            "visible_public_counts": sorted(public_counts.items()),
            "selected_action": [
                selected_code,
                selected_index,
                list(selected_point),
            ],
        },
        ensure_ascii=True,
        sort_keys=True,
    )
    if memory.get("identity") != identity:
        memory.clear()
        memory.update({
            "identity": identity,
            "frames": 0,
            "first_frame_token": frame_token,
        })
    if memory.get("last_frame_token") == frame_token:
        return decision
    memory["last_frame_token"] = frame_token
    memory["frames"] = int(memory.get("frames", 0)) + 1
    if memory["frames"] < RECENT_CLAIM_HYPOTHESIS_MIN_FRAMES:
        return decision

    proof = {
        "schema": "mayou.baseline-hypothesis-invariant.v1",
        "kind": "recent_claim_red_top_hypothesis_invariant",
        "claim_action": "peng",
        "controller_epoch": (
            recent_claim_floor.get("controller_epoch") or "legacy"
        ),
        "claim_event_id": recent_claim_floor.get("claim_event_id"),
        "discard_event_id": recent_claim_floor.get("discard_event_id"),
        "event_gap": 1,
        "unknown_position_key": unknown_position.get("position_key"),
        "unknown_identity_resolved": False,
        "color_class": "red",
        "glyph_core_redness": round(float(glyph_redness), 4),
        "pointer_skin_ratio": round(float(pointer_ratio), 4),
        "recognition_candidates": candidate_codes,
        "hypothesis_count": len(hypothesis_results),
        "deck_legal_hypothesis_codes": list(legal_hypothesis_codes),
        "deck_exhausted_hypothesis_codes": list(
            excluded_hypothesis_codes,
        ),
        "hypotheses": hypothesis_results,
        "all_color_and_conservation_compatible_hypotheses_tested": True,
        "temporal_frames": int(memory["frames"]),
        "first_frame_token": memory.get("first_frame_token"),
        "last_frame_token": frame_token,
        "selected_code": selected_code,
        "selected_bottom_index": selected_index,
        "selected_point": list(selected_point),
        "selected_confidence": round(float(selected_confidence), 4),
        "shared_strategy_confidence_threshold": (
            MIN_STRATEGY_TILE_CONFIDENCE
        ),
        "baseline_click_confidence_threshold": (
            MIN_BASELINE_PARTIAL_TILE_CONFIDENCE
        ),
        "visible_total_conserved": True,
        "deck_count_conserved": True,
    }
    return {
        **decision,
        "status": "baseline_fallback",
        "point": tuple(selected_point),
        "code": selected_code,
        "confidence": float(selected_confidence),
        "decision_mode": "baseline_recent_claim_hypothesis_invariant",
        "base_decision_mode": "strict_hypothesis_invariant",
        "strategy_ready": False,
        "baseline_progress_safe": True,
        "bottom_index": selected_index,
        "trusted_codes": [
            code for code, _confidence in top + bottom if code != "?"
        ],
        "hypothesis_invariant_proof": proof,
        "reason": (
            "baseline-only post-peng recovery: 12 distinct frames preserve "
            "the same event, closed-hand geometry, visible public state, "
            "and independently high-confidence bottom click; every "
            "deck-legal red unknown identity produces that exact action "
            "without assigning an identity to the obscured tile"
        ),
    }


def recognize_response_decisions(
    img: np.ndarray,
    *,
    chi_visible: bool,
    peng_visible: bool,
    strategy_profile: str = _action_policy.BASELINE_STRATEGY_PROFILE,
) -> tuple[dict | None, dict | None, dict]:
    """Read one response frame once, then evaluate every visible claim."""
    if not (chi_visible or peng_visible):
        return None, None, {
            "visible": False,
            "code": None,
            "confidence": 0.0,
        }
    templates = hand_reader.load_templates()
    hand = hand_reader.read_hand_image(
        img,
        templates,
        action_bar=True,
    )
    pile_layouts = detect_meld_pile_layouts(img, templates)
    self_layout = pile_layouts["self"]
    offered = detect_response_offered_tile(img, templates)
    offered_code = offered.get("code")
    if strategy_profile == _action_policy.BASELINE_STRATEGY_PROFILE:
        peng_decision = (
            choose_peng_response_state(hand, self_layout, offered_code)
            if peng_visible else None
        )
        chi_decision = (
            choose_chi_response_state(hand, self_layout, offered_code)
            if chi_visible else None
        )
    else:
        discard_piles = detect_discard_piles(img, templates)
        strategy_signals = pile_strategy_signals(
            pile_layouts,
            discard_piles,
        )
        response_evidence = {
            "visible_public_counts": strategy_signals[
                "visible_public_counts"
            ],
            "pao_danger_codes": set(
                strategy_signals["pao_danger_tiles"],
            ),
            "visible_discard_counts": strategy_signals[
                "visible_discard_counts"
            ],
            "strategy_profile": strategy_profile,
        }
        peng_decision = (
            choose_peng_response_state(
                hand,
                self_layout,
                offered_code,
                **response_evidence,
            )
            if peng_visible else None
        )
        chi_decision = (
            choose_chi_response_state(
                hand,
                self_layout,
                offered_code,
                **response_evidence,
            )
            if chi_visible else None
        )
    return peng_decision, chi_decision, offered


def resolve_choice_offered_tile(
    response_offered: dict,
    recent_claim_choice: dict | None,
) -> tuple[dict, bool]:
    if response_offered.get("code"):
        return response_offered, False
    if (
        not isinstance(recent_claim_choice, dict)
        or recent_claim_choice.get("claim_action") != "chi"
    ):
        return response_offered, False
    claim_code = recent_claim_choice.get("claim_code")
    if not isinstance(claim_code, str) or not claim_code:
        return response_offered, False
    return {
        **response_offered,
        "code": claim_code,
        "confidence": 1.0,
        "identity_source": "event_bound_claim_context",
    }, True


def detect(
    device: str,
    frame: Path,
    *,
    recent_claim_floor: dict | None = None,
    recent_claim_choice: dict | None = None,
    pao_upgrade_receipt: dict | None = None,
    opening_guide_memory: dict | None = None,
    strategy_profile: str = _action_policy.BASELINE_STRATEGY_PROFILE,
) -> Detection:
    img = cv2.imread(str(frame))
    if img is None:
        return Detection(
            device=device,
            frame=frame,
            has_system_settings=False,
            has_permission=False,
            has_final_score=False,
            has_welfare_popup=False,
            has_player_info_popup=False,
            has_popup_confirm=False,
            has_submit_selected=False,
            has_confirm=False,
            has_ready=False,
            has_hu=False,
            has_pass=False,
            can_discard=False,
            discard_point=None,
            discard_decision=None,
            has_round_reveal_confirm=False,
        )
    actions = detect_actions(img)
    stop_reason = None
    if actions.room_released:
        stop_reason = "room_released"
    system_settings = actions.system_settings
    permission = actions.permission_dialog
    welfare_popup = actions.welfare_popup
    player_info_popup = actions.player_info_popup
    beans_popup = actions.beans_popup
    final_score = actions.final_score
    round_reveal_confirm = actions.round_reveal_confirm
    popup_confirm = actions.center_popup_confirm
    # Only submit when the discard guide proves it is this device's turn.
    # Other seats may keep a tile selected and show the same yellow button.
    submit_selected = actions.submit_selected and actions.discard_guide
    confirm = actions.confirm_button
    ready = actions.ready
    hu_button = actions.hu_button
    response_kwargs = {
        "chi_visible": actions.chi_button,
        "peng_visible": actions.peng_button,
    }
    if strategy_profile != _action_policy.BASELINE_STRATEGY_PROFILE:
        response_kwargs["strategy_profile"] = strategy_profile
    peng_decision, chi_decision, _offered = recognize_response_decisions(
        img,
        **response_kwargs,
    )
    peng_button = bool(peng_decision and peng_decision["take"])
    chi_button = bool(chi_decision and chi_decision["take"])
    chi_choice_decision = None
    bi_choice_decision = None
    if actions.chi_choice_popup or actions.bi_choice_popup:
        templates = hand_reader.load_templates()
        hand = hand_reader.read_hand_image(img, templates)
        level_one = [
            (tile, position)
            for tile, position in zip(
                hand["top"], hand["positions"]["top"], strict=False,
            )
            if position.get("level") == 1
        ]
        hand["top"] = [tile for tile, _position in level_one]
        hand["codes"] = [
            code for code, _confidence in hand["top"] + hand["bottom"]
        ]
        self_layout = detect_meld_pile_layouts(img, templates)["self"]
        response_offered = detect_response_offered_tile(img, templates)
        response_offered, bound_claim_offered = resolve_choice_offered_tile(
            response_offered,
            recent_claim_choice,
        )
        option_state = (
            detect_bi_choice_options(
                img,
                templates,
                offered_code=response_offered.get("code"),
                offered_confidence=response_offered.get("confidence"),
            )
            if actions.bi_choice_popup
            else detect_chi_choice_options(
                img,
                templates,
                offered_code=response_offered.get("code"),
                offered_confidence=response_offered.get("confidence"),
            )
        )
        prior_claim_codes = (
            [
                recent_claim_choice["claim_code"],
                *recent_claim_choice.get("claim_support_tiles", []),
            ]
            if (
                actions.bi_choice_popup
                and isinstance(recent_claim_choice, dict)
                and len(
                    recent_claim_choice.get(
                        "claim_support_tiles", [],
                    )
                ) == 2
            )
            else []
        )
        choice_decision = (
            evaluate_bi_choice_options(
                hand["codes"],
                option_state["options"],
                [
                    column["type_hint"]
                    for column in self_layout["columns"]
                ],
                prior_claim_codes,
                popup_visible=actions.bi_choice_popup,
            )
            if actions.bi_choice_popup
            else evaluate_chi_choice_options(
                hand["codes"],
                option_state["options"],
                [
                    column["type_hint"]
                    for column in self_layout["columns"]
                ],
            )
        )
        if bound_claim_offered:
            choice_decision["offered_identity_source"] = (
                "event_bound_claim_context"
            )
            choice_decision["prior_claim_event_id"] = (
                recent_claim_choice.get("claim_event_id")
            )
            choice_decision["choice_event_id"] = (
                recent_claim_choice.get("choice_event_id")
            )
        if actions.bi_choice_popup:
            bi_choice_decision = choice_decision
        else:
            chi_choice_decision = choice_decision
    pass_button = actions.pass_button
    can_discard = actions.discard_guide
    visible_action_flags = [
        flag
        for flag, visible in (
            ("hu_button", hu_button),
            ("peng_button", actions.peng_button),
            ("chi_button", actions.chi_button),
            ("pass_button", pass_button),
            ("discard_guide", can_discard),
            ("chi_choice_popup", actions.chi_choice_popup),
            ("bi_choice_popup", actions.bi_choice_popup),
        )
        if visible
    ]
    (
        controller_epoch_value,
        action_event_id,
        response_context,
    ) = current_visible_event_snapshot(
        device,
        visible_action_flags,
    )
    effective_claim_floor = recent_claim_floor
    if recent_claim_floor is not None:
        floor_epoch = recent_claim_floor.get("controller_epoch") or "legacy"
        current_epoch = controller_epoch_value or "legacy"
        if (
            floor_epoch != current_epoch
            or recent_claim_floor.get("discard_event_id")
            != action_event_id
        ):
            effective_claim_floor = None
    effective_pao_receipt = pao_upgrade_receipt
    if pao_upgrade_receipt is not None:
        receipt_epoch = (
            pao_upgrade_receipt.get("controller_epoch") or "legacy"
        )
        current_epoch = controller_epoch_value or "legacy"
        if (
            receipt_epoch != current_epoch
            or pao_upgrade_receipt.get("current_discard_event_id")
            != action_event_id
        ):
            effective_pao_receipt = None
    discard_decision = None
    if can_discard:
        discard_kwargs = {
            "recent_claim_floor": effective_claim_floor,
            "pao_upgrade_receipt": effective_pao_receipt,
            "opening_guide_memory": opening_guide_memory,
            "opening_guide_identity": (
                controller_epoch_value,
                action_event_id,
            ),
            "frame_token": str(frame),
        }
        if strategy_profile != _action_policy.BASELINE_STRATEGY_PROFILE:
            discard_kwargs["strategy_profile"] = strategy_profile
        discard_decision = choose_strategy_discard(img, **discard_kwargs)
    if not can_discard and opening_guide_memory is not None:
        opening_guide_memory.clear()
    discard_point = discard_decision["point"] if discard_decision else None
    state_signature = visual_state_signature(img)
    progress_signature = discard_turn_state_signature(
        img,
        pile_layouts=(
            (discard_decision or {}).get("meld_pile_layouts")
            if can_discard else None
        ),
        discard_piles=(
            (discard_decision or {}).get("discard_piles")
            if can_discard else None
        ),
    )
    return Detection(
        device=device,
        frame=frame,
        has_system_settings=system_settings,
        has_permission=permission,
        has_final_score=final_score,
        has_welfare_popup=welfare_popup,
        has_player_info_popup=player_info_popup,
        has_popup_confirm=popup_confirm,
        has_submit_selected=submit_selected,
        has_confirm=confirm,
        has_ready=ready,
        has_hu=hu_button,
        has_pass=pass_button,
        can_discard=can_discard,
        discard_point=discard_point,
        discard_decision=discard_decision,
        has_round_reveal_confirm=round_reveal_confirm,
        state_signature=state_signature,
        discard_turn_signature=progress_signature,
        has_peng=peng_button,
        peng_decision=peng_decision,
        has_chi=chi_button,
        chi_decision=chi_decision,
        has_beans_popup=beans_popup,
        is_game_table=actions.game_table,
        stop_reason=stop_reason,
        has_chi_choice=actions.chi_choice_popup,
        chi_choice_decision=chi_choice_decision,
        has_bi_choice=actions.bi_choice_popup,
        bi_choice_decision=bi_choice_decision,
        action_event_id=action_event_id,
        controller_epoch=controller_epoch_value,
        response_context_signature=response_context_signature(
            response_context,
        ),
        response_progress_signature=(
            progress_signature if pass_button else ""
        ),
    )


def visual_state_signature(img: np.ndarray) -> str:
    """Hash stable game-state regions while ignoring the animated clock/glow."""
    pieces = []
    for x0, y0, x1, y1 in (
        (580, 205, 700, 315),   # wall counter / turn arrow
        (315, 345, 825, 505),   # shown tile and response area
        (185, 500, 965, 720),   # local hand shape and glyphs
    ):
        roi = img[y0:y1, x0:x1]
        if roi.size == 0:
            continue
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (48, 16), interpolation=cv2.INTER_AREA)
        # A coarse binary silhouette is stable across button glow animation but
        # changes when the shown tile, wall count, or hand changes.
        pieces.append((small > 125).astype(np.uint8).tobytes())
    return hashlib.blake2b(b"".join(pieces), digest_size=8).hexdigest()


def discard_turn_state_signature(
    img: np.ndarray,
    *,
    pile_layouts: dict | None = None,
    discard_piles: dict | None = None,
) -> str:
    """Hash turn and physical public progress, excluding the local hand.

    The wall/arrow pixels normally advance between local discards, but a
    claim/quad chain can return the turn to the same player without changing
    either.  Physical discard and meld slot counts prove that the prior turn
    progressed while remaining insensitive to a selected or raised hand tile.
    """
    roi = img[205:315, 580:700]
    if roi.size == 0:
        return ""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (48, 24), interpolation=cv2.INTER_AREA)
    signature_parts = [
        (small > 125).astype(np.uint8).tobytes(),
    ]
    if isinstance(pile_layouts, dict) and isinstance(discard_piles, dict):
        public_progress = []
        for seat in ("self", "left", "top", "right"):
            layout = pile_layouts.get(seat) or {}
            columns = list(layout.get("columns") or [])
            discard_state = discard_piles.get(seat) or {}
            public_progress.append({
                "seat": seat,
                "discard_slots": int(
                    discard_state.get("detected_count", 0)
                ),
                "meld_columns": int(layout.get("column_count", 0)),
                "meld_slots": sum(
                    int(column.get("visible_slots", 0))
                    for column in columns
                ),
            })
        signature_parts.append(
            json.dumps(
                public_progress,
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("ascii")
        )
    return hashlib.blake2b(
        b"".join(signature_parts), digest_size=8,
    ).hexdigest()


def next_seq() -> int:
    global _LAST_COMMAND_SEQUENCE
    candidate = time.time_ns()
    if candidate <= _LAST_COMMAND_SEQUENCE:
        candidate = _LAST_COMMAND_SEQUENCE + 1
    _LAST_COMMAND_SEQUENCE = candidate
    return candidate


def write_command(name: str, lines: list[str]) -> Path:
    COMMANDS.mkdir(parents=True, exist_ok=True)
    path = COMMANDS / f"{next_seq():04d}-{name}.cmd"
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def command_pending() -> bool:
    return any(COMMANDS.glob("*.cmd"))


def current_action_event_id(
    device: str,
    action: str,
    *,
    max_age: float = 5.0,
) -> int | None:
    """Return the current controller event only while an action stays visible."""
    return current_visible_event_id(
        device,
        [action],
        max_age=max_age,
    )


def current_visible_event_id(
    device: str,
    actions: list[str] | tuple[str, ...],
    *,
    max_age: float = 5.0,
) -> int | None:
    """Return the event while at least one required action remains visible."""
    return current_visible_event_identity(
        device,
        actions,
        max_age=max_age,
    )[1]


def current_visible_event_identity(
    device: str,
    actions: list[str] | tuple[str, ...],
    *,
    max_age: float = 5.0,
) -> tuple[str | None, int | None]:
    """Return the controller epoch and device-local visible action event."""
    epoch, event_id, _context = current_visible_event_snapshot(
        device,
        actions,
        max_age=max_age,
    )
    return epoch, event_id


def response_context_signature(context: dict | None) -> str:
    """Normalize controller response context across upper/lower tile glyphs."""
    if not isinstance(context, dict):
        return ""
    tile = context.get("response_tile")
    if not isinstance(tile, str) or not tile:
        return ""
    rank = tile[1:] if len(tile) > 1 else tile
    seat = context.get("response_seat")
    return f"{rank}:{seat or 'unknown'}"


def current_visible_event_snapshot(
    device: str,
    actions: list[str] | tuple[str, ...],
    *,
    max_age: float = 5.0,
) -> tuple[str | None, int | None, dict]:
    """Read event identity and its stabilized response context atomically."""
    if not actions:
        return None, None, {}
    try:
        if time.time() - LIVE_STATE.stat().st_mtime > max_age:
            return None, None, {}
        payload = json.loads(LIVE_STATE.read_text(encoding="utf-8"))
        device_state = (
            (payload.get("devices") or {}).get(device, {})
        )
        visible_actions = device_state.get("actions", {})
        visible = any(visible_actions.get(action) for action in actions)
        event_id = int(
            device_state.get("action_event_id", payload["event_id"])
        )
        epoch = payload.get("controller_epoch")
        context = device_state.get("event_context") or {}
    except (OSError, ValueError, KeyError, TypeError):
        return None, None, {}
    normalized_epoch = epoch if isinstance(epoch, str) and epoch else None
    return (
        (normalized_epoch, event_id, dict(context))
        if visible
        else (normalized_epoch, None, {})
    )


def resolve_action_event(
    detection: Detection,
    action: str,
    *,
    dry_run: bool,
) -> tuple[int | None, str | None]:
    visibility_flag = ACTION_VISIBILITY_FLAGS[action]
    if dry_run:
        event_id = (
            detection.action_event_id
            if detection.action_event_id is not None
            else 0
        )
        return event_id, None
    current_epoch, event_id = current_visible_event_identity(
        detection.device,
        [visibility_flag],
    )
    if event_id is None:
        return None, f"current {action} action could not be event-bound"
    if (
        detection.action_event_id is None
        or not detection.controller_epoch
    ):
        return None, f"recognized {action} action identity is incomplete"
    if event_id != detection.action_event_id:
        return None, f"{action} action event changed after recognition"
    if current_epoch != detection.controller_epoch:
        return None, f"{action} controller epoch changed after recognition"
    return event_id, None


def event_bound_tap_line(
    detection: Detection,
    action: str,
    event_id: int,
    point: tuple[int, int] | list[int],
) -> str:
    visibility_flag = ACTION_VISIBILITY_FLAGS[action]
    operation = (
        "tapchoiceeventfast"
        if action in {"chi_choice", "bi_choice"}
        else "tapactioneventfast"
    )
    return (
        f"{operation} {detection.device} {visibility_flag} {event_id} "
        f"{int(point[0])} {int(point[1])}"
    )


def execution_command_line(
    detection: Detection,
    action: str,
    event_id: int,
) -> str | None:
    if action in ACTION_POINTS:
        return event_bound_tap_line(
            detection,
            action,
            event_id,
            ACTION_POINTS[action],
        )
    if action == "chi_choice":
        point = (detection.chi_choice_decision or {}).get("point")
    elif action == "bi_choice":
        point = (detection.bi_choice_decision or {}).get("point")
    elif action == "discard":
        point = detection.discard_point
        if not point:
            return None
        target = discard_drag_target(point)
        return (
            f"swipeactionfast {detection.device} discard_guide {event_id} "
            f"{int(point[0])} {int(point[1])} "
            f"{target[0]} {target[1]} 450"
        )
    else:
        return None
    if not point or len(point) != 2:
        return None
    return event_bound_tap_line(detection, action, event_id, point)


def controller_fast_action(device: str, state: dict) -> tuple[str, str] | None:
    """Map verified controller buttons to actions that need no hand reading."""
    actions = state.get("actions") or {}
    if actions.get("promotion_popup") or actions.get("welfare_popup"):
        # Marketing overlays are restart-only. Their close controls move and
        # are slower and less reliable than room_manager's guarded restart.
        return None
    if actions.get("android_home"):
        return (
            "launch-game",
            f"tapfast {device} {GAME_LAUNCH_POINT[0]} {GAME_LAUNCH_POINT[1]}",
        )
    if actions.get("system_settings"):
        return "system-settings-back", f"key {device} 4"
    if actions.get("permission_dialog"):
        return "deny-permission", f"key {device} 4"
    point_actions = (
        (
            "room_not_found_popup", "room-error-confirm",
            ROOM_ERROR_CONFIRM_POINT,
        ),
        (
            "permission_guidance", "permission-guidance-confirm",
            PERMISSION_GUIDANCE_CONFIRM_POINT,
        ),
        (
            "announcement_popup", "announcement-close",
            ANNOUNCEMENT_CLOSE_POINT,
        ),
        ("final_score", "final-score-back", VICTORY_BACK_POINT),
        ("round_reveal_confirm", "round-reveal-confirm", SUBMIT_SELECTED_POINT),
        ("beans_popup", "beans-popup-close", BEANS_POPUP_CLOSE_POINT),
        ("player_info_popup", "player-info-close", PLAYER_INFO_CLOSE_POINT),
        ("center_popup_confirm", "popup-back", POPUP_CONFIRM_POINT),
        ("baojing_confirm", "baojing-confirm", BAOJING_CONFIRM_POINT),
        ("submit_selected", "submit-selected", SUBMIT_SELECTED_POINT),
        ("confirm_button", "confirm", CONFIRM_POINT),
        ("ready", "ready", READY_POINT),
    )
    for flag, label, point in point_actions:
        if actions.get(flag):
            return label, f"tapfast {device} {point[0]} {point[1]}"
    return None


def act_from_live_state(
    locks: dict[str, tuple[str, float]],
    *,
    devices: tuple[str, ...] | list[str],
    dry_run: bool = False,
    max_age: float = 10.0,
    hold_final_score: bool = False,
    decision_devices: list[str] | None = None,
) -> str:
    """Execute cheap UI actions from the controller JSON in one batch."""
    if decision_devices is not None:
        decision_devices.clear()
    if command_pending():
        return "waiting-command"
    try:
        if time.time() - LIVE_STATE.stat().st_mtime > max_age:
            return "idle"
        payload = json.loads(LIVE_STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "idle"

    now = time.time()
    visible = False
    decision_needed = False
    lines = []
    labels = []
    for device in devices:
        state = (payload.get("devices") or {}).get(device) or {}
        actions = state.get("actions") or {}
        if actions.get("promotion_popup") or actions.get("welfare_popup"):
            # Do not let an underlying/overlapping button label route this
            # device into either the fast tap path or full recognition.
            visible = True
            locks[device] = ("marketing-popup-restart-only", now)
            continue
        device_decision_needed = (
            state.get("urgency") == "discard"
            or any(
                actions.get(flag)
                for flag in (
                    "hu_button",
                    "chi_button",
                    "peng_button",
                    "pass_button",
                    "chi_choice_popup",
                    "bi_choice_popup",
                    "discard_guide",
                )
            )
        )
        if device_decision_needed and decision_devices is not None:
            decision_devices.append(device)
        decision_needed = decision_needed or device_decision_needed
        action = controller_fast_action(device, state)
        if action is None:
            locks.pop(device, None)
            continue
        visible = True
        label, line = action
        if hold_final_score and label == "final-score-back":
            locks[device] = (label, now)
            continue
        signature = label
        previous = locks.get(device)
        if previous and previous[0] == signature and now - previous[1] < 5.0:
            continue
        locks[device] = (signature, now)
        if label in {
            "final-score-back", "system-settings-back",
            "player-info-close", "popup-back",
        } and not dry_run:
            frame = state.get("frame")
            if frame:
                collect_frame(Path(frame), f"{device}-{label}")
        lines.append(line)
        labels.append(f"{device} {label}")

    if not lines:
        if visible:
            return "fast-locked"
        return "decision-needed" if decision_needed else "passive"
    if not dry_run:
        write_command("fast-controller-actions", lines)
    return "fast: " + ", ".join(labels)


def collect_frame(frame: Path, tag: str) -> Path | None:
    COLLECT.mkdir(parents=True, exist_ok=True)
    dst = COLLECT / f"{time.strftime('%Y%m%d-%H%M%S')}-{tag}-{frame.name}"
    try:
        shutil.copy2(frame, dst)
        return dst
    except OSError:
        return None


def write_discard_decision(detection: Detection, sample: Path | None) -> None:
    if not detection.discard_decision:
        return
    payload = {
        "schema": "mayou.auto-decision.v1",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": detection.device,
        "action": "discard",
        "source_frame": str(detection.frame),
        "sample_frame": str(sample) if sample else None,
        **detection.discard_decision,
    }
    COLLECT.mkdir(parents=True, exist_ok=True)
    out = COLLECT / (
        f"{time.strftime('%Y%m%d-%H%M%S')}-{detection.device}-discard-decision.json"
    )
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_action_decision(
    detection: Detection,
    action: str,
    sample: Path | None,
) -> None:
    """Persist non-discard actions in the same machine-readable event stream."""
    payload = {
        "schema": "mayou.auto-decision.v1",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": detection.device,
        "action": action,
        "source_frame": str(detection.frame),
        "sample_frame": str(sample) if sample else None,
    }
    if detection.peng_decision:
        payload["response_decision"] = detection.peng_decision
    if detection.chi_decision:
        payload["response_decision"] = detection.chi_decision
    if detection.chi_choice_decision:
        payload["chi_choice_decision"] = detection.chi_choice_decision
    if detection.bi_choice_decision:
        payload["bi_choice_decision"] = detection.bi_choice_decision
    COLLECT.mkdir(parents=True, exist_ok=True)
    out = COLLECT / (
        f"{time.strftime('%Y%m%d-%H%M%S')}-{detection.device}-{action}-decision.json"
    )
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def detection_action_kind(detection: Detection) -> str | None:
    checks = (
        ("stop", detection.stop_reason is not None),
        ("system_settings", detection.has_system_settings),
        ("permission", detection.has_permission),
        ("final_score", detection.has_final_score),
        ("round_reveal_confirm", detection.has_round_reveal_confirm),
        ("beans_popup", detection.has_beans_popup),
        ("marketing_popup", detection.has_welfare_popup),
        ("player_info", detection.has_player_info_popup),
        ("popup", detection.has_popup_confirm),
        ("bi_choice", detection.has_bi_choice),
        ("chi_choice", detection.has_chi_choice),
        ("submit_selected", detection.has_submit_selected),
        ("confirm", detection.has_confirm),
        ("ready", detection.has_ready),
        ("hu", detection.has_hu),
        ("peng", detection.has_peng),
        ("chi", detection.has_chi),
        ("pass", detection.has_pass),
        ("discard", detection.can_discard and detection.discard_point is not None),
        (
            "review_discard",
            detection.can_discard and detection.discard_point is None,
        ),
    )
    return next((name for name, active in checks if active), None)


def detection_action_state(detection: Detection, action_kind: str) -> str:
    # A selected/raised hand tile changes the visual fingerprint before the
    # turn has actually advanced. Discard and transition actions therefore
    # stay locked until an idle/different action is observed. Response windows
    # are keyed by the device-local controller event so a later response cannot
    # inherit an old visual lock. Discards use only the wall/turn region: it
    # changes on a later turn but not when a tile is raised.
    retryable = {
        "permission",
        "round_reveal_confirm",
        "beans_popup",
        "welfare_popup",
        "player_info",
        "popup",
        "bi_choice",
        "chi_choice",
        "submit_selected",
        "confirm",
        "ready",
        "hu",
    }
    semantic_action = (
        "discard"
        if action_kind == "review_discard"
        else action_kind
    )
    if semantic_action in RESPONSE_ACTIONS:
        signature = detection.state_signature or "visible"
        if isinstance(detection.action_event_id, int):
            epoch = detection.controller_epoch or "legacy"
            return (
                f"response:{epoch}:{detection.action_event_id}:{signature}"
            )
        return f"response:{signature}"
    if semantic_action == "discard":
        signature = (
            detection.discard_turn_signature
            or detection.state_signature
            or "visible"
        )
        return f"discard:{signature}"
    if semantic_action in {"chi_choice", "bi_choice"}:
        signature = detection.state_signature or "visible"
        return f"{semantic_action}:{signature}"
    if action_kind in retryable:
        return f"{action_kind}:{detection.frame.name}"
    if action_kind == "discard" and detection.discard_turn_signature:
        return f"discard:{detection.discard_turn_signature}"
    if action_kind not in {"pass", "review_discard"} or not detection.state_signature:
        return action_kind
    return f"{action_kind}:{detection.state_signature}"


def act_once(
    cooldown: dict[str, float],
    acted_frames: set[str] | None = None,
    action_states: dict[str, str] | None = None,
    detection_cache: dict[str, Detection] | None = None,
    *,
    devices: tuple[str, ...] | list[str] | None = None,
    dry_run: bool = False,
    allow_discard: bool = False,
    frame_max_age: float = 15.0,
    hold_final_score: bool = False,
    journal: BaselineExecutionJournal | None = None,
    opening_guide_memories: dict[str, dict] | None = None,
    strategy_profiles: dict[str, str] | None = None,
) -> str:
    devices = list(DEVICES) if devices is None else list(devices)
    strategy_profiles = {
        **DEFAULT_DEVICE_STRATEGY_PROFILES,
        **(strategy_profiles or {}),
    }
    if acted_frames is None:
        acted_frames = set()
    if action_states is None:
        action_states = {}
    if detection_cache is None:
        detection_cache = {}
    if command_pending():
        return "waiting-command"
    now = time.time()
    detections: list[Detection] = []
    current_cache_keys: set[str] = set()
    for dev in devices:
        frame = latest_frame(dev, max_age=frame_max_age)
        if frame:
            recent_claim_floor = None
            recent_claim_choice = None
            pao_upgrade_receipt = None
            detect_kwargs = {}
            if (
                journal is not None
                and (
                    dev in journal.recent_claim_floors
                    or dev in journal.recent_discard_receipts
                )
            ):
                epoch, discard_event_id = current_visible_event_identity(
                    dev,
                    ["discard_guide"],
                    max_age=frame_max_age,
                )
                if dev in journal.recent_claim_floors:
                    recent_claim_floor = journal.recent_claim_floor(
                        dev,
                        epoch,
                        discard_event_id,
                        now=now,
                    )
                if dev in journal.recent_discard_receipts:
                    pao_upgrade_receipt = (
                        journal.recent_pao_upgrade_receipt(
                            dev,
                            epoch,
                            discard_event_id,
                            now=now,
                        )
                    )
                choice_epoch, choice_event_id = (
                    current_visible_event_identity(
                        dev,
                        ["chi_choice_popup", "bi_choice_popup"],
                        max_age=frame_max_age,
                    )
                )
                recent_claim_choice = journal.recent_claim_choice(
                    dev,
                    choice_epoch,
                    choice_event_id,
                    now=now,
                )
            cache_key = str(frame)
            strategy_profile = strategy_profiles.get(
                dev,
                _action_policy.BASELINE_STRATEGY_PROFILE,
            )
            cache_key += f"|strategy={strategy_profile}"
            if recent_claim_floor is not None:
                cache_key += (
                    "|claim="
                    f"{recent_claim_floor['controller_epoch']}:"
                    f"{recent_claim_floor['claim_event_id']}:"
                    f"{recent_claim_floor['discard_event_id']}:"
                    f"{recent_claim_floor['meld_tile_floor']}"
                )
            if recent_claim_choice is not None:
                cache_key += (
                    "|choice="
                    f"{recent_claim_choice['controller_epoch']}:"
                    f"{recent_claim_choice['claim_event_id']}:"
                    f"{recent_claim_choice['choice_event_id']}:"
                    f"{recent_claim_choice['claim_code']}"
                )
            if pao_upgrade_receipt is not None:
                cache_key += (
                    "|pao-receipt="
                    f"{pao_upgrade_receipt['controller_epoch']}:"
                    f"{pao_upgrade_receipt['discard_event_id']}:"
                    f"{pao_upgrade_receipt['current_discard_event_id']}:"
                    f"{pao_upgrade_receipt['event_gap']}"
                )
            if opening_guide_memories is not None:
                detect_kwargs["opening_guide_memory"] = (
                    opening_guide_memories.setdefault(dev, {})
                )
            if strategy_profile != _action_policy.BASELINE_STRATEGY_PROFILE:
                detect_kwargs["strategy_profile"] = strategy_profile
            current_cache_keys.add(cache_key)
            if cache_key not in detection_cache:
                if recent_claim_floor is not None:
                    detect_kwargs["recent_claim_floor"] = recent_claim_floor
                if recent_claim_choice is not None:
                    detect_kwargs["recent_claim_choice"] = recent_claim_choice
                if pao_upgrade_receipt is not None:
                    detect_kwargs["pao_upgrade_receipt"] = (
                        pao_upgrade_receipt
                    )
                detection_cache[cache_key] = (
                    detect(dev, frame, **detect_kwargs)
                    if detect_kwargs else detect(dev, frame)
                )
            detections.append(detection_cache[cache_key])
    if len(detection_cache) > 64:
        for cache_key in list(detection_cache):
            if len(detection_cache) <= 32:
                break
            if cache_key not in current_cache_keys:
                detection_cache.pop(cache_key, None)

    eligible: list[tuple[Detection, str]] = []
    for detection in detections:
        action_kind = detection_action_kind(detection)
        if journal is not None:
            journal.observe_detection(
                detection,
                action_kind,
                now=now,
            )
            if action_kind is not None:
                action_kind = journal.response_action_for_retry(
                    detection,
                    action_kind,
                    now=now,
                )
        if action_kind is None:
            action_states.pop(detection.device, None)
            continue
        if str(detection.frame) in acted_frames:
            continue
        action_state = detection_action_state(detection, action_kind)
        if (
            action_states.get(detection.device) == action_state
            and not (
                journal is not None
                and journal.retry_due(
                    detection,
                    detection.action_event_id,
                    action_kind,
                    now=now,
                )
            )
        ):
            continue
        if now - cooldown.get(detection.device, 0.0) < ACTION_COOLDOWN:
            continue
        eligible.append((detection, action_kind))

    # Response bars are independent per device. Queue all recognized choices
    # together, but bind every tap to the controller event that was analyzed.
    if (
        len(eligible) >= 2
        and all(kind in RESPONSE_ACTIONS for _d, kind in eligible)
    ):
        lines = []
        labels = []
        prepared = []
        for detection, action_kind in eligible:
            event_id, error = resolve_action_event(
                detection,
                action_kind,
                dry_run=dry_run,
            )
            if event_id is None:
                action_states.pop(detection.device, None)
                if journal is not None:
                    journal.record_review(
                        detection,
                        event_id=detection.action_event_id,
                        action=action_kind,
                        reason=error or "response action event unavailable",
                    )
                continue
            if (
                journal is not None
                and journal.contains(
                    detection.device,
                    event_id,
                    action_kind,
                    detection=detection,
                    now=now,
                )
            ):
                journal.record_suppressed_duplicate(
                    detection,
                    event_id=event_id,
                    action=action_kind,
                )
                action_states[detection.device] = detection_action_state(
                    detection, action_kind,
                )
                cooldown[detection.device] = now
                acted_frames.add(str(detection.frame))
                continue
            point = ACTION_POINTS[action_kind]
            line = event_bound_tap_line(
                detection,
                action_kind,
                event_id,
                point,
            )
            lines.append(line)
            labels.append(f"{detection.device} {action_kind}")
            prepared.append((detection, action_kind, event_id, line))
            action_states[detection.device] = detection_action_state(
                detection, action_kind
            )
            cooldown[detection.device] = now
            acted_frames.add(str(detection.frame))
        if not lines:
            return "duplicate-suppressed" if eligible else "idle"
        samples: dict[str, Path | None] = {}
        for detection, action_kind, _event_id, _line in prepared:
            if not dry_run:
                sample = collect_frame(
                    detection.frame, f"{detection.device}-{action_kind}"
                )
                samples[detection.device] = sample
                write_action_decision(detection, action_kind, sample)
        if not dry_run:
            command_file = write_command("batch-response-actions", lines)
            if journal is not None:
                for detection, action_kind, event_id, line in prepared:
                    journal.record_queued(
                        detection,
                        event_id=event_id,
                        action=action_kind,
                        command=line,
                        sample=samples.get(detection.device),
                        command_file=command_file,
                    )
        return "batch: " + ", ".join(labels)

    # Round transitions can still be batched. They do not depend on hand
    # recognition and retain their short-lived visual action lock.
    transition_points = {
        "confirm": CONFIRM_POINT,
        "ready": READY_POINT,
    }
    if (
        len(eligible) >= 2
        and all(kind in transition_points for _d, kind in eligible)
    ):
        lines = []
        labels = []
        for detection, action_kind in eligible:
            point = transition_points[action_kind]
            lines.append(
                f"tapfast {detection.device} {point[0]} {point[1]}"
            )
            labels.append(f"{detection.device} {action_kind}")
            action_states[detection.device] = detection_action_state(
                detection, action_kind,
            )
            cooldown[detection.device] = now
            acted_frames.add(str(detection.frame))
            if not dry_run:
                sample = collect_frame(
                    detection.frame, f"{detection.device}-{action_kind}"
                )
                write_action_decision(detection, action_kind, sample)
        if not dry_run:
            write_command("batch-transition-actions", lines)
        return "batch: " + ", ".join(labels)

    for d in detections:
        action_kind = detection_action_kind(d)
        if journal is not None and action_kind is not None:
            action_kind = journal.response_action_for_retry(
                d,
                action_kind,
                now=now,
            )
        if action_kind is None:
            action_states.pop(d.device, None)
            continue
        if str(d.frame) in acted_frames:
            continue
        action_state = detection_action_state(d, action_kind)
        if (
            action_states.get(d.device) == action_state
            and not (
                journal is not None
                and journal.retry_due(
                    d,
                    d.action_event_id,
                    action_kind,
                    now=now,
                )
            )
        ):
            continue
        if now - cooldown.get(d.device, 0.0) < ACTION_COOLDOWN:
            continue
        action_states[d.device] = action_state
        if d.stop_reason:
            sample = collect_frame(d.frame, f"{d.device}-{d.stop_reason}")
            if not dry_run:
                write_action_decision(d, f"stop_{d.stop_reason}", sample)
            cooldown[d.device] = now
            acted_frames.add(str(d.frame))
            return f"stop:{d.device}:{d.stop_reason}"
        if d.has_system_settings:
            collect_frame(d.frame, f"{d.device}-system-settings")
            line = f"key {d.device} 4"
            if not dry_run:
                write_command(f"{d.device.lower()}-system-settings-back", [line])
            cooldown[d.device] = now
            acted_frames.add(str(d.frame))
            return f"{d.device}: system-settings-back"
        if d.has_permission:
            collect_frame(d.frame, f"{d.device}-permission")
            line = f"key {d.device} 4"
            if not dry_run:
                write_command(f"{d.device.lower()}-deny-permission", [line])
            cooldown[d.device] = now
            acted_frames.add(str(d.frame))
            return f"{d.device}: deny-permission"
        if d.has_final_score:
            collect_frame(d.frame, f"{d.device}-final-score")
            if hold_final_score:
                cooldown[d.device] = now
                acted_frames.add(str(d.frame))
                return f"{d.device}: hold-final-score"
            line = f"tapfast {d.device} {VICTORY_BACK_POINT[0]} {VICTORY_BACK_POINT[1]}"
            if not dry_run:
                write_command(f"{d.device.lower()}-final-score-back", [line])
            cooldown[d.device] = now
            acted_frames.add(str(d.frame))
            return f"{d.device}: final-score-back"
        if d.has_round_reveal_confirm:
            sample = collect_frame(d.frame, f"{d.device}-round-reveal-confirm")
            if not dry_run:
                write_action_decision(d, "round_reveal_confirm", sample)
            line = (
                f"tapfast {d.device} "
                f"{SUBMIT_SELECTED_POINT[0]} {SUBMIT_SELECTED_POINT[1]}"
            )
            if not dry_run:
                write_command(f"{d.device.lower()}-round-reveal-confirm", [line])
            cooldown[d.device] = now
            acted_frames.add(str(d.frame))
            return f"{d.device}: round-reveal-confirm"
        if d.has_beans_popup:
            sample = collect_frame(d.frame, f"{d.device}-beans-popup")
            if not dry_run:
                write_action_decision(d, "beans_popup_close", sample)
            line = (
                f"tapfast {d.device} "
                f"{BEANS_POPUP_CLOSE_POINT[0]} {BEANS_POPUP_CLOSE_POINT[1]}"
            )
            if not dry_run:
                write_command(f"{d.device.lower()}-beans-popup-close", [line])
            cooldown[d.device] = now
            acted_frames.add(str(d.frame))
            return f"{d.device}: beans-popup-close"
        if action_kind == "marketing_popup":
            collect_frame(d.frame, f"{d.device}-welfare-popup")
            cooldown[d.device] = now
            acted_frames.add(str(d.frame))
            return f"{d.device}: marketing-popup-restart-only"
        if d.has_player_info_popup:
            collect_frame(d.frame, f"{d.device}-player-info")
            line = (
                f"tapfast {d.device} "
                f"{PLAYER_INFO_CLOSE_POINT[0]} {PLAYER_INFO_CLOSE_POINT[1]}"
            )
            if not dry_run:
                write_command(f"{d.device.lower()}-player-info-close", [line])
            cooldown[d.device] = now
            acted_frames.add(str(d.frame))
            return f"{d.device}: player-info-close"
        if d.has_bi_choice:
            decision = d.bi_choice_decision or {}
            point = decision.get("point")
            if not point or len(point) != 2:
                reason = (
                    decision.get("reason")
                    or "bi choice options could not be ranked reliably"
                )
                sample = (
                    collect_frame(d.frame, f"{d.device}-bi-choice-review")
                    if not dry_run else None
                )
                if not dry_run:
                    write_action_decision(d, "review_bi_choice", sample)
                if journal is not None:
                    journal.record_review(
                        d,
                        event_id=d.action_event_id,
                        action="bi_choice",
                        reason=reason,
                    )
                return f"needs-review:{d.device}:bi-choice:{reason}"
            event_id, error = resolve_action_event(
                d,
                "bi_choice",
                dry_run=dry_run,
            )
            if event_id is None:
                action_states.pop(d.device, None)
                if journal is not None:
                    journal.record_review(
                        d,
                        event_id=d.action_event_id,
                        action="bi_choice",
                        reason=error or "bi choice event unavailable",
                    )
                return f"needs-review:{d.device}:bi-choice:{error}"
            if (
                journal is not None
                and journal.contains(
                    d.device,
                    event_id,
                    "bi_choice",
                    detection=d,
                    now=now,
                )
            ):
                journal.record_suppressed_duplicate(
                    d,
                    event_id=event_id,
                    action="bi_choice",
                )
                cooldown[d.device] = now
                acted_frames.add(str(d.frame))
                return f"{d.device}: duplicate bi-choice suppressed"
            sample = collect_frame(d.frame, f"{d.device}-bi-choice")
            if not dry_run:
                write_action_decision(d, "choose_bi_option", sample)
            line = event_bound_tap_line(
                d,
                "bi_choice",
                event_id,
                point,
            )
            if not dry_run:
                command_file = write_command(
                    f"{d.device.lower()}-bi-choice", [line]
                )
                if journal is not None:
                    journal.record_queued(
                        d,
                        event_id=event_id,
                        action="bi_choice",
                        command=line,
                        sample=sample,
                        command_file=command_file,
                    )
            cooldown[d.device] = now
            acted_frames.add(str(d.frame))
            selected = decision.get("selected_index")
            return f"{d.device}: bi-choice {selected}"
        if d.has_chi_choice:
            decision = d.chi_choice_decision or {}
            point = decision.get("point")
            if not point or len(point) != 2:
                reason = (
                    decision.get("reason")
                    or "chi choice options could not be ranked reliably"
                )
                sample = (
                    collect_frame(d.frame, f"{d.device}-chi-choice-review")
                    if not dry_run else None
                )
                if not dry_run:
                    write_action_decision(d, "review_chi_choice", sample)
                if journal is not None:
                    journal.record_review(
                        d,
                        event_id=d.action_event_id,
                        action="chi_choice",
                        reason=reason,
                    )
                return f"needs-review:{d.device}:chi-choice:{reason}"
            event_id, error = resolve_action_event(
                d,
                "chi_choice",
                dry_run=dry_run,
            )
            if event_id is None:
                action_states.pop(d.device, None)
                if journal is not None:
                    journal.record_review(
                        d,
                        event_id=d.action_event_id,
                        action="chi_choice",
                        reason=error or "chi choice event unavailable",
                    )
                return f"needs-review:{d.device}:chi-choice:{error}"
            if (
                journal is not None
                and journal.contains(
                    d.device,
                    event_id,
                    "chi_choice",
                    detection=d,
                    now=now,
                )
            ):
                journal.record_suppressed_duplicate(
                    d,
                    event_id=event_id,
                    action="chi_choice",
                )
                cooldown[d.device] = now
                acted_frames.add(str(d.frame))
                return f"{d.device}: duplicate chi-choice suppressed"
            sample = collect_frame(d.frame, f"{d.device}-chi-choice")
            if not dry_run:
                write_action_decision(d, "choose_chi_option", sample)
            line = event_bound_tap_line(
                d,
                "chi_choice",
                event_id,
                point,
            )
            if not dry_run:
                command_file = write_command(
                    f"{d.device.lower()}-chi-choice", [line]
                )
                if journal is not None:
                    journal.record_queued(
                        d,
                        event_id=event_id,
                        action="chi_choice",
                        command=line,
                        sample=sample,
                        command_file=command_file,
                    )
            cooldown[d.device] = now
            acted_frames.add(str(d.frame))
            selected = decision.get("selected_index")
            return f"{d.device}: chi-choice {selected}"
        if d.has_popup_confirm:
            collect_frame(d.frame, f"{d.device}-popup-confirm")
            line = (
                f"tapfast {d.device} "
                f"{POPUP_CONFIRM_POINT[0]} {POPUP_CONFIRM_POINT[1]}"
            )
            if not dry_run:
                write_command(f"{d.device.lower()}-popup-back", [line])
            cooldown[d.device] = now
            acted_frames.add(str(d.frame))
            return f"{d.device}: popup-back"
        if d.has_submit_selected:
            collect_frame(d.frame, f"{d.device}-submit-selected")
            line = f"tapfast {d.device} {SUBMIT_SELECTED_POINT[0]} {SUBMIT_SELECTED_POINT[1]}"
            if not dry_run:
                write_command(f"{d.device.lower()}-submit-selected", [line])
            cooldown[d.device] = now
            acted_frames.add(str(d.frame))
            return f"{d.device}: submit-selected"
        if d.has_confirm:
            sample = collect_frame(d.frame, f"{d.device}-confirm")
            if not dry_run:
                write_action_decision(d, "confirm", sample)
            line = f"tapfast {d.device} {CONFIRM_POINT[0]} {CONFIRM_POINT[1]}"
            if not dry_run:
                write_command(f"{d.device.lower()}-confirm", [line])
            cooldown[d.device] = now
            acted_frames.add(str(d.frame))
            return f"{d.device}: confirm"
        if d.has_ready:
            sample = collect_frame(d.frame, f"{d.device}-ready")
            if not dry_run:
                write_action_decision(d, "ready", sample)
            line = f"tapfast {d.device} {READY_POINT[0]} {READY_POINT[1]}"
            if not dry_run:
                write_command(f"{d.device.lower()}-ready", [line])
            cooldown[d.device] = now
            acted_frames.add(str(d.frame))
            return f"{d.device}: ready"
        if action_kind in RESPONSE_ACTIONS:
            event_id, error = resolve_action_event(
                d,
                action_kind,
                dry_run=dry_run,
            )
            if event_id is None:
                action_states.pop(d.device, None)
                if journal is not None:
                    journal.record_review(
                        d,
                        event_id=d.action_event_id,
                        action=action_kind,
                        reason=error or "response action event unavailable",
                    )
                return f"needs-review:{d.device}:{action_kind}:{error}"
            if (
                journal is not None
                and journal.contains(
                    d.device,
                    event_id,
                    action_kind,
                    detection=d,
                    now=now,
                )
            ):
                journal.record_suppressed_duplicate(
                    d,
                    event_id=event_id,
                    action=action_kind,
                )
                cooldown[d.device] = now
                acted_frames.add(str(d.frame))
                return (
                    f"{d.device}: duplicate "
                    f"{execution_action_family(action_kind)} suppressed"
                )
            sample = (
                collect_frame(d.frame, f"{d.device}-{action_kind}")
                if not dry_run else None
            )
            if not dry_run:
                write_action_decision(d, action_kind, sample)
            line = event_bound_tap_line(
                d,
                action_kind,
                event_id,
                ACTION_POINTS[action_kind],
            )
            if not dry_run:
                command_file = write_command(
                    f"{d.device.lower()}-auto-{action_kind}",
                    [line],
                )
                if journal is not None:
                    journal.record_queued(
                        d,
                        event_id=event_id,
                        action=action_kind,
                        command=line,
                        sample=sample,
                        command_file=command_file,
                    )
            cooldown[d.device] = now
            acted_frames.add(str(d.frame))
            detail = (
                (d.peng_decision or {}).get("tile")
                if action_kind == "peng"
                else (d.chi_decision or {}).get("offered_tile")
                if action_kind == "chi"
                else None
            )
            return (
                f"{d.device}: {action_kind} {detail or '?'}"
                if detail is not None
                else f"{d.device}: {action_kind}"
            )
        if action_kind == "review_discard":
            decision = d.discard_decision or {}
            reason = decision.get("reason") or "no reliable discard point"
            # Recognition quality can improve while the semantic turn remains
            # unchanged. Keep the frame guarded, but let a fresh frame retry.
            action_states.pop(d.device, None)
            cooldown[d.device] = now
            acted_frames.add(str(d.frame))
            if journal is not None:
                journal.record_review(
                    d,
                    event_id=d.action_event_id,
                    action="discard",
                    reason=reason,
                )
            return (
                f"needs-review:{d.device}:discard:"
                f"{reason}"
            )
        if allow_discard and d.can_discard and d.discard_point:
            x, y = d.discard_point
            offered_code = (
                d.discard_decision.get("code") if d.discard_decision else None
            )
            event_id, error = resolve_action_event(
                d,
                "discard",
                dry_run=dry_run,
            )
            if event_id is None:
                action_states.pop(d.device, None)
                if journal is not None:
                    journal.record_review(
                        d,
                        event_id=d.action_event_id,
                        action="discard",
                        reason=error or "discard action event unavailable",
                    )
                return (
                    f"needs-review:{d.device}:discard:"
                    f"{error}"
                )
            if (
                journal is not None
                and journal.contains(
                    d.device,
                    event_id,
                    "discard",
                    detection=d,
                    now=now,
                )
            ):
                journal.record_suppressed_duplicate(
                    d,
                    event_id=event_id,
                    action="discard",
                )
                reuse_wait = journal.event_state_reuse_wait_seconds(
                    d.device,
                    event_id,
                    "discard",
                    detection=d,
                    now=now,
                )
                if reuse_wait is not None:
                    # Re-evaluate at the exact safety-window boundary even if
                    # the controller keeps the same event and turn signature.
                    action_states.pop(d.device, None)
                    cooldown[d.device] = (
                        now + max(0.0, reuse_wait - ACTION_COOLDOWN)
                    )
                else:
                    cooldown[d.device] = now
                acted_frames.add(str(d.frame))
                return (
                    f"{d.device}: duplicate discard event suppressed"
                )
            sample = (
                collect_frame(d.frame, f"{d.device}-discard")
                if not dry_run else None
            )
            if not dry_run:
                write_discard_decision(d, sample)
            target = discard_drag_target((x, y))
            line = (
                f"swipeactionfast {d.device} discard_guide {event_id} {x} {y} "
                f"{target[0]} {target[1]} 450"
            )
            if not dry_run:
                command_file = write_command(
                    f"{d.device.lower()}-auto-discard",
                    [line],
                )
                if journal is not None:
                    journal.record_queued(
                        d,
                        event_id=event_id,
                        action="discard",
                        command=line,
                        sample=sample,
                        command_file=command_file,
                    )
            cooldown[d.device] = now
            acted_frames.add(str(d.frame))
            return (
                f"{d.device}: discard {offered_code or '?'} from {x},{y}"
            )

    return "idle"


def keepalive(
    last_keepalive: float,
    *,
    interval: float,
    dry_run: bool = False,
    devices: tuple[str, ...] | list[str] | None = None,
) -> float:
    now = time.time()
    if now - last_keepalive < interval:
        return last_keepalive
    devices = list(DEVICES) if devices is None else list(devices)
    lines = [
        f"tapfast {dev} {TABLE_KEEPALIVE_POINT[0]} {TABLE_KEEPALIVE_POINT[1]}"
        for dev in devices
    ]
    if not dry_run:
        write_command("keepalive", lines)
    return now


def parse_device_strategy_profiles(
    values: list[str] | tuple[str, ...] | None,
) -> dict[str, str]:
    profiles = dict(DEFAULT_DEVICE_STRATEGY_PROFILES)
    for raw in values or []:
        device, separator, profile = str(raw).partition("=")
        if separator != "=" or device not in BASELINE_DEVICES:
            raise ValueError(
                "device strategy must be DEVICE=PROFILE for one of "
                f"{', '.join(BASELINE_DEVICES)}"
            )
        if profile not in _action_policy.SUPPORTED_STRATEGY_PROFILES:
            raise ValueError(
                f"unsupported strategy profile for {device}: {profile}"
            )
        profiles[device] = profile
    return profiles


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--poll", type=float, default=1.0)
    parser.add_argument("--keepalive", type=float, default=120.0)
    parser.add_argument("--frame-max-age", type=float, default=15.0)
    parser.add_argument("--allow-discard", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--hold-final-score", action="store_true")
    parser.add_argument(
        "--operation-mode",
        choices=("observe", "step_confirm", "auto"),
        default="observe",
    )
    parser.add_argument(
        "--trace",
        default="runtime/baseline-execution-trace.ndjson",
    )
    parser.add_argument(
        "--metrics",
        default="runtime/baseline-player-metrics.json",
    )
    parser.add_argument(
        "--devices",
        nargs="+",
        choices=BASELINE_DEVICES,
        default=list(BASELINE_DEVICES),
    )
    parser.add_argument(
        "--device-strategy",
        action="append",
        default=[],
        metavar="DEVICE=PROFILE",
        help=(
            "per-device rollback-safe strategy profile; repeat for each "
            "override"
        ),
    )
    args = parser.parse_args()
    try:
        strategy_profiles = parse_device_strategy_profiles(
            args.device_strategy,
        )
    except ValueError as exc:
        parser.error(str(exc))

    set_operation_mode(
        args.operation_mode,
        actions_frozen=args.operation_mode != "auto",
        actor="auto_player",
        reason="auto_player startup mode",
        preserve_action_lease=True,
    )

    trace_path = Path(args.trace)
    metrics_path = Path(args.metrics)
    if not trace_path.is_absolute():
        trace_path = ROOT / trace_path
    if not metrics_path.is_absolute():
        metrics_path = ROOT / metrics_path
    journal = (
        None
        if args.dry_run
        else BaselineExecutionJournal.load(trace_path, metrics_path)
    )
    if journal is not None:
        journal.metrics["strategy_profiles"] = {
            device: strategy_profiles[device]
            for device in args.devices
        }
        journal.flush(force=True)
    cooldown: dict[str, float] = {}
    acted_frames: set[str] = set()
    action_states: dict[str, str] = {}
    detection_cache: dict[str, Detection] = {}
    opening_guide_memories: dict[str, dict] = {}
    fast_locks: dict[str, tuple[str, float]] = {}
    start = time.time()
    last_keepalive = start
    while time.time() - start < args.seconds:
        if journal is not None:
            journal.heartbeat()
        if not operation_actions_allowed():
            time.sleep(args.poll)
            continue
        if not room_manager_allows_gameplay():
            time.sleep(args.poll)
            continue
        last_keepalive = keepalive(
            last_keepalive,
            interval=args.keepalive,
            dry_run=args.dry_run,
            devices=args.devices,
        )
        decision_devices: list[str] = []
        result = act_from_live_state(
            fast_locks,
            devices=args.devices,
            dry_run=args.dry_run,
            max_age=args.frame_max_age,
            hold_final_score=args.hold_final_score,
            decision_devices=decision_devices,
        )
        if result == "decision-needed":
            result = act_once(
                cooldown,
                acted_frames,
                action_states,
                detection_cache,
                devices=decision_devices,
                dry_run=args.dry_run,
                allow_discard=args.allow_discard,
                frame_max_age=args.frame_max_age,
                hold_final_score=args.hold_final_score,
                journal=journal,
                opening_guide_memories=opening_guide_memories,
                strategy_profiles=strategy_profiles,
            )
        if result not in {
            "idle",
            "passive",
            "fast-locked",
            "waiting-command",
            "duplicate-suppressed",
        }:
            print(time.strftime("%H:%M:%S"), result, flush=True)
        if result.startswith("stop:"):
            break
        time.sleep(args.poll)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
