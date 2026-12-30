#!/usr/bin/env python3
"""Continuously convert controller frames into panel-ready validation JSON."""
from __future__ import annotations

import argparse
import ctypes
import copy
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.engine.action_policy import (
    MIN_STRATEGY_TILE_CONFIDENCE,
    evaluate_chi_choice_options,
)
from src.engine.live_strategy import (
    RULES_STRATEGY_VARIANT,
    SUPPORTED_STRATEGY_VARIANTS,
    configure_default_strategy_variant,
    recommend_live_discard,
)
from src.engine.tiles import DECK_COUNT_PER_KIND, parse
from src.recognize import hand_reader
from src.recognize.hand_reader import load_templates, rank_cell, rank_glyph
from src.recognize.multiview import DEVICE_ORDER
from tools.adb.device_config import SINGLE_DEVICE_NAMES
from src.recognize.perception import action_snapshot, detect_actions
from src.runtime_identity import account_context
from src.state.round_ledger import RoundLedger
from tools.build_validation_state import (
    build_validation_state,
    ledger_verified_response_hand,
)


_BRIDGE_MUTEX_HANDLE = None


def acquire_bridge_mutex(target: str) -> bool:
    """Return False when a bridge for this target is already running."""
    global _BRIDGE_MUTEX_HANDLE
    if os.name != "nt":
        return True
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = (
        ctypes.c_void_p,
        ctypes.c_bool,
        ctypes.c_wchar_p,
    )
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    handle = kernel32.CreateMutexW(
        None,
        False,
        f"Local\\MayouValidationBridge-{target}",
    )
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    if ctypes.get_last_error() == 183:
        kernel32.CloseHandle(handle)
        return False
    _BRIDGE_MUTEX_HANDLE = handle
    return True


ANALYZE_URGENCIES = {
    "blocking_popup",
    "bi_choice",
    "claim_choice",
    "discard",
    "discard_confirm",
    "response",
    "settlement",
    "terminal",
    "transition",
}

ACTIONABLE_TRANSITIONS = {"ready", "confirm_button"}
CONFIRMED_DEGRADED_MIN_HAND_CONFIDENCE = 0.40
CONFIRMED_DEGRADED_MIN_DISCARD_CONFIDENCE = (
    MIN_STRATEGY_TILE_CONFIDENCE
)
CONFIRMED_SELECTED_TILE_MIN_CONFIDENCE = 0.60
CONFIRMED_SELECTED_TILE_MIN_MARGIN = 0.20
CONFIRMED_SELECTED_TILE_HITS = 5
CONFIRMED_DEGRADED_LOW_CONFIDENCE_CUTOFF = 0.60
CONFIRMED_DEGRADED_HITS = 3
CONFIRMED_DEGRADED_LOW_CONFIDENCE_HITS = 5
COMPACT_CLAIM_HAND_SIZE = 3
COMPACT_CLAIM_MIN_LEDGER_CONFIDENCE = 0.75
COMPACT_CLAIM_CONFIRMATION_HITS = 5
AUTO_MELD_CONFIRMATION_WINDOW = 12
AUTO_MELD_TING_MIN_CANDIDATE_CONFIDENCE = 0.58
AUTO_MELD_TING_MIN_BADGE_RATIO = 0.30
AUTO_MELD_TING_MIN_ALIGNED_CONFIDENCE = 0.80
AUTO_MELD_TING_MAX_AMBIGUOUS_MARGIN = 0.03
ROUND_START_TING_CONFIRMATION_HITS = 5
ROUND_START_TING_CONFIRMATION_WINDOW = 12
AUTO_PLAYER_COLLECTION = ROOT / "runtime" / "collections" / "auto_player"
DEFAULT_PREVIEW_DIR = ROOT / "runtime" / "preview"
DISPLAY_FRAME_RETENTION = 16
DISPLAY_FRAME_COPY_CHUNK_BYTES = 1024 * 1024
DEFAULT_IDLE_HEARTBEAT_SECONDS = 20.0
OPENING_GUIDE_MIN_FRAMES = 12
OPENING_GUIDE_MIN_POSITION_HITS = 6
OPENING_GUIDE_MIN_POSITION_CONFIDENCE = 0.62
OPENING_GUIDE_MIN_STACK_CONFIDENCE = 0.75
OPENING_GUIDE_MIN_OCCLUDED_CANDIDATE_CONFIDENCE = 0.25
OPENING_GUIDE_MIN_CANDIDATE_FRAME_RATIO = 0.25
OPENING_GUIDE_INFERRED_CONFIDENCE = 0.65
OPENING_GUIDE_MIXED_TEN_TEMPLATE_DIR = (
    ROOT
    / "assets"
    / "templates"
    / "redfinger"
    / "opening_guide_mixed_ten"
)
OPENING_GUIDE_MIXED_TEN_MIN_CELL_CONFIDENCE = 0.80
OPENING_GUIDE_MIXED_TEN_MIN_CELL_MARGIN = 0.70
OPENING_GUIDE_MIXED_TEN_MIN_GLYPH_CONFIDENCE = 0.80
OPENING_GUIDE_MIXED_TEN_MIN_GLYPH_MARGIN = 0.12
OPENING_GUIDE_MIXED_TEN_MIN_FRAME_RATIO = (
    OPENING_GUIDE_MIN_CANDIDATE_FRAME_RATIO
)
OPENING_GUIDE_MIXED_TEN_CONFIDENCE = 0.80
OPENING_GUIDE_SAME_STACK_REFERENCE_DIR = (
    ROOT
    / "assets"
    / "templates"
    / "redfinger"
    / "opening_guide_same_stack"
)
OPENING_GUIDE_SAME_STACK_REFERENCE_MIN_CELL_CONFIDENCE = 0.90
OPENING_GUIDE_SAME_STACK_REFERENCE_MIN_FRAME_RATIO = (
    OPENING_GUIDE_MIN_CANDIDATE_FRAME_RATIO
)
OPENING_GUIDE_SAME_STACK_REFERENCE_CONFIDENCE = 0.90
OPENING_GUIDE_PARTIAL_MIN_VISIBLE_CONFIDENCE = 0.75
OPENING_GUIDE_GUIDE_OCCLUSION_MIN_CENTER_X = 840.0
OPENING_GUIDE_BURST_MAX_FRAMES = 16
OPENING_GUIDE_BURST_MAX_SPAN_SECONDS = 2.5


def read_json(path: Path) -> dict[str, Any]:
    for attempt in range(20):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (PermissionError, json.JSONDecodeError):
            if attempt == 19:
                raise
            time.sleep(0.01 * (attempt + 1))
    raise RuntimeError("unreachable")


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for attempt in range(20):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05 * (attempt + 1))


def load_claim_memory(path: Path, *, target: str) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        payload = read_json(path)
    except (OSError, ValueError, TypeError):
        return {}
    if payload.get("target_device") != target:
        return {}
    claims = payload.get("known_self_claims")
    if not isinstance(claims, dict):
        return {}
    return {
        str(index): copy.deepcopy(claim)
        for index, claim in claims.items()
        if isinstance(claim, dict)
        and claim.get("confirmed") is True
        and isinstance(claim.get("codes"), list)
        and len(claim["codes"]) in (3, 4)
    }


def save_claim_memory(
    path: Path,
    *,
    target: str,
    known_self_claims: dict[str, dict[str, Any]],
) -> None:
    atomic_write_json(
        path,
        {
            "schema": "mayou.validation-claim-memory.v1",
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "target_device": target,
            "known_self_claims": copy.deepcopy(known_self_claims),
        },
    )


def frame_paths(live_state: dict[str, Any]) -> dict[str, Path]:
    frames = {}
    devices = live_state.get("devices", {})
    for device in (SINGLE_DEVICE_NAMES if len(devices) == 1 else DEVICE_ORDER):
        raw = devices.get(device, {}).get("frame")
        if raw:
            frames[device] = Path(raw)
    return frames


def read_active_room_context(
    path: Path,
    *,
    max_age: float = 10.0,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Return fresh room identity without making room control authoritative."""
    try:
        timestamp = time.time() if now is None else float(now)
        if timestamp - path.stat().st_mtime > max_age:
            return None
        payload = read_json(path)
    except (OSError, ValueError, TypeError):
        return None
    room_code = str(payload.get("room_code") or "")
    stage = str(payload.get("stage") or "")
    if (
        stage not in {"joining", "monitoring", "complete"}
        or len(room_code) != 6
        or not room_code.isdigit()
    ):
        return None
    return {
        "room_code": room_code,
        "stage": stage,
        "completed_rooms": max(0, int(payload.get("completed_rooms", 0))),
        "updated_at": payload.get("updated_at"),
    }


def read_execution_context(
    path: Path,
    state: dict[str, Any],
    *,
    target: str,
    max_age: float = 120.0,
    now: float | None = None,
) -> dict[str, Any]:
    """Return the matching lifecycle record or the current recommendation."""
    timestamp = time.time() if now is None else float(now)
    payload = None
    try:
        candidate = read_json(path)
        updated_at = float(candidate.get("updated_at_epoch", 0.0))
        same_target = candidate.get("target_device") == target
        same_epoch = candidate.get("controller_epoch") in {
            None,
            (state.get("bridge") or {}).get("controller_epoch"),
        }
        current_round = (state.get("ledger") or {}).get("round_id")
        execution_round = candidate.get("ledger_round_id")
        same_round = (
            not current_round
            or not execution_round
            or current_round == execution_round
        )
        if (
            same_target
            and same_epoch
            and same_round
            and timestamp - updated_at <= max_age
        ):
            payload = candidate
    except (OSError, TypeError, ValueError):
        pass

    decision = state.get("decision") or {}
    if (
        decision.get("status") == "recommendation"
        and decision.get("action")
    ):
        current_event = (
            (state.get("bridge") or {}).get("target_action_event_id")
            or (state.get("bridge") or {}).get("controller_event_id")
        )
        payload_event = (
            (payload or {}).get("controller_action_event_id")
            or (payload or {}).get("controller_event_id")
        )
        if (
            payload is None
            or payload_event != current_event
            or payload.get("action") != decision.get("action")
        ):
            return {
                "schema": "mayou.execution-state.v1",
                "target_device": target,
                "stage": "recommended",
                "action": decision.get("action"),
                "code": decision.get("code"),
                "controller_epoch": (
                    state.get("bridge") or {}
                ).get("controller_epoch"),
                "controller_event_id": (
                    state.get("bridge") or {}
                ).get("controller_event_id"),
                "controller_action_event_id": current_event,
                "state_revision": state.get("state_revision"),
                "updated_at_epoch": timestamp,
            }
    return payload or {
        "schema": "mayou.execution-state.v1",
        "target_device": target,
        "stage": "idle",
        "updated_at_epoch": timestamp,
    }


def usable_clean_preview(
    state_path: Path,
    *,
    target: str,
    max_age: float = 8.0,
    now: float | None = None,
) -> Path | None:
    """Return an explicitly configured, fresh, stable preview frame."""
    if not state_path.exists():
        return None
    now = time.time() if now is None else now
    try:
        if now - state_path.stat().st_mtime > max_age:
            return None
        state = read_json(state_path)
        if state.get("target_device") != target:
            return None
        if not (state.get("stability") or {}).get("review_ready"):
            return None
        frame = Path(state.get("frame") or "")
        if not frame.is_file() or now - frame.stat().st_mtime > max_age:
            return None
    except (OSError, ValueError, TypeError):
        return None
    return frame


def latest_offered_code(
    *,
    max_age: float = 6.0,
    collection: Path = AUTO_PLAYER_COLLECTION,
) -> str | None:
    """Reuse the most recent audited discard while its response is visible."""
    try:
        decisions = sorted(
            collection.glob("*-discard-decision.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
    except OSError:
        return None
    if not decisions:
        return None
    try:
        if time.time() - decisions[0].stat().st_mtime > max_age:
            return None
        code = read_json(decisions[0]).get("code")
    except (OSError, ValueError):
        return None
    if not isinstance(code, str) or len(code) not in (2, 3):
        return None
    return code


def infer_response_offered_code(
    memory: dict[str, Any],
    state: dict[str, Any],
) -> str | None:
    """Infer one new discard from the prior stable public-count snapshot."""
    previous = memory.get("current_public_counts") or {}
    if not previous:
        return None
    perception = state.get("perception") or {}
    signals = perception.get("strategy_signals") or {}
    current = signals.get("visible_public_counts") or {}
    increases = []
    for code, raw_count in current.items():
        if not isinstance(code, str) or code == "?":
            continue
        try:
            count = int(raw_count)
            old_count = int(previous.get(code, 0))
        except (TypeError, ValueError):
            continue
        if count - old_count == 1:
            increases.append(code)
    return increases[0] if len(increases) == 1 else None


def archive_history_frames(
    state: dict[str, Any],
    *,
    history_dir: Path,
    sequence: int | str,
) -> dict[str, Any]:
    """Make an actionable history record self-contained for later review."""
    archived = copy.deepcopy(state)
    frames = (archived.get("input") or {}).get("frames") or {}
    target_dir = history_dir / "frames" / str(sequence)
    saved = {}
    for device, raw_path in frames.items():
        source = Path(raw_path)
        destination = target_dir / f"{device}.png"
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        except OSError:
            continue
        saved[device] = str(destination)
    if saved:
        archived["input"]["frames"] = saved
        archived["input"]["archived_frame_count"] = len(saved)
    return archived


def lightweight_state(
    live_state: dict[str, Any],
    *,
    target: str,
    status: str,
    reason: str,
) -> dict[str, Any]:
    device = live_state.get("devices", {}).get(target, {})
    return {
        "schema": "mayou.validation-state.v1",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "target_device": target,
        "input": {
            "controller_epoch": live_state.get("controller_epoch"),
            "controller_sequence": live_state.get("sequence"),
            "controller_event_id": live_state.get("event_id"),
            "target_action_event_id": device.get(
                "action_event_id", live_state.get("event_id"),
            ),
            "target_frame_id": (
                device.get("stream_frame_id")
                or live_state.get("target_frame_id")
                or live_state.get("sequence")
            ),
            "frame": device.get("frame"),
        },
        "perception": None,
        "multiview": None,
        "decision": {"status": status, "action": None, "reason": reason},
        "latency_ms": {
            "perception": 0.0,
            "fusion": 0.0,
            "strategy": 0.0,
            "total": 0.0,
        },
    }


def idle_heartbeat_state(
    live_state: dict[str, Any],
    *,
    target: str,
    target_frame_id: str | int | None,
    ledger_snapshot: dict[str, Any],
    execution_state_path: Path,
) -> dict[str, Any]:
    """Publish liveness without reusing an actionable stale decision.

    A controller cycle can spend longer than the formal 35-second watchdog
    threshold analyzing another device.  During that interval the target frame
    does not change, so rerunning perception would only duplicate work.  This
    heartbeat explicitly withdraws the prior recommendation until a new target
    frame arrives; a genuinely blocked bridge still cannot emit the heartbeat
    and remains detectable by the supervisor.
    """
    device = (live_state.get("devices") or {}).get(target, {})
    state = lightweight_state(
        live_state,
        target=target,
        status="unavailable",
        reason="waiting for a new target controller frame",
    )
    state["input"]["target_frame_id"] = target_frame_id
    state["bridge"] = {
        "schema": "mayou.validation-bridge.v1",
        "controller_epoch": live_state.get("controller_epoch"),
        "controller_sequence": live_state.get("sequence"),
        "decision_sequence": None,
        "controller_event_id": live_state.get("event_id"),
        "target_action_event_id": device.get(
            "action_event_id", live_state.get("event_id"),
        ),
        "target_urgency": device.get("urgency", "unavailable"),
        "target_active_actions": sorted(
            label
            for label, visible in (device.get("actions") or {}).items()
            if visible
        ),
        "read_only": True,
        "idle_heartbeat": True,
    }
    state["provenance"] = {
        "mode": "production_single_view",
        "target_device": target,
        "strategy_input_devices": [target],
        "audit_only_devices": [
            device_name for device_name in DEVICE_ORDER
            if device_name != target
        ],
        "strategy_eligible": False,
    }
    state["account_context"] = account_context(target)
    state["ledger"] = copy.deepcopy(ledger_snapshot)
    state["execution"] = read_execution_context(
        execution_state_path,
        state,
        target=target,
    )
    attach_snapshot_contract(state)
    return state


def enforce_decision_quality_gate(
    state: dict[str, Any],
    *,
    ledger_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Prevent contradictory or audit-only perception from becoming advice."""
    decision = state.get("decision") or {}
    if decision.get("status") != "recommendation":
        return state
    guarded_actions = {
        "chi",
        "choose_bi_option",
        "choose_chi_option",
        "discard",
        "peng",
    }
    if decision.get("action") not in guarded_actions:
        return state

    perception = state.get("perception") or {}
    ledger_health = (ledger_snapshot or {}).get("health") or {}
    ledger_is_authoritative = bool(
        ledger_snapshot
        and ledger_snapshot.get("phase") == "active"
        and ledger_health.get("strategy_safe")
    )
    uses_ledger_response_hand = bool(
        ledger_is_authoritative
        and decision.get("response_hand_source") == "round_ledger"
        and decision.get("action") in {"chi", "peng"}
        and Counter(decision.get("hand_codes") or [])
        == Counter(
            ((ledger_snapshot or {}).get("self_hand") or {}).get("codes") or [],
        )
    )
    if uses_ledger_response_hand:
        visible_counts = Counter(
            ((ledger_snapshot or {}).get("self_hand") or {}).get("codes") or [],
        )
    else:
        visible_counts = Counter(
            tile.get("code")
            for tile in (perception.get("hand") or {}).get("tiles", [])
            if tile.get("code") not in {None, "?"}
        )
    if ledger_is_authoritative:
        visible_counts.update(
            (ledger_snapshot or {}).get("public_counts") or {},
        )
    else:
        visible_counts.update(
            (perception.get("strategy_signals") or {}).get(
                "visible_public_counts", {}
            )
        )
    conflicts = {
        code: count
        for code, count in sorted(visible_counts.items())
        if count > 4
    }
    if conflicts:
        conflict_summary = ", ".join(
            f"{code}={count}" for code, count in conflicts.items()
        )
        state["decision"] = {
            "status": "needs_review",
            "action": None,
            "reason": (
                "visible tile count exceeds four copies: "
                + conflict_summary
            ),
            "audit_candidate": {
                "action": decision.get("action"),
                "code": decision.get("code"),
                "point": copy.deepcopy(decision.get("point")),
                "confidence": decision.get("confidence"),
                "decision_mode": decision.get("decision_mode"),
                "selected_tile_evidence": copy.deepcopy(
                    decision.get("selected_tile_evidence") or {},
                ),
                "hand_codes": copy.deepcopy(decision.get("hand_codes") or []),
                "hand_quality": copy.deepcopy(
                    decision.get("hand_quality") or {},
                ),
                "ranked_options": copy.deepcopy(
                    decision.get("ranked_options") or [],
                ),
                "visible_tile_conflicts": conflicts,
                "public_count_source": (
                    "round_ledger"
                    if ledger_is_authoritative
                    else "current_frame"
                ),
            },
        }
        return state

    if decision.get("action") != "discard":
        return state
    quality = decision.get("hand_quality") or {}
    if (
        decision.get("strategy_ready") is True
        and quality.get("strategy_ready") is True
    ):
        return state
    state["decision"] = {
        "status": "needs_review",
        "action": None,
        "reason": "hand recognition did not pass the strategy quality gate",
        "audit_candidate": {
            "action": "discard",
            "code": decision.get("code"),
            "point": copy.deepcopy(decision.get("point")),
            "confidence": decision.get("confidence"),
            "decision_mode": decision.get("decision_mode"),
            "selected_tile_evidence": copy.deepcopy(
                decision.get("selected_tile_evidence") or {},
            ),
            "strategy_ready": decision.get("strategy_ready"),
            "hand_codes": copy.deepcopy(decision.get("hand_codes") or []),
            "hand_quality": quality,
            "ranked_options": copy.deepcopy(
                decision.get("ranked_options") or [],
            ),
            "strategy": copy.deepcopy(decision.get("strategy") or {}),
        },
    }
    return state


def confirm_repeated_degraded_discard(
    state: dict[str, Any],
    memory: dict[str, Any] | None,
    *,
    controller_sequence: int | str | None,
    controller_event_id: int | None,
    ledger_snapshot: dict[str, Any] | None,
    target_action_event_id: int | None = None,
) -> bool:
    """Promote only a complete degraded hand repeated in one action event."""
    if memory is None:
        return False
    decision = state.get("decision") or {}
    candidate = decision.get("audit_candidate") or {}
    quality = candidate.get("hand_quality") or {}
    ledger_health = (ledger_snapshot or {}).get("health") or {}
    ledger_safe = bool(
        ledger_snapshot
        and ledger_snapshot.get("phase") == "active"
        and ledger_health.get("strategy_safe")
    )
    mode = candidate.get("decision_mode")
    hand_codes = candidate.get("hand_codes") or []
    point = candidate.get("point")
    selected_evidence = candidate.get("selected_tile_evidence") or {}
    minimum = float(quality.get("min_confidence", 0.0))
    selected_confidence = float(candidate.get("confidence", 0.0))
    below_global_discard_floor = (
        selected_confidence < CONFIRMED_DEGRADED_MIN_DISCARD_CONFIDENCE
    )
    ledger_hand = (ledger_snapshot or {}).get("self_hand") or {}
    exact_ledger_hand = bool(
        ledger_hand.get("confirmed") is True
        and Counter(str(code) for code in hand_codes)
        == Counter(str(code) for code in ledger_hand.get("codes") or [])
    )
    evidence_point = selected_evidence.get("point")
    selected_tile_temporally_eligible = bool(
        below_global_discard_floor
        and selected_confidence >= CONFIRMED_SELECTED_TILE_MIN_CONFIDENCE
        and exact_ledger_hand
        and isinstance(target_action_event_id, int)
        and selected_evidence.get("position_key")
        and selected_evidence.get("code") == candidate.get("code")
        and selected_evidence.get("best_code") == candidate.get("code")
        and selected_evidence.get("ambiguous") is False
        and float(selected_evidence.get("confidence", 0.0))
        >= CONFIRMED_SELECTED_TILE_MIN_CONFIDENCE
        and float(selected_evidence.get("margin", 0.0))
        >= CONFIRMED_SELECTED_TILE_MIN_MARGIN
        and isinstance(evidence_point, (list, tuple))
        and tuple(evidence_point) == tuple(point or ())
    )
    required_hits = (
        CONFIRMED_SELECTED_TILE_HITS
        if selected_tile_temporally_eligible
        else CONFIRMED_DEGRADED_LOW_CONFIDENCE_HITS
        if minimum < CONFIRMED_DEGRADED_LOW_CONFIDENCE_CUTOFF
        else CONFIRMED_DEGRADED_HITS
    )
    valid = bool(
        decision.get("status") == "needs_review"
        and candidate.get("action") == "discard"
        and mode in {"degraded_complete_hand", "degraded_quad_turn"}
        and candidate.get("code")
        and isinstance(point, (list, tuple))
        and len(point) == 2
        and hand_codes
        and int(quality.get("visible_total", 0)) in {15, 16}
        and int(quality.get("unknown_count", 1)) == 0
        and minimum >= CONFIRMED_DEGRADED_MIN_HAND_CONFIDENCE
        and (
            selected_confidence
            >= CONFIRMED_DEGRADED_MIN_DISCARD_CONFIDENCE
            or selected_tile_temporally_eligible
        )
        and isinstance(controller_event_id, int)
        and ledger_safe
    )
    event_identity = (controller_event_id, target_action_event_id)
    if memory.get("event_identity") != event_identity:
        memory.clear()
        if isinstance(controller_event_id, int):
            memory.update({
                "controller_event_id": controller_event_id,
                "target_action_event_id": target_action_event_id,
                "event_identity": event_identity,
            })
    if not valid:
        if memory.get("controller_event_id") == controller_event_id:
            memory["misses"] = int(memory.get("misses", 0)) + 1
            if memory["misses"] > 3:
                memory.clear()
        return False
    signature = (
        controller_event_id,
        target_action_event_id,
        candidate.get("code"),
        tuple(int(value) for value in point),
        selected_evidence.get("position_key"),
        tuple(sorted(str(code) for code in hand_codes)),
        int(quality.get("visible_total", 0)),
    )
    if memory.get("last_sequence") == controller_sequence:
        return False
    hits = (
        int(memory.get("hits", 0)) + 1
        if memory.get("signature") == signature else 1
    )
    memory.update({
        "controller_event_id": controller_event_id,
        "target_action_event_id": target_action_event_id,
        "event_identity": event_identity,
        "signature": signature,
        "hits": hits,
        "misses": 0,
        "last_sequence": controller_sequence,
    })
    candidate["confirmation_hits"] = hits
    candidate["confirmation_hits_required"] = required_hits
    if hits < required_hits:
        state["decision"]["reason"] = (
            "complete degraded hand is awaiting repeated-frame confirmation "
            f"({hits}/{required_hits})"
        )
        return False

    promoted_quality = copy.deepcopy(quality)
    promoted_quality.update({
        "strategy_ready": True,
        "strict_strategy_ready": False,
        "confirmed_degraded": True,
        "confirmation_hits": hits,
        "confirmation_hits_required": required_hits,
    })
    state["decision"] = {
        "status": "recommendation",
        "action": "discard",
        "point": copy.deepcopy(point),
        "code": candidate.get("code"),
        "confidence": candidate.get("confidence"),
        "strategy_ready": True,
        "decision_mode": "confirmed_degraded_complete_hand",
        "hand_codes": copy.deepcopy(hand_codes),
        "hand_quality": promoted_quality,
        "ranked_options": copy.deepcopy(
            candidate.get("ranked_options") or [],
        ),
        "strategy": copy.deepcopy(candidate.get("strategy") or {}),
        "reason": (
            "complete degraded hand repeated in the same discard event; "
            "ledger and tile conservation gates remain active"
        ),
        "degraded_confirmation": {
            "hits": hits,
            "required": required_hits,
            "controller_event_id": controller_event_id,
            "target_action_event_id": target_action_event_id,
            "minimum_confidence": minimum,
            "selected_tile_temporal_proof": (
                copy.deepcopy(selected_evidence)
                if selected_tile_temporally_eligible else None
            ),
            "ledger_hand_exact": exact_ledger_hand,
        },
    }
    return True


def enforce_ledger_strategy_gate(
    state: dict[str, Any],
    ledger: dict[str, Any],
) -> dict[str, Any]:
    """Require one coherent ledger revision for every strategic action."""
    decision = state.get("decision") or {}
    strategic_actions = {
        "chi",
        "choose_bi_option",
        "choose_chi_option",
        "discard",
        "peng",
    }
    action = decision.get("action")
    if action not in strategic_actions:
        return state

    health = ledger.get("health") or {}
    hand = ledger.get("self_hand") or {}
    reasons = list(health.get("reasons") or [])
    hand_matches = True
    if action == "discard":
        decision_codes = Counter(decision.get("hand_codes") or [])
        ledger_codes = Counter(hand.get("codes") or [])
        hand_matches = bool(decision_codes and decision_codes == ledger_codes)
        if not hand_matches:
            reasons.append("current hand has not reached ledger confirmation")
    elif action in {"chi", "peng"}:
        decision_codes = Counter(decision.get("hand_codes") or [])
        ledger_codes = Counter(hand.get("codes") or [])
        hand_matches = bool(decision_codes and decision_codes == ledger_codes)
        if not hand_matches:
            reasons.append("response hand does not match the verified ledger")
    strategy_safe = bool(
        health.get("strategy_safe")
        and hand.get("confirmed")
        and hand_matches
    )
    if not strategy_safe:
        state["decision"] = {
            "status": "needs_review",
            "action": None,
            "reason": "; ".join(reasons) or "round ledger is reconciling",
            "audit_candidate": copy.deepcopy(decision),
            "ledger_revision": ledger.get("revision"),
        }
        return state
    decision["ledger_revision"] = ledger.get("revision")
    decision["ledger_public_counts"] = copy.deepcopy(
        ledger.get("public_counts") or {},
    )
    decision["ledger_remaining_counts"] = copy.deepcopy(
        ledger.get("remaining_counts") or {},
    )
    decision["counter_mode"] = health.get("counter_mode")
    return state


def promote_pass_only_recovery(state: dict[str, Any]) -> bool:
    """Convert one blocked non-winning claim into a guarded pass action."""
    decision = state.get("decision") or {}
    if (
        decision.get("status") != "needs_review"
        or decision.get("reason")
        != "response hand does not match the verified ledger"
    ):
        return False

    candidate = decision.get("audit_candidate") or {}
    bridge = state.get("bridge") or {}
    input_state = state.get("input") or {}
    perception_actions = (state.get("perception") or {}).get("actions") or {}
    active_actions = set(bridge.get("target_active_actions") or [])
    capture = bridge.get("target_capture_health") or {}
    ledger = state.get("ledger") or {}
    ledger_health = ledger.get("health") or {}
    ledger_hand = ledger.get("self_hand") or {}
    execution = state.get("execution") or {}
    provenance = state.get("provenance") or {}
    room_context = state.get("room_context") or {}
    account = state.get("account_context") or {}
    snapshot = state.get("snapshot") or {}
    action_event_id = (
        bridge.get("target_action_event_id")
        if bridge.get("target_action_event_id") is not None
        else input_state.get("target_action_event_id")
    )
    controller_event_id = (
        bridge.get("controller_event_id")
        if bridge.get("controller_event_id") is not None
        else input_state.get("controller_event_id")
    )
    offered_code = input_state.get("offered_code")
    blocked_action = candidate.get("action")
    blocked_button = (
        f"{blocked_action}_button"
        if blocked_action in {"chi", "peng"}
        else None
    )
    prior_execution_stage = execution.get("stage")
    prior_execution_event = execution.get("controller_action_event_id")

    checks = {
        "blocked_claim_is_non_winning": (
            candidate.get("status") == "recommendation"
            and blocked_action in {"chi", "peng"}
        ),
        "blocked_claim_is_current": (
            blocked_button in active_actions
            and perception_actions.get(blocked_button) is True
            and isinstance(candidate.get("code"), str)
            and candidate.get("code") == offered_code
        ),
        "response_window": bridge.get("target_urgency") == "response",
        "pass_visible": (
            "pass_button" in active_actions
            and perception_actions.get("pass_button") is True
        ),
        "hu_absent": (
            "hu_button" not in active_actions
            and not perception_actions.get("hu_button")
        ),
        "event_identity_present": all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in (controller_event_id, action_event_id)
        ),
        "production_source": (
            bridge.get("target_frame_source") == "persistent_h264_pyav"
            and capture.get("backend") == "persistent_h264_pyav"
            and capture.get("available") is True
            and capture.get("stale") is False
            and capture.get("fallback_active") is False
            and capture.get("thread_alive") is True
            and isinstance(capture.get("effective_fps_10s"), (int, float))
            and capture.get("effective_fps_10s") >= 4.0
            and isinstance(capture.get("frame_age_seconds"), (int, float))
            and capture.get("frame_age_seconds") <= 1.0
            and isinstance(capture.get("p95_gap_ms"), (int, float))
            and capture.get("p95_gap_ms") <= 1000.0
        ),
        "single_view_identity": (
            state.get("target_device") == "V1-5"
            and provenance.get("mode") == "production_single_view"
            and provenance.get("strategy_eligible") is True
            and provenance.get("strategy_input_devices") == ["V1-5"]
            and account.get("identity_verified") is True
            and account.get("target_device") == "V1-5"
            and account.get("role") == "strategy"
        ),
        "ledger_verified": (
            ledger_health.get("status") == "verified"
            and ledger_health.get("strategy_safe") is True
            and not ledger_health.get("reasons")
            and ledger_hand.get("confirmed") is True
            and bool(ledger.get("round_id"))
            and isinstance(ledger.get("revision"), int)
        ),
        "room_monitoring": room_context.get("stage") == "monitoring",
        "snapshot_coherent": snapshot.get("coherent") is True,
        "no_pending_execution": (
            prior_execution_stage in {
                None, "idle", "completed", "ledger_committed",
            }
            and prior_execution_event != action_event_id
        ),
    }
    failed_checks = [name for name, passed in checks.items() if not passed]
    decision["pass_only_recovery_eligible"] = not failed_checks
    decision["pass_only_recovery_checks"] = checks
    if failed_checks:
        decision["pass_only_recovery_rejections"] = failed_checks
        return False

    state["decision"] = {
        "status": "recommendation",
        "action": "pass",
        "code": candidate.get("code"),
        "reason": (
            "guarded pass: a non-winning claim was blocked solely because "
            "the response hand did not match the verified ledger"
        ),
        "decision_mode": "guarded_pass_only_recovery",
        "pass_only_recovery_eligible": True,
        "pass_only_recovery_checks": checks,
        "blocked_claim": {
            "action": candidate.get("action"),
            "code": candidate.get("code"),
            "reason": decision.get("reason"),
        },
        "ledger_revision": ledger.get("revision"),
        "ledger_round_id": ledger.get("round_id"),
        "controller_event_id": controller_event_id,
        "controller_action_event_id": action_event_id,
    }
    return True


def apply_confirmed_claims_for_event(
    ledger: RoundLedger,
    known_self_claims: dict[str, dict[str, Any]],
    state: dict[str, Any],
) -> int:
    """Apply only accepted claims bound to the current controller event."""
    current_event = (
        (state.get("bridge") or {}).get("controller_event_id")
        or (state.get("input") or {}).get("controller_event_id")
    )
    if not isinstance(current_event, int):
        return 0
    applied = 0
    ordered = sorted(
        known_self_claims.items(),
        key=lambda item: (
            int(item[0]) if str(item[0]).isdigit() else 1_000_000,
            str(item[0]),
        ),
    )
    for claim_index, claim in ordered:
        if claim.get("confirmed_event_id") != current_event:
            continue
        claim_key = f"{claim_index}:{current_event}"
        if ledger.apply_confirmed_claim(
            claim,
            source_key=f"controller-event:{current_event}",
            claim_key=claim_key,
        ):
            applied += 1
    return applied


def _observed_discard(receipt: dict, state: dict) -> bool:
    """A closing action bar alone cannot prove which tile was played."""
    captured = (state.get("bridge") or {}).get("frame_captured_at_epoch")
    if not isinstance(captured, (float, int)) or not (
        0 < captured - receipt.get("executed_at_epoch", 0) <= 8
    ):
        return False
    perception = state.get("perception") or {}
    hand = perception.get("hand") or {}
    tiles = hand.get("tiles") or []
    code = receipt.get("code")
    before = Counter(receipt.get("hand_codes") or [])
    if before[code] < 1:
        return False
    if (
        tiles and not hand.get("temporal_carried")
        and not hand.get("count_is_lower_bound")
        and not hand.get("unknown_count")
        and all(t.get("confidence", 0) >= MIN_STRATEGY_TILE_CONFIDENCE
                and not t.get("ambiguous") for t in tiles)
        and Counter(t.get("code") for t in tiles) == before - Counter([code])
    ):
        return True
    count = receipt.get("own_discard_count_before")
    pile = (perception.get("discard_piles") or {}).get("self") or {}
    return isinstance(count, int) and sum(
        t.get("code") == code and t.get("confidence", 0) >= MIN_STRATEGY_TILE_CONFIDENCE
        for t in pile.get("tiles", [])
    ) > count


def apply_confirmed_discard_receipts(
    ledger: RoundLedger,
    receipt_dir: Path,
    state: dict[str, Any],
) -> int:
    """Apply queued discards only after their action window has closed."""
    current_event = (
        (state.get("bridge") or {}).get("controller_event_id")
        or (state.get("input") or {}).get("controller_event_id")
    )
    current_action_event = (
        (state.get("bridge") or {}).get("target_action_event_id")
        if (state.get("bridge") or {}).get("target_action_event_id") is not None
        else (state.get("input") or {}).get("target_action_event_id")
    )
    active_actions = set(
        (state.get("bridge") or {}).get("target_active_actions") or []
    )
    ledger_state = ledger.snapshot()
    round_id = ledger_state.get("round_id")
    if (
        not isinstance(current_event, int)
        or not isinstance(round_id, str)
        or not receipt_dir.is_dir()
    ):
        return 0
    applied = 0
    for path in sorted(receipt_dir.glob("*.json")):
        try:
            receipt = read_json(path)
        except (OSError, ValueError, TypeError):
            continue
        event_id = receipt.get("controller_event_id")
        if (
            receipt.get("schema") != "mayou.execution-receipt.v2"
            or receipt.get("target_device") != ledger.target
            or (
                receipt.get("controller_epoch") not in (None, "legacy")
                and receipt.get("controller_epoch") != (state.get("bridge") or {}).get("controller_epoch")
            )
            or receipt.get("action") != "discard"
            or receipt.get("ledger_round_id") != round_id
            or not isinstance(event_id, int)
            or not isinstance(
                receipt.get("controller_action_event_id"), int,
            )
            or not isinstance(current_action_event, int)
            or current_event <= event_id
            or current_action_event
            == receipt.get("controller_action_event_id")
            or "discard_guide" in active_actions
        ):
            continue
        code = receipt.get("code")
        if not isinstance(code, str):
            continue
        observed = receipt.get("require_observation")
        if observed and not _observed_discard(receipt, state):
            continue
        if ledger.apply_confirmed_discard(
            code,
            source_key=(
                f"discard-receipt:{event_id}:action:"
                f"{receipt['controller_action_event_id']}"
            ),
            discard_key=path.stem,
            controller_event_id=event_id,
            evidence=(
                "execution_receipt_visible_tile_change" if observed else
                "execution_receipt_action_window_closed"
            ),
            public_count_before=receipt.get("public_count_before"),
        ):
            applied += 1
    return applied


def reconcile_conservation_proven_discard(
    ledger: RoundLedger,
    state: dict[str, Any],
) -> bool:
    """Recover one stale ledger tile from repeated complete single-view data."""
    decision = state.get("decision") or {}
    perception = state.get("perception") or {}
    actions = perception.get("actions") or {}
    if (
        decision.get("status") != "recommendation"
        or decision.get("action") != "discard"
        or not actions.get("discard_guide")
    ):
        return False
    quality = decision.get("hand_quality") or {}
    confirmation = decision.get("degraded_confirmation") or {}
    if (
        quality.get("unknown_count") != 0
        or int(confirmation.get("hits", 0))
        < int(confirmation.get("required", CONFIRMED_DEGRADED_HITS))
    ):
        return False
    hand = perception.get("hand") or {}
    tiles = [
        tile for tile in hand.get("tiles", [])
        if tile.get("code") and tile.get("code") != "?"
    ]
    observed = Counter(str(tile["code"]) for tile in tiles)
    if (
        not observed
        or int(hand.get("count", len(tiles))) != len(tiles)
        or int(hand.get("recognized_count", len(tiles))) != len(tiles)
        or int(hand.get("unknown_count", 0)) != 0
        or bool(hand.get("count_is_lower_bound"))
        or bool(hand.get("temporal_carried"))
    ):
        return False
    ledger_state = ledger.snapshot()
    expected = Counter(
        (ledger_state.get("self_hand") or {}).get("codes") or [],
    )
    if (
        sum(expected.values()) != sum(observed.values()) + 1
        or any(observed[code] > expected[code] for code in observed)
    ):
        return False
    difference = expected - observed
    if sum(difference.values()) != 1:
        return False
    code = next(iter(difference))
    public_count = int(
        (ledger_state.get("public_counts") or {}).get(code, 0),
    )
    rejected_count = int(
        (ledger_state.get("rejected_public_counts") or {}).get(code, 0),
    )
    before_capacity = DECK_COUNT_PER_KIND - expected[code]
    after_capacity = before_capacity + 1
    if not (
        rejected_count > before_capacity
        and rejected_count <= after_capacity
        and rejected_count >= public_count
    ):
        return False
    event_id = (
        (state.get("bridge") or {}).get("controller_event_id")
        or (state.get("input") or {}).get("controller_event_id")
    )
    discard_key = (
        f"conservation:{ledger_state.get('round_id')}:{event_id}:{code}"
    )
    return ledger.apply_confirmed_discard(
        code,
        source_key=f"conservation-event:{event_id}",
        discard_key=discard_key,
        controller_event_id=event_id if isinstance(event_id, int) else None,
        evidence="repeated_complete_subset_and_public_conservation",
    )


def reconcile_conservation_proven_hand(
    ledger: RoundLedger,
    state: dict[str, Any],
    memory: dict[str, Any],
    *,
    controller_sequence: int | str | None,
) -> bool:
    """Replace one stale ledger identity proven impossible by a four-tile meld."""
    perception = state.get("perception") or {}
    actions = perception.get("actions") or {}
    decision = state.get("decision") or {}
    candidate = decision.get("audit_candidate") or {}
    if (
        not actions.get("discard_guide")
        or decision.get("status") != "needs_review"
        or candidate.get("action") != "discard"
    ):
        memory.clear()
        return False

    hand = perception.get("hand") or {}
    tiles = [
        tile for tile in hand.get("tiles", [])
        if tile.get("code") and tile.get("code") != "?"
    ]
    if (
        not tiles
        or int(hand.get("count", len(tiles))) != len(tiles)
        or int(hand.get("recognized_count", len(tiles))) != len(tiles)
        or int(hand.get("unknown_count", 0)) != 0
        or bool(hand.get("count_is_lower_bound"))
        or bool(hand.get("temporal_carried"))
    ):
        memory.clear()
        return False

    ledger_state = ledger.snapshot()
    ledger_hand = ledger_state.get("self_hand") or {}
    expected = Counter(ledger_hand.get("codes") or [])
    observed = Counter(str(tile["code"]) for tile in tiles)
    removed = expected - observed
    added = observed - expected
    if (
        ledger_state.get("phase") != "active"
        or not ledger_hand.get("confirmed")
        or not (ledger_state.get("health") or {}).get("strategy_safe")
        or sum(expected.values()) != sum(observed.values())
        or sum(removed.values()) != 1
        or sum(added.values()) != 1
    ):
        memory.clear()
        return False
    stale_code = next(iter(removed))
    replacement_code = next(iter(added))

    proven_public_count = 0
    for column in (
        (perception.get("meld_pile_layouts") or {})
        .get("self", {})
        .get("columns", [])
    ):
        visible = [
            tile for tile in column.get("visible_tiles", [])
            if (
                tile.get("code") == stale_code
                and float(tile.get("confidence", 0.0)) >= 0.75
            )
        ]
        if (
            int(column.get("visible_slots", 0)) >= DECK_COUNT_PER_KIND
            and int(column.get("face_count", 0)) >= DECK_COUNT_PER_KIND
            and len(visible) >= DECK_COUNT_PER_KIND
        ):
            proven_public_count = DECK_COUNT_PER_KIND
            break
    if (
        not proven_public_count
        or expected[stale_code] + proven_public_count
        <= DECK_COUNT_PER_KIND
    ):
        memory.clear()
        return False

    replacement_confidences = [
        float(tile.get("confidence", 0.0))
        for tile in tiles
        if tile.get("code") == replacement_code
    ]
    replacement_confidence = max(replacement_confidences, default=0.0)
    if replacement_confidence < 0.50:
        memory.clear()
        return False
    best_by_code: dict[str, float] = {}
    for tile in tiles:
        code = str(tile["code"])
        best_by_code[code] = max(
            best_by_code.get(code, 0.0),
            float(tile.get("confidence", 0.0)),
        )
    unsupported_other = any(
        str(tile["code"]) != replacement_code
        and float(tile.get("confidence", 0.0))
        < MIN_STRATEGY_TILE_CONFIDENCE
        and best_by_code[str(tile["code"])]
        < MIN_STRATEGY_TILE_CONFIDENCE
        for tile in tiles
    )
    point = candidate.get("point")
    candidate_code = candidate.get("code")
    if (
        unsupported_other
        or candidate_code in {stale_code, replacement_code}
        or candidate_code not in observed
        or float(candidate.get("confidence", 0.0))
        < MIN_STRATEGY_TILE_CONFIDENCE
        or not isinstance(point, (list, tuple))
        or len(point) != 2
    ):
        memory.clear()
        return False

    event_id = (
        (state.get("bridge") or {}).get("controller_event_id")
        or (state.get("input") or {}).get("controller_event_id")
    )
    if not isinstance(event_id, int):
        memory.clear()
        return False
    signature = (
        ledger_state.get("round_id"),
        event_id,
        stale_code,
        replacement_code,
        tuple(sorted(observed.elements())),
    )
    if memory.get("last_sequence") == controller_sequence:
        return False
    hits = (
        int(memory.get("hits", 0)) + 1
        if memory.get("signature") == signature else 1
    )
    memory.update({
        "signature": signature,
        "hits": hits,
        "last_sequence": controller_sequence,
    })
    if hits < CONFIRMED_DEGRADED_HITS:
        state["decision"]["reason"] = (
            "public conservation hand repair is awaiting repeated-frame "
            f"confirmation ({hits}/{CONFIRMED_DEGRADED_HITS})"
        )
        return False

    reconciliation_key = (
        f"{ledger_state.get('round_id')}:{event_id}:"
        f"{stale_code}>{replacement_code}"
    )
    return ledger.apply_conservation_hand_replacement(
        stale_code,
        replacement_code,
        source_key=f"public-conservation-event:{event_id}",
        reconciliation_key=reconciliation_key,
        controller_event_id=event_id,
        replacement_confidence=replacement_confidence,
        proven_public_count=proven_public_count,
    )


def promote_conservation_reconciled_discard(
    state: dict[str, Any],
    ledger: dict[str, Any],
) -> bool:
    """Promote the safe audit discard after a conservation hand repair."""
    event_id = (
        (state.get("bridge") or {}).get("controller_event_id")
        or (state.get("input") or {}).get("controller_event_id")
    )
    repair = next(
        (
            event for event in reversed(ledger.get("events") or [])
            if event.get("type") == "self_hand_conservation_reconciled"
            and event.get("controller_event_id") == event_id
        ),
        None,
    )
    decision = state.get("decision") or {}
    candidate = decision.get("audit_candidate") or {}
    code = candidate.get("code")
    point = candidate.get("point")
    hand_codes = candidate.get("hand_codes") or []
    ledger_codes = (ledger.get("self_hand") or {}).get("codes") or []
    if (
        repair is None
        or candidate.get("action") != "discard"
        or code in {
            repair.get("stale_code"),
            repair.get("replacement_code"),
        }
        or code not in ledger_codes
        or float(candidate.get("confidence", 0.0))
        < MIN_STRATEGY_TILE_CONFIDENCE
        or Counter(hand_codes) != Counter(ledger_codes)
        or not isinstance(point, (list, tuple))
        or len(point) != 2
    ):
        return False
    quality = copy.deepcopy(candidate.get("hand_quality") or {})
    quality.update({
        "strategy_ready": True,
        "strict_strategy_ready": False,
        "public_conservation_reconciled": True,
    })
    state["decision"] = {
        "status": "recommendation",
        "action": "discard",
        "point": copy.deepcopy(point),
        "code": code,
        "confidence": candidate.get("confidence"),
        "strategy_ready": True,
        "decision_mode": "public_conservation_reconciled",
        "hand_codes": copy.deepcopy(hand_codes),
        "hand_quality": quality,
        "ranked_options": copy.deepcopy(
            candidate.get("ranked_options") or [],
        ),
        "strategy": copy.deepcopy(candidate.get("strategy") or {}),
        "conservation_reconciliation": copy.deepcopy(repair),
        "reason": (
            "an explicit four-copy meld proved one ledger tile impossible; "
            "the replacement hand repeated and the selected tile is an "
            "unambiguous high-confidence bottom tile"
        ),
    }
    return True


def _auto_meld_tenpai_unknown_proof(
    state: dict[str, Any],
    hand: dict[str, Any],
    expected_after: Counter,
    observed: Counter,
) -> dict[str, Any] | None:
    """Prove one badge-obscured cross-case tile from an exact post-meld hand."""
    removed = expected_after - observed
    added = observed - expected_after
    if sum(removed.values()) != 1 or sum(added.values()) != 0:
        return None
    missing_code = next(iter(removed))
    observations = list(hand.get("observations") or [])
    unknown = [
        item for item in observations
        if item.get("code") in {None, "?"} or item.get("ambiguous") is True
    ]
    if len(unknown) != 1 or unknown[0].get("row") != "top":
        return None
    unknown_observation = unknown[0]
    unknown_key = unknown_observation.get("position_key")
    candidates = {
        str(item.get("code")): float(item.get("confidence", 0.0))
        for item in unknown_observation.get("candidates") or []
        if item.get("code")
    }
    candidate_confidence = candidates.get(missing_code, 0.0)
    if (
        not isinstance(unknown_key, str)
        or not unknown_key
        or candidate_confidence
        < AUTO_MELD_TING_MIN_CANDIDATE_CONFIDENCE
        or float(unknown_observation.get("margin", 1.0))
        > AUTO_MELD_TING_MAX_AMBIGUOUS_MARGIN
    ):
        return None

    positions = hand.get("positions") or {}
    position_by_key = {
        str(position.get("position_key")): position
        for row in ("top", "bottom")
        for position in positions.get(row) or []
        if position.get("position_key")
    }
    unknown_position = position_by_key.get(unknown_key)
    if not isinstance(unknown_position, dict):
        return None
    unknown_center_x = (
        float(unknown_position.get("x", 0.0))
        + float(unknown_position.get("w", 0.0)) / 2.0
    )
    try:
        missing_tile = parse(missing_code)
    except ValueError:
        return None
    aligned = []
    for item in observations:
        key = item.get("position_key")
        if (
            item is unknown_observation
            or item.get("row") != "top"
            or item.get("ambiguous") is True
            or not item.get("code")
            or float(item.get("confidence", 0.0))
            < AUTO_MELD_TING_MIN_ALIGNED_CONFIDENCE
        ):
            continue
        position = position_by_key.get(str(key))
        if not isinstance(position, dict):
            continue
        center_x = (
            float(position.get("x", 0.0))
            + float(position.get("w", 0.0)) / 2.0
        )
        try:
            tile = parse(str(item["code"]))
        except ValueError:
            continue
        if (
            abs(center_x - unknown_center_x) <= 3.0
            and abs(
                float(position.get("y", 0.0))
                - float(unknown_position.get("y", 0.0))
            ) >= 70.0
            and tile.num == missing_tile.num
            and tile.case != missing_tile.case
        ):
            aligned.append((item, position))
    if len(aligned) != 1:
        return None
    aligned_observation, _aligned_position = aligned[0]
    aligned_code = str(aligned_observation["code"])
    if unknown_observation.get("best_code") != aligned_code:
        return None

    target = state.get("target_device")
    frame_path = (
        ((state.get("input") or {}).get("frames") or {}).get(target)
        if isinstance(target, str) else None
    )
    if not isinstance(frame_path, str) or not frame_path:
        return None
    img = cv2.imread(frame_path)
    x = int(unknown_position.get("x", -1))
    y = int(unknown_position.get("y", -1))
    width = int(unknown_position.get("w", 0))
    height = int(unknown_position.get("h", 0))
    if (
        img is None
        or x < 0 or y < 0 or width <= 0 or height <= 0
        or y + height > img.shape[0] or x + width > img.shape[1]
    ):
        return None
    badge_ratio = hand_reader._tenpai_badge_ratio(
        img[y:y + height, x:x + width],
    )
    if badge_ratio < AUTO_MELD_TING_MIN_BADGE_RATIO:
        return None
    return {
        "mode": "exact_ledger_cross_case_tenpai_unknown",
        "unknown_position_key": unknown_key,
        "missing_code": missing_code,
        "missing_candidate_confidence": round(candidate_confidence, 4),
        "ambiguous_margin": round(
            float(unknown_observation.get("margin", 0.0)), 4,
        ),
        "tenpai_badge_ratio": round(float(badge_ratio), 4),
        "aligned_position_key": aligned_observation.get("position_key"),
        "aligned_code": aligned_code,
        "aligned_confidence": round(
            float(aligned_observation.get("confidence", 0.0)), 4,
        ),
        "shared_rank": missing_tile.num,
        "global_strategy_threshold_unchanged": (
            MIN_STRATEGY_TILE_CONFIDENCE
        ),
        "unknown_tile_clickable": False,
    }


def _round_start_tenpai_unknown_frame_proof(
    state: dict[str, Any],
    hand: dict[str, Any],
) -> dict[str, Any] | None:
    """Identify one top-row cross-case tile hidden by a tenpai badge."""
    observations = list(hand.get("observations") or [])
    unknown = [
        item for item in observations
        if item.get("code") in {None, "?"} or item.get("ambiguous") is True
    ]
    if len(unknown) != 1 or unknown[0].get("row") != "top":
        return None
    unknown_observation = unknown[0]
    unknown_key = unknown_observation.get("position_key")
    if (
        not isinstance(unknown_key, str)
        or not unknown_key
        or float(unknown_observation.get("margin", 1.0))
        > AUTO_MELD_TING_MAX_AMBIGUOUS_MARGIN
    ):
        return None

    positions = hand.get("positions") or {}
    top_positions = list(positions.get("top") or [])
    bottom_positions = list(positions.get("bottom") or [])
    if len(top_positions) + len(bottom_positions) != 15:
        return None
    position_by_key = {
        str(position.get("position_key")): position
        for position in top_positions + bottom_positions
        if position.get("position_key")
    }
    if len(position_by_key) != 15:
        return None
    unknown_position = position_by_key.get(unknown_key)
    if not isinstance(unknown_position, dict):
        return None
    unknown_center_x = (
        float(unknown_position.get("x", 0.0))
        + float(unknown_position.get("w", 0.0)) / 2.0
    )

    aligned = []
    for item in observations:
        key = item.get("position_key")
        if (
            item is unknown_observation
            or item.get("row") != "top"
            or item.get("ambiguous") is True
            or not item.get("code")
            or float(item.get("confidence", 0.0))
            < AUTO_MELD_TING_MIN_ALIGNED_CONFIDENCE
        ):
            continue
        position = position_by_key.get(str(key))
        if not isinstance(position, dict):
            continue
        center_x = (
            float(position.get("x", 0.0))
            + float(position.get("w", 0.0)) / 2.0
        )
        if (
            abs(center_x - unknown_center_x) <= 3.0
            and abs(
                float(position.get("y", 0.0))
                - float(unknown_position.get("y", 0.0))
            ) >= 70.0
        ):
            aligned.append((item, position))
    if len(aligned) != 1:
        return None
    aligned_observation, _aligned_position = aligned[0]
    aligned_code = str(aligned_observation.get("code") or "")
    if unknown_observation.get("best_code") != aligned_code:
        return None
    try:
        aligned_tile = parse(aligned_code)
    except ValueError:
        return None
    inferred_code = (
        ("U" if aligned_tile.case == "L" else "L")
        + str(aligned_tile.num)
    )
    candidates = {
        str(item.get("code")): float(item.get("confidence", 0.0))
        for item in unknown_observation.get("candidates") or []
        if item.get("code")
    }
    candidate_confidence = candidates.get(inferred_code, 0.0)
    aligned_candidate_confidence = candidates.get(aligned_code, 0.0)
    if (
        candidate_confidence
        < AUTO_MELD_TING_MIN_CANDIDATE_CONFIDENCE
        or aligned_candidate_confidence
        < AUTO_MELD_TING_MIN_CANDIDATE_CONFIDENCE
    ):
        return None

    target = state.get("target_device")
    frame_path = (
        ((state.get("input") or {}).get("frames") or {}).get(target)
        if isinstance(target, str) else None
    )
    if not isinstance(frame_path, str) or not frame_path:
        return None
    img = cv2.imread(frame_path)
    x = int(unknown_position.get("x", -1))
    y = int(unknown_position.get("y", -1))
    width = int(unknown_position.get("w", 0))
    height = int(unknown_position.get("h", 0))
    if (
        img is None
        or x < 0 or y < 0 or width <= 0 or height <= 0
        or y + height > img.shape[0] or x + width > img.shape[1]
    ):
        return None
    badge_ratio = hand_reader._tenpai_badge_ratio(
        img[y:y + height, x:x + width],
    )
    if badge_ratio < AUTO_MELD_TING_MIN_BADGE_RATIO:
        return None
    return {
        "mode": "round_start_cross_case_tenpai_unknown",
        "unknown_position_key": unknown_key,
        "inferred_code": inferred_code,
        "inferred_candidate_confidence": round(
            candidate_confidence, 4,
        ),
        "ambiguous_margin": round(
            float(unknown_observation.get("margin", 0.0)), 4,
        ),
        "tenpai_badge_ratio": round(float(badge_ratio), 4),
        "aligned_position_key": aligned_observation.get("position_key"),
        "aligned_code": aligned_code,
        "aligned_confidence": round(
            float(aligned_observation.get("confidence", 0.0)), 4,
        ),
        "shared_rank": aligned_tile.num,
        "global_strategy_threshold_unchanged": (
            MIN_STRATEGY_TILE_CONFIDENCE
        ),
        "unknown_tile_clickable": False,
    }


def recover_round_start_tenpai_badge_hand(
    state: dict[str, Any],
    memory: dict[str, Any],
    ledger_snapshot: dict[str, Any],
    *,
    controller_sequence: int | str | None,
) -> bool:
    """Recover one badge-obscured opening tile after strict temporal proof."""
    perception = state.get("perception")
    if not isinstance(perception, dict):
        memory.clear()
        return False
    actions = perception.get("actions") or {}
    if not actions.get("discard_guide"):
        memory.clear()
        return False
    input_state = state.get("input") or {}
    controller_epoch = input_state.get("controller_epoch")
    action_event_id = input_state.get("target_action_event_id")
    identity = (controller_epoch, action_event_id)
    if (
        not isinstance(controller_epoch, str)
        or not controller_epoch
        or not isinstance(action_event_id, int)
        or isinstance(action_event_id, bool)
    ):
        memory.clear()
        return False
    if memory.get("identity") != identity:
        memory.clear()
        memory.update({
            "identity": identity,
            "hits": 0,
            "span_frames": 0,
        })

    continuing_proof = bool(memory.get("proven"))
    ledger_phase = ledger_snapshot.get("phase")
    if ledger_phase not in {"waiting", "settled"}:
        if not (
            continuing_proof
            and ledger_phase == "active"
            and sorted(
                (ledger_snapshot.get("self_hand") or {}).get("codes")
                or []
            ) == sorted(memory.get("recovered_codes") or [])
        ):
            memory.clear()
            return False
    ledger_events = list(ledger_snapshot.get("events") or [])
    boundary_index = max(
        (
            index
            for index, event in enumerate(ledger_events)
            if event.get("type") in {"round_settled", "next_round_armed"}
        ),
        default=-1,
    )
    if any(
        event.get("type") in {
            "self_auto_meld_applied",
            "self_claim_applied",
            "self_discard_applied",
        }
        for event in ledger_events[boundary_index + 1:]
    ):
        memory.clear()
        return False

    decision = state.get("decision") or {}
    hand = perception.get("hand") or {}
    self_layout = (
        (perception.get("meld_pile_layouts") or {}).get("self") or {}
    )
    observations = list(hand.get("observations") or [])
    positions = hand.get("positions") or {}
    ordered_positions = (
        list(positions.get("top") or [])
        + list(positions.get("bottom") or [])
    )
    if (
        decision.get("status") != "needs_review"
        or decision.get("action") is not None
        or int(self_layout.get("column_count", 0)) != 0
        or int(hand.get("count", 0)) != 15
        or int(hand.get("recognized_count", 0)) != 14
        or int(hand.get("unknown_count", 0)) != 1
        or bool(hand.get("count_is_lower_bound"))
        or bool(hand.get("temporal_carried"))
        or len(observations) != 15
        or len(ordered_positions) != 15
    ):
        memory.clear()
        decision.pop("round_start_tenpai_confirmation", None)
        return False
    proof = _round_start_tenpai_unknown_frame_proof(state, hand)
    if proof is None:
        memory.clear()
        decision.pop("round_start_tenpai_confirmation", None)
        return False
    observations_by_key = {
        str(item.get("position_key")): item
        for item in observations
        if item.get("position_key")
    }
    position_keys = tuple(
        str(position.get("position_key"))
        for position in ordered_positions
    )
    if (
        len(observations_by_key) != 15
        or any(not key for key in position_keys)
        or len(set(position_keys)) != 15
    ):
        memory.clear()
        decision.pop("round_start_tenpai_confirmation", None)
        return False
    known_signature = tuple(sorted(
        (
            key,
            str(observation.get("code")),
        )
        for key, observation in observations_by_key.items()
        if key != proof["unknown_position_key"]
    ))
    signature = (
        identity,
        proof["unknown_position_key"],
        proof["inferred_code"],
        proof["aligned_position_key"],
        position_keys,
        known_signature,
    )
    if memory.get("last_sequence") == controller_sequence:
        return False
    hits = (
        int(memory.get("hits", 0)) + 1
        if memory.get("signature") == signature else 1
    )
    span_frames = (
        int(memory.get("span_frames", 0)) + 1
        if memory.get("signature") == signature else 1
    )
    if span_frames > ROUND_START_TING_CONFIRMATION_WINDOW:
        hits = 1
        span_frames = 1
    memory.update({
        "signature": signature,
        "hits": hits,
        "span_frames": span_frames,
        "last_sequence": controller_sequence,
        "proof": copy.deepcopy(proof),
    })
    decision["round_start_tenpai_confirmation"] = {
        "hits": hits,
        "required": ROUND_START_TING_CONFIRMATION_HITS,
        "window_samples": span_frames,
        "proof": copy.deepcopy(proof),
    }
    if hits < ROUND_START_TING_CONFIRMATION_HITS:
        decision["reason"] = (
            "one top-row tile is obscured by a tenpai badge; strict "
            f"cross-case proof is awaiting repeated frames ({hits}/"
            f"{ROUND_START_TING_CONFIRMATION_HITS})"
        )
        return False

    inferred_code = str(proof["inferred_code"])
    unknown_key = str(proof["unknown_position_key"])
    recovered_rows: dict[str, list[dict[str, Any]]] = {
        "top": [],
        "bottom": [],
    }
    recovered_observations = []
    recovered_codes = []
    confidences = []
    for row, row_positions in (
        ("top", list(positions.get("top") or [])),
        ("bottom", list(positions.get("bottom") or [])),
    ):
        for position in row_positions:
            key = str(position.get("position_key"))
            observation = copy.deepcopy(observations_by_key[key])
            if key == unknown_key:
                code = inferred_code
                confidence = MIN_STRATEGY_TILE_CONFIDENCE
                source = "round_start_tenpai_cross_case_inference"
                observation.update({
                    "code": code,
                    "best_code": code,
                    "confidence": confidence,
                    "ambiguous": False,
                    "source": source,
                })
                recognition = position.setdefault("recognition", {})
                recognition.update({
                    "code": code,
                    "best_code": code,
                    "confidence": confidence,
                    "ambiguous": False,
                    "source": source,
                })
            else:
                code = str(observation.get("code") or "")
                confidence = float(observation.get("confidence", 0.0))
                source = observation.get("source")
                try:
                    parse(code)
                except ValueError:
                    memory.clear()
                    return False
                if observation.get("ambiguous") is True:
                    memory.clear()
                    return False
            tile = {
                "code": code,
                "confidence": round(confidence, 4),
                "ambiguous": False,
                "recognition_context": "hand",
                "position_key": key,
            }
            if source:
                tile["source"] = source
            recovered_rows[row].append(tile)
            observation.update({
                "row": row,
                "position_key": key,
                "context": "hand",
            })
            recovered_observations.append(observation)
            recovered_codes.append(code)
            confidences.append(confidence)
    if any(
        count > DECK_COUNT_PER_KIND
        for count in Counter(recovered_codes).values()
    ):
        memory.clear()
        return False
    proof_payload = copy.deepcopy(proof)
    proof_payload.update({
        "confirmation_hits": hits,
        "confirmation_required": ROUND_START_TING_CONFIRMATION_HITS,
        "controller_epoch": controller_epoch,
        "controller_action_event_id": action_event_id,
    })
    hand.update({
        "tiles": copy.deepcopy(
            recovered_rows["top"] + recovered_rows["bottom"],
        ),
        "top": copy.deepcopy(recovered_rows["top"]),
        "bottom": copy.deepcopy(recovered_rows["bottom"]),
        "observations": recovered_observations,
        "count": 15,
        "recognized_count": 15,
        "unknown_count": 0,
        "count_is_lower_bound": False,
        "round_start_tenpai_recovered": True,
        "round_start_tenpai_proof": proof_payload,
    })
    quality = perception.setdefault("quality", {})
    quality.update({
        "hand_min_confidence": round(min(confidences), 4),
        "hand_avg_confidence": round(
            sum(confidences) / len(confidences), 4,
        ),
        "hand_low_confidence": False,
        "hand_recognition_coverage": 1.0,
        "round_start_tenpai_recovery": True,
    })
    decision.update({
        "status": "needs_review",
        "action": None,
        "code": None,
        "confidence": 0.0,
        "strategy_ready": False,
        "hand_codes": recovered_codes,
        "detected_count": 15,
        "unknown_count": 0,
        "reason": (
            "the badge-obscured opening tile has strict temporal "
            "cross-case proof; awaiting exact round-ledger confirmation"
        ),
    })
    decision_quality = decision.setdefault("hand_quality", {})
    decision_quality.update({
        "strategy_ready": False,
        "visible_total": 15,
        "closed_tile_count": 15,
        "unknown_count": 0,
        "min_confidence": MIN_STRATEGY_TILE_CONFIDENCE,
        "threshold": MIN_STRATEGY_TILE_CONFIDENCE,
        "round_start_tenpai_recovered": True,
    })
    memory.update({
        "proven": True,
        "recovered_codes": recovered_codes,
        "proof": proof_payload,
    })
    return True


def reconcile_confirmed_auto_meld(
    ledger: RoundLedger,
    state: dict[str, Any],
    memory: dict[str, Any],
    *,
    controller_sequence: int | str | None,
) -> bool:
    """Apply a newly visible automatic concealed triplet to the exact hand."""
    perception = state.get("perception") or {}
    actions = perception.get("actions") or {}
    decision = state.get("decision") or {}
    candidate = decision.get("audit_candidate") or {}
    hand = perception.get("hand") or {}
    tiles = [
        tile for tile in hand.get("tiles", [])
        if tile.get("code") and tile.get("code") != "?"
    ]
    unknown_count = int(hand.get("unknown_count", 0))
    visible_total = int(
        (
            (candidate.get("hand_quality") or {})
            if unknown_count == 0 else (decision.get("hand_quality") or {})
        ).get("visible_total", 0)
    )
    if (
        not actions.get("discard_guide")
        or decision.get("status") != "needs_review"
        or (
            unknown_count == 0
            and candidate.get("action") != "discard"
        )
        or not tiles
        or int(hand.get("count", len(tiles)))
        != len(tiles) + unknown_count
        or int(hand.get("recognized_count", len(tiles))) != len(tiles)
        or unknown_count not in {0, 1}
        or bool(hand.get("count_is_lower_bound"))
        or bool(hand.get("temporal_carried"))
        or visible_total != 15
    ):
        memory.clear()
        return False

    ledger_state = ledger.snapshot()
    ledger_hand = ledger_state.get("self_hand") or {}
    expected = Counter(ledger_hand.get("codes") or [])
    observed = Counter(str(tile["code"]) for tile in tiles)
    if (
        ledger_state.get("phase") != "active"
        or not ledger_hand.get("confirmed")
        or not (ledger_state.get("health") or {}).get("strategy_safe")
        or sum(expected.values())
        != sum(observed.values()) + 2 + unknown_count
    ):
        memory.clear()
        return False

    event_id = (
        (state.get("bridge") or {}).get("controller_event_id")
        or (state.get("input") or {}).get("controller_event_id")
    )
    if not isinstance(event_id, int):
        memory.clear()
        return False

    eligible = []
    columns = (
        (perception.get("meld_pile_layouts") or {})
        .get("self", {})
        .get("columns", [])
    )
    for column in columns:
        visible = [
            tile for tile in column.get("visible_tiles", [])
            if (
                tile.get("code")
                and float(tile.get("confidence", 0.0)) >= 0.80
            )
        ]
        identities = {
            str(tile["code"]) for tile in visible
        }
        if (
            column.get("type_hint") in {
                "kan_or_wei",
                "triplet_occluded",
                "wei",
            }
            and column.get("identity_source") != "confirmed_claim"
            and int(column.get("visible_slots", 0)) == 3
            and int(column.get("back_count", 0)) >= 2
            and len(identities) == 1
        ):
            code = next(iter(identities))
            if expected[code] >= 2:
                eligible.append((column, code))
    if len(eligible) != 1:
        concealed_shapes = [
            column for column in columns
            if (
                column.get("type_hint") in {
                    "kan_or_wei",
                    "triplet_occluded",
                    "wei",
                }
                and column.get("identity_source") != "confirmed_claim"
                and int(column.get("visible_slots", 0)) == 3
                and int(column.get("back_count", 0)) >= 2
            )
        ]
        same_event = memory.get("event_id") == event_id
        same_column = (
            len(concealed_shapes) == 1
            and memory.get("column_x") == concealed_shapes[0].get("x")
        )
        span_frames = int(memory.get("span_frames", 0)) + 1
        if (
            memory.get("signature")
            and same_event
            and same_column
            and span_frames <= AUTO_MELD_CONFIRMATION_WINDOW
        ):
            if memory.get("last_sequence") != controller_sequence:
                memory.update({
                    "span_frames": span_frames,
                    "transient_misses": (
                        int(memory.get("transient_misses", 0)) + 1
                    ),
                    "last_sequence": controller_sequence,
                })
            state["decision"]["auto_meld_confirmation"] = {
                "hits": int(memory.get("hits", 0)),
                "required": CONFIRMED_DEGRADED_HITS,
                "meld_code": memory.get("meld_code"),
                "meld_key": memory.get("meld_key"),
                "transient_misses": int(
                    memory.get("transient_misses", 0)
                ),
                "window_samples": int(memory.get("span_frames", 0)),
            }
            state["decision"]["reason"] = (
                "automatic concealed meld identity flickered while its "
                "event and geometry stayed stable; valid proof hits are "
                f"preserved ({memory.get('hits', 0)}/"
                f"{CONFIRMED_DEGRADED_HITS})"
            )
            return False
        memory.clear()
        return False
    column, meld_code = eligible[0]

    expected_after = Counter(expected)
    expected_after[meld_code] -= 2
    if expected_after[meld_code] <= 0:
        expected_after.pop(meld_code, None)
    removed = expected_after - observed
    added = observed - expected_after
    tenpai_unknown_proof = (
        _auto_meld_tenpai_unknown_proof(
            state, hand, expected_after, observed,
        )
        if unknown_count == 1 else None
    )
    if (
        (unknown_count == 1 and tenpai_unknown_proof is None)
        or (unknown_count == 0 and (
            sum(removed.values()) > 1 or sum(added.values()) > 1
        ))
    ):
        memory.clear()
        return False
    ambiguous_codes = set(removed) | set(added)
    if sum(added.values()) == 1:
        added_code = next(iter(added))
        excess_confidences = sorted(
            float(tile.get("confidence", 0.0))
            for tile in tiles
            if str(tile["code"]) == added_code
        )[:added[added_code]]
        if (
            len(excess_confidences) != added[added_code]
            or max(excess_confidences, default=1.0)
            >= MIN_STRATEGY_TILE_CONFIDENCE
        ):
            memory.clear()
            return False

    if tenpai_unknown_proof is None:
        candidate_code = candidate.get("code")
        point = candidate.get("point")
        if (
            candidate_code in ambiguous_codes | {meld_code}
            or candidate_code not in expected_after
            or float(candidate.get("confidence", 0.0))
            < MIN_STRATEGY_TILE_CONFIDENCE
            or not isinstance(point, (list, tuple))
            or len(point) != 2
        ):
            memory.clear()
            return False
    meld_key = (
        f"{ledger_state.get('round_id')}:"
        f"{column.get('key') or column.get('x')}:"
        f"{meld_code}:kan_or_wei"
    )
    signature = (
        meld_key,
        event_id,
        tuple(sorted(expected_after.elements())),
        (
            tenpai_unknown_proof.get("unknown_position_key")
            if tenpai_unknown_proof else None
        ),
    )
    if memory.get("last_sequence") == controller_sequence:
        return False
    hits = (
        int(memory.get("hits", 0)) + 1
        if memory.get("signature") == signature else 1
    )
    span_frames = (
        int(memory.get("span_frames", 0)) + 1
        if memory.get("signature") == signature else 1
    )
    if span_frames > AUTO_MELD_CONFIRMATION_WINDOW:
        hits = 1
        span_frames = 1
    memory.update({
        "signature": signature,
        "hits": hits,
        "span_frames": span_frames,
        "transient_misses": int(memory.get("transient_misses", 0)),
        "observed_codes": list(sorted(observed.elements())),
        "ambiguous_codes": sorted(ambiguous_codes),
        "event_id": event_id,
        "column_x": column.get("x"),
        "meld_code": meld_code,
        "meld_key": meld_key,
        "tenpai_unknown_proof": copy.deepcopy(tenpai_unknown_proof),
        "last_sequence": controller_sequence,
    })
    state["decision"]["auto_meld_confirmation"] = {
        "hits": hits,
        "required": CONFIRMED_DEGRADED_HITS,
        "meld_code": meld_code,
        "meld_key": meld_key,
        "ambiguous_codes": sorted(ambiguous_codes),
        "transient_misses": int(memory.get("transient_misses", 0)),
        "window_samples": span_frames,
        "tenpai_unknown_proof": copy.deepcopy(tenpai_unknown_proof),
    }
    state["decision"]["reason"] = (
        "automatic concealed meld is awaiting repeated-frame confirmation "
        f"({hits}/{CONFIRMED_DEGRADED_HITS})"
    )
    if hits < CONFIRMED_DEGRADED_HITS:
        return False
    return ledger.apply_confirmed_auto_meld(
        meld_code,
        source_key=f"auto-meld-event:{event_id}",
        meld_key=meld_key,
        controller_event_id=event_id,
        meld_type=str(column.get("type_hint")),
        known_meld_count=3,
        transaction_evidence=copy.deepcopy(tenpai_unknown_proof),
    )


def recover_claim_ledger_discard(
    state: dict[str, Any],
    ledger: dict[str, Any],
) -> bool:
    """Recover a post-claim discard without trusting an inconsistent OCR hand."""
    perception = state.get("perception")
    if not isinstance(perception, dict):
        return False
    actions = perception.get("actions") or {}
    if not actions.get("discard_guide"):
        return False
    current_event = (
        (state.get("bridge") or {}).get("controller_event_id")
        or (state.get("input") or {}).get("controller_event_id")
    )
    if not isinstance(current_event, int):
        return False
    transaction_event = next(
        (
            event for event in reversed(ledger.get("events") or [])
            if event.get("type") in {
                "self_claim_applied",
                "self_auto_meld_applied",
            }
            and current_event in {
                event.get("controller_event_id"),
                event.get("confirmation_controller_event_id"),
            }
        ),
        None,
    )
    hand_state = ledger.get("self_hand") or {}
    expected_codes = list(hand_state.get("codes") or [])
    if (
        transaction_event is None
        or ledger.get("phase") != "active"
        or not hand_state.get("confirmed")
        or not (ledger.get("health") or {}).get("strategy_safe")
        or not expected_codes
    ):
        return False

    hand = perception.get("hand") or {}
    observed_tiles = [
        tile for tile in hand.get("tiles", [])
        if tile.get("code") and tile.get("code") != "?"
    ]
    observed_codes = [str(tile["code"]) for tile in observed_tiles]
    if Counter(observed_codes) == Counter(expected_codes):
        return False
    ambiguous_codes = {
        code
        for code in set(observed_codes) | set(expected_codes)
        if observed_codes.count(code) != expected_codes.count(code)
    }
    bottom = hand.get("bottom") or []
    positions = (hand.get("positions") or {}).get("bottom") or []
    safe_rows = [
        (index, str(tile["code"]), float(tile.get("confidence", 0.0)), position)
        for index, (tile, position) in enumerate(zip(bottom, positions))
        if (
            tile.get("code")
            and tile.get("code") != "?"
            and str(tile["code"]) not in ambiguous_codes
            and str(tile["code"]) in expected_codes
            and float(tile.get("confidence", 0.0))
            >= MIN_STRATEGY_TILE_CONFIDENCE
        )
    ]
    if not safe_rows:
        return False

    viewer = (
        (state.get("multiview") or {}).get("viewers", {}).get(
            state.get("target_device"),
        )
    )
    if not isinstance(viewer, dict):
        return False
    snapshot = copy.deepcopy(perception)
    snapshot_hand = snapshot.setdefault("hand", {})
    snapshot_hand["tiles"] = [
        {
            "code": code,
            "confidence": 1.0,
            "source": "accepted_claim_transaction",
        }
        for code in expected_codes
    ]
    snapshot_hand["count"] = len(expected_codes)
    snapshot_hand["recognized_count"] = len(expected_codes)
    snapshot_hand["unknown_count"] = 0
    snapshot_hand["count_is_lower_bound"] = False
    snapshot_hand["temporal_carried"] = False
    safe_codes = list(dict.fromkeys(row[1] for row in safe_rows))
    try:
        strategy = recommend_live_discard(
            snapshot,
            viewer,
            visible_public_counts=ledger.get("public_counts") or {},
            candidate_codes=safe_codes,
        )
    except (KeyError, TypeError, ValueError):
        return False
    best_code = strategy.get("best_code")
    matching_rows = [
        row for row in safe_rows if row[1] == best_code
    ]
    if not matching_rows:
        return False
    index, code, confidence, position = max(
        matching_rows, key=lambda row: row[2],
    )
    auto_meld = transaction_event.get("type") == "self_auto_meld_applied"
    decision_mode = (
        "auto_meld_ledger_reconciled_full_ev"
        if auto_meld else "claim_ledger_reconciled_full_ev"
    )
    selection_policy = (
        "auto_meld_ledger_safe_click_full_ev"
        if auto_meld else "claim_ledger_safe_click_full_ev"
    )
    state["decision"] = {
        "status": "recommendation",
        "action": "discard",
        "point": (
            int(position["x"] + position["w"] / 2),
            int(position["y"] + position["h"] / 2),
        ),
        "code": code,
        "confidence": round(confidence, 2),
        "strategy_ready": True,
        "decision_mode": decision_mode,
        "bottom_index": index,
        "hand_codes": expected_codes,
        "hand_quality": {
            "strategy_ready": True,
            "strict_strategy_ready": False,
            "claim_transaction_confirmed": not auto_meld,
            "auto_meld_transaction_confirmed": auto_meld,
            "unknown_count": 0,
            "threshold": MIN_STRATEGY_TILE_CONFIDENCE,
        },
        "ranked_options": copy.deepcopy(
            strategy.get("ranked_options") or [],
        ),
        "strategy": {
            "selection_policy": selection_policy,
            "full_code": best_code,
            "raw_full_code": strategy.get("raw_best_code"),
            "shanten_guard_applied": bool(
                strategy.get("shanten_guard_applied")
            ),
            "candidate_evaluation": {
                "mode": "unambiguous_visible_bottom_only",
                "candidate_codes": safe_codes,
                "ambiguous_codes": sorted(ambiguous_codes),
            },
            "full": strategy,
        },
        "claim_reconciliation": {
            "controller_event_id": current_event,
            "claim_key": transaction_event.get("claim_key"),
            "consumed_codes": copy.deepcopy(
                transaction_event.get("consumed_codes") or [],
            ),
            "transaction_type": transaction_event.get("type"),
            "meld_key": transaction_event.get("meld_key"),
            "observed_hand_codes": observed_codes,
            "ledger_hand_codes": expected_codes,
        },
        "reason": (
            "confirmed meld updated the exact hand transactionally; full EV "
            "was restricted to unambiguous high-confidence bottom tiles"
        ),
    }
    return True


def confirm_compact_claim_ledger_discard(
    state: dict[str, Any],
    ledger: dict[str, Any],
    memory: dict[str, Any] | None,
    *,
    controller_sequence: int | str | None,
) -> bool:
    """Recover one exact three-tile post-chi discard after temporal proof."""
    if memory is None:
        return False
    current_event = (
        (state.get("bridge") or {}).get("controller_event_id")
        or (state.get("input") or {}).get("controller_event_id")
    )
    if memory.get("controller_event_id") != current_event:
        memory.clear()
        if isinstance(current_event, int):
            memory["controller_event_id"] = current_event

    perception = state.get("perception") or {}
    hand = perception.get("hand") or {}
    decision = state.get("decision") or {}
    candidate = decision.get("audit_candidate") or {}
    quality = candidate.get("hand_quality") or {}
    hand_state = ledger.get("self_hand") or {}
    expected_codes = [str(code) for code in hand_state.get("codes") or []]
    transaction = next(
        (
            event for event in reversed(ledger.get("events") or [])
            if event.get("type") == "self_claim_applied"
            and event.get("action") == "chi"
            and current_event == event.get("confirmation_controller_event_id")
        ),
        None,
    )

    transaction_valid = False
    if transaction is not None:
        previous = Counter(str(code) for code in transaction.get(
            "previous_codes", [],
        ))
        consumed = Counter(str(code) for code in transaction.get(
            "consumed_codes", [],
        ))
        transaction_codes = Counter(
            str(code) for code in transaction.get("codes", [])
        )
        transaction_valid = bool(
            sum(previous.values()) == COMPACT_CLAIM_HAND_SIZE + 2
            and sum(consumed.values()) == 2
            and all(previous[code] >= count for code, count in consumed.items())
            and previous - consumed == Counter(expected_codes)
            and transaction_codes == Counter(expected_codes)
            and hand_state.get("confirmed_source_revision")
            == transaction.get("source_revision")
        )

    observed_tiles = list(hand.get("tiles") or [])
    observed_codes = [str(tile.get("code")) for tile in observed_tiles]
    point = candidate.get("point")
    valid = bool(
        isinstance(current_event, int)
        and transaction_valid
        and ledger.get("phase") == "active"
        and (ledger.get("health") or {}).get("strategy_safe")
        and hand_state.get("confirmed") is True
        and hand_state.get("confirmation_source")
        == "accepted_claim_transaction"
        and float(hand_state.get("confidence", 0.0))
        >= COMPACT_CLAIM_MIN_LEDGER_CONFIDENCE
        and len(expected_codes) == COMPACT_CLAIM_HAND_SIZE
        and decision.get("status") == "needs_review"
        and decision.get("action") is None
        and candidate.get("action") == "discard"
        and candidate.get("decision_mode") == "degraded_complete_hand"
        and candidate.get("code") in expected_codes
        and isinstance(point, (list, tuple))
        and len(point) == 2
        and Counter(candidate.get("hand_codes") or [])
        == Counter(expected_codes)
        and int(hand.get("count", 0)) == COMPACT_CLAIM_HAND_SIZE
        and int(hand.get("recognized_count", 0)) == COMPACT_CLAIM_HAND_SIZE
        and int(hand.get("unknown_count", 1)) == 0
        and hand.get("count_is_lower_bound") is False
        and len(observed_tiles) == COMPACT_CLAIM_HAND_SIZE
        and Counter(observed_codes) == Counter(expected_codes)
        and all(
            tile.get("code") not in {None, "?"}
            and tile.get("ambiguous") is not True
            and float(tile.get("confidence", 0.0))
            >= CONFIRMED_DEGRADED_MIN_HAND_CONFIDENCE
            for tile in observed_tiles
        )
        and float(quality.get("min_confidence", 0.0))
        >= CONFIRMED_DEGRADED_MIN_HAND_CONFIDENCE
        and float(candidate.get("confidence", 0.0))
        >= CONFIRMED_DEGRADED_MIN_HAND_CONFIDENCE
    )
    if not valid:
        memory.clear()
        if isinstance(current_event, int):
            memory["controller_event_id"] = current_event
        return False

    bottom = list(hand.get("bottom") or [])
    positions = list((hand.get("positions") or {}).get("bottom") or [])
    visual_rows = [
        (
            index,
            str(tile.get("code")),
            float(tile.get("confidence", 0.0)),
            position,
        )
        for index, (tile, position) in enumerate(zip(bottom, positions))
        if (
            tile.get("code") not in {None, "?"}
            and tile.get("ambiguous") is not True
            and str(tile.get("code")) in expected_codes
            and float(tile.get("confidence", 0.0))
            >= CONFIRMED_DEGRADED_MIN_HAND_CONFIDENCE
        )
    ]
    matching_rows = [
        row for row in visual_rows
        if row[1] == candidate.get("code")
        and tuple(int(value) for value in point) == (
            int(row[3]["x"] + row[3]["w"] / 2),
            int(row[3]["y"] + row[3]["h"] / 2),
        )
    ]
    viewer = (
        (state.get("multiview") or {}).get("viewers", {}).get(
            state.get("target_device"),
        )
    )
    if not matching_rows or not isinstance(viewer, dict):
        memory.clear()
        memory["controller_event_id"] = current_event
        return False

    snapshot = copy.deepcopy(perception)
    snapshot_hand = snapshot.setdefault("hand", {})
    snapshot_hand["tiles"] = [
        {
            "code": code,
            "confidence": 1.0,
            "source": "accepted_claim_transaction",
        }
        for code in expected_codes
    ]
    snapshot_hand.update({
        "count": COMPACT_CLAIM_HAND_SIZE,
        "recognized_count": COMPACT_CLAIM_HAND_SIZE,
        "unknown_count": 0,
        "count_is_lower_bound": False,
        "temporal_carried": False,
    })
    candidate_codes = list(dict.fromkeys(row[1] for row in visual_rows))
    try:
        strategy = recommend_live_discard(
            snapshot,
            viewer,
            visible_public_counts=ledger.get("public_counts") or {},
            candidate_codes=candidate_codes,
        )
    except (KeyError, TypeError, ValueError):
        memory.clear()
        memory["controller_event_id"] = current_event
        return False
    if strategy.get("best_code") != candidate.get("code"):
        memory.clear()
        memory["controller_event_id"] = current_event
        return False

    frame_token = (
        (state.get("input") or {}).get("target_frame_id")
        or controller_sequence
    )
    if memory.get("last_frame_token") == frame_token:
        return False
    signature = (
        current_event,
        transaction.get("claim_key"),
        candidate.get("code"),
        tuple(int(value) for value in point),
        tuple(sorted(expected_codes)),
    )
    hits = (
        int(memory.get("hits", 0)) + 1
        if memory.get("signature") == signature else 1
    )
    memory.update({
        "controller_event_id": current_event,
        "signature": signature,
        "hits": hits,
        "last_frame_token": frame_token,
        "last_sequence": controller_sequence,
    })
    candidate["compact_claim_confirmation"] = {
        "hits": hits,
        "required": COMPACT_CLAIM_CONFIRMATION_HITS,
        "controller_event_id": current_event,
        "claim_key": transaction.get("claim_key"),
    }
    if hits < COMPACT_CLAIM_CONFIRMATION_HITS:
        decision["reason"] = (
            "exact compact post-chi hand is awaiting repeated-frame proof "
            f"({hits}/{COMPACT_CLAIM_CONFIRMATION_HITS})"
        )
        return False

    index, code, confidence, _position = max(
        matching_rows, key=lambda row: row[2],
    )
    promoted_quality = copy.deepcopy(quality)
    promoted_quality.update({
        "strategy_ready": True,
        "strict_strategy_ready": False,
        "claim_transaction_confirmed": True,
        "compact_claim_temporal_confirmed": True,
        "confirmation_hits": hits,
        "confirmation_hits_required": COMPACT_CLAIM_CONFIRMATION_HITS,
        "visual_strategy_threshold_unchanged": MIN_STRATEGY_TILE_CONFIDENCE,
        "ledger_confidence": float(hand_state.get("confidence", 0.0)),
        "ledger_confidence_threshold": COMPACT_CLAIM_MIN_LEDGER_CONFIDENCE,
    })
    state["decision"] = {
        "status": "recommendation",
        "action": "discard",
        "point": tuple(int(value) for value in point),
        "code": code,
        "confidence": round(confidence, 2),
        "strategy_ready": True,
        "decision_mode": "claim_compact_ledger_temporal_full_ev",
        "bottom_index": index,
        "hand_codes": expected_codes,
        "hand_quality": promoted_quality,
        "ranked_options": copy.deepcopy(strategy.get("ranked_options") or []),
        "strategy": {
            "selection_policy": "claim_compact_ledger_temporal_full_ev",
            "full_code": strategy.get("best_code"),
            "raw_full_code": strategy.get("raw_best_code"),
            "shanten_guard_applied": bool(strategy.get("shanten_guard_applied")),
            "candidate_evaluation": {
                "mode": "exact_ledger_labeled_bottom_after_temporal_proof",
                "candidate_codes": candidate_codes,
            },
            "full": strategy,
        },
        "claim_reconciliation": {
            "controller_event_id": current_event,
            "claim_key": transaction.get("claim_key"),
            "consumed_codes": copy.deepcopy(transaction.get("consumed_codes")),
            "observed_hand_codes": observed_codes,
            "ledger_hand_codes": expected_codes,
            "transaction_multiset_verified": True,
        },
        "compact_claim_confirmation": {
            "hits": hits,
            "required": COMPACT_CLAIM_CONFIRMATION_HITS,
            "controller_event_id": current_event,
            "claim_key": transaction.get("claim_key"),
            "distinct_target_frames": hits,
        },
        "reason": (
            "exact accepted chi transaction, ledger conservation, full strategy, "
            "and five distinct target frames agree on the compact discard"
        ),
    }
    return True


def recover_initial_ledger_occluded_discard(
    state: dict[str, Any],
    ledger: dict[str, Any],
) -> bool:
    """Use a confirmed opening hand through bounded visual degradation."""
    perception = state.get("perception")
    if not isinstance(perception, dict):
        return False
    actions = perception.get("actions") or {}
    decision = state.get("decision") or {}
    hand_state = ledger.get("self_hand") or {}
    expected_codes = list(hand_state.get("codes") or [])
    transaction_types = {
        "self_auto_meld_applied",
        "self_claim_applied",
        "self_discard_applied",
    }
    if (
        not actions.get("discard_guide")
        or decision.get("status") != "needs_review"
        or decision.get("action") is not None
        or ledger.get("phase") != "active"
        or not hand_state.get("confirmed")
        or not (ledger.get("health") or {}).get("strategy_safe")
        or len(expected_codes) != 15
        or any(
            event.get("type") in transaction_types
            for event in ledger.get("events") or []
        )
    ):
        return False

    hand = perception.get("hand") or {}
    tiles = [
        tile for tile in hand.get("tiles", [])
        if tile.get("code") and tile.get("code") != "?"
    ]
    observed_codes = [str(tile["code"]) for tile in tiles]
    unknown_count = int(hand.get("unknown_count", 0))
    if (
        int(hand.get("count", 0)) != len(expected_codes)
        or int(hand.get("recognized_count", len(tiles))) != len(tiles)
        or unknown_count not in (0, 1)
        or len(tiles) + unknown_count != len(expected_codes)
    ):
        return False

    expected = Counter(expected_codes)
    observed = Counter(observed_codes)
    removed = expected - observed
    added = observed - expected
    if (
        sum(added.values()) > 2
        or sum(removed.values()) != unknown_count + sum(added.values())
    ):
        return False
    for code, count in added.items():
        confidences = sorted(
            float(tile.get("confidence", 0.0))
            for tile in tiles
            if str(tile["code"]) == code
        )[:count]
        if (
            len(confidences) != count
            or max(confidences, default=1.0) >= 0.80
        ):
            return False

    ambiguous_codes = set(removed) | set(added)
    positions = (hand.get("positions") or {}).get("bottom") or []
    observations = {
        str(observation.get("position_key")): observation
        for observation in hand.get("observations") or []
        if observation.get("position_key")
    }
    if observations:
        bottom_rows = []
        for index, position in enumerate(positions):
            tile = observations.get(str(position.get("position_key")))
            if not isinstance(tile, dict):
                return False
            bottom_rows.append((index, tile, position))
    else:
        bottom = hand.get("bottom") or []
        if not bottom or len(bottom) != len(positions):
            return False
        bottom_rows = [
            (index, tile, position)
            for index, (tile, position) in enumerate(zip(bottom, positions))
        ]
    safe_rows = [
        (index, str(tile["code"]), float(tile.get("confidence", 0.0)), position)
        for index, tile, position in bottom_rows
        if (
            tile.get("code")
            and tile.get("code") != "?"
            and not bool(tile.get("ambiguous", False))
            and str(tile["code"]) not in ambiguous_codes
            and str(tile["code"]) in expected
            and float(tile.get("confidence", 0.0)) >= 0.75
        )
    ]
    if not safe_rows:
        return False

    viewer = (
        (state.get("multiview") or {}).get("viewers", {}).get(
            state.get("target_device"),
        )
    )
    if not isinstance(viewer, dict):
        return False
    snapshot = copy.deepcopy(perception)
    snapshot_hand = snapshot.setdefault("hand", {})
    snapshot_hand["tiles"] = [
        {
            "code": code,
            "confidence": 1.0,
            "source": "confirmed_opening_ledger",
        }
        for code in expected_codes
    ]
    snapshot_hand["count"] = len(expected_codes)
    snapshot_hand["recognized_count"] = len(expected_codes)
    snapshot_hand["unknown_count"] = 0
    snapshot_hand["count_is_lower_bound"] = False
    snapshot_hand["temporal_carried"] = False
    safe_codes = list(dict.fromkeys(row[1] for row in safe_rows))
    try:
        strategy = recommend_live_discard(
            snapshot,
            viewer,
            visible_public_counts=ledger.get("public_counts") or {},
            candidate_codes=safe_codes,
        )
    except (KeyError, TypeError, ValueError):
        return False
    best_code = strategy.get("best_code")
    matching_rows = [row for row in safe_rows if row[1] == best_code]
    if not matching_rows:
        return False
    index, code, confidence, position = max(
        matching_rows, key=lambda row: row[2],
    )
    state["decision"] = {
        "status": "recommendation",
        "action": "discard",
        "point": (
            int(position["x"] + position["w"] / 2),
            int(position["y"] + position["h"] / 2),
        ),
        "code": code,
        "confidence": round(confidence, 2),
        "strategy_ready": True,
        "decision_mode": "initial_ledger_visual_recovered_full_ev",
        "bottom_index": index,
        "hand_codes": expected_codes,
        "hand_quality": {
            "strategy_ready": True,
            "strict_strategy_ready": False,
            "opening_ledger_confirmed": True,
            "unknown_count": 0,
            "threshold": 0.75,
        },
        "ranked_options": copy.deepcopy(
            strategy.get("ranked_options") or [],
        ),
        "strategy": {
            "selection_policy": (
                "opening_ledger_safe_visible_bottom_full_ev"
            ),
            "full_code": best_code,
            "raw_full_code": strategy.get("raw_best_code"),
            "candidate_evaluation": {
                "mode": "unambiguous_visible_bottom_only",
                "candidate_codes": safe_codes,
                "ambiguous_codes": sorted(ambiguous_codes),
            },
            "full": strategy,
        },
        "ledger_occlusion_recovery": {
            "confirmation_source": hand_state.get(
                "confirmation_source"
            ),
            "observed_hand_codes": observed_codes,
            "ledger_hand_codes": expected_codes,
            "unknown_count": unknown_count,
            "opening_guide_proof": copy.deepcopy(
                hand.get("opening_guide_proof"),
            ),
            "round_start_tenpai_proof": copy.deepcopy(
                hand.get("round_start_tenpai_proof"),
            ),
        },
        "reason": (
            "the opening hand was already confirmed by the round ledger; "
            "full EV was restricted to unambiguous high-confidence bottom "
            "tiles while the current visual hand was degraded"
        ),
    }
    return True


def recover_ledger_chi_choice(
    state: dict[str, Any],
    ledger: dict[str, Any],
) -> bool:
    """Re-evaluate a chi selector from the exact pre-claim ledger hand."""
    perception = state.get("perception")
    if not isinstance(perception, dict):
        return False
    actions = perception.get("actions") or {}
    decision = state.get("decision") or {}
    hand_state = ledger.get("self_hand") or {}
    hand_codes = list(hand_state.get("codes") or [])
    options = (perception.get("chi_choice") or {}).get("options") or []
    if (
        not actions.get("chi_choice_popup")
        or decision.get("status") != "needs_review"
        or ledger.get("phase") != "active"
        or not hand_state.get("confirmed")
        or not (ledger.get("health") or {}).get("strategy_safe")
        or not hand_codes
        or not options
    ):
        return False
    self_layout = (
        (perception.get("meld_pile_layouts") or {}).get("self") or {}
    )
    meld_types = [
        column.get("type_hint")
        for column in self_layout.get("columns", [])
        if column.get("type_hint")
    ]
    try:
        signals = perception.get("strategy_signals") or {}
        choice = evaluate_chi_choice_options(
            hand_codes,
            options,
            meld_types,
            (),
            ledger.get("public_counts") or {},
            pao_danger_codes=set(
                signals.get("pao_danger_tiles") or []
            ),
            visible_discard_counts=(
                signals.get("visible_discard_counts") or {}
            ),
        )
    except (KeyError, TypeError, ValueError):
        return False
    point = choice.get("point")
    if (
        choice.get("status") != "recommendation"
        or not isinstance(point, (list, tuple))
        or len(point) != 2
    ):
        return False
    state["decision"] = {
        "status": "recommendation",
        "action": "choose_chi_option",
        "code": choice.get("offered_tile"),
        "point": [int(point[0]), int(point[1])],
        "option_index": choice.get("selected_index"),
        "support_tiles": copy.deepcopy(
            choice.get("support_tiles") or [],
        ),
        "hand_codes": hand_codes,
        "ledger_choice_source": "round_ledger",
        "chi_choice_decision": choice,
        "reason": (
            "the chi selector occludes the live hand; all visible options "
            "were re-evaluated against the exact verified round ledger"
        ),
    }
    return True


def publish_display_frame(
    state: dict[str, Any],
    *,
    target: str,
    display_dir: Path,
) -> Path | None:
    """Publish a revision-addressed UI frame and freeze it across stream gaps."""
    input_state = state.setdefault("input", {})
    source = (
        (input_state.get("frames") or {}).get(target)
        or input_state.get("frame")
    )
    raw_revision = (
        input_state.get("target_frame_id")
        or state.get("state_revision")
        or (state.get("bridge") or {}).get("controller_sequence")
    )
    revision = "".join(
        character
        for character in str(raw_revision or "unknown")
        if character.isalnum() or character in {"-", "_"}
    )
    destination = display_dir / f"{target}.{revision}.png"
    fresh = False
    if source:
        source_path = Path(source)
        try:
            if source_path.is_file() and source_path.stat().st_size > 0:
                display_dir.mkdir(parents=True, exist_ok=True)
                if not destination.exists():
                    temporary = destination.with_name(
                        f"{destination.name}.{os.getpid()}.{uuid4().hex}.tmp",
                    )
                    try:
                        with source_path.open("rb") as source_handle:
                            with temporary.open("xb") as target_handle:
                                shutil.copyfileobj(
                                    source_handle,
                                    target_handle,
                                    length=DISPLAY_FRAME_COPY_CHUNK_BYTES,
                                )
                                target_handle.flush()
                                os.fsync(target_handle.fileno())
                        if temporary.stat().st_size > 0:
                            os.replace(temporary, destination)
                    finally:
                        try:
                            temporary.unlink(missing_ok=True)
                        except OSError:
                            pass
                fresh = destination.is_file()
        except (MemoryError, OSError, shutil.Error):
            fresh = False
    if not destination.is_file():
        candidates = sorted(
            display_dir.glob(f"{target}.*.png"),
            key=lambda path: path.stat().st_mtime_ns,
            reverse=True,
        ) if display_dir.exists() else []
        if candidates:
            destination = candidates[0]
            revision = destination.stem.removeprefix(f"{target}.")
    if destination.is_file():
        input_state.update({
            "display_frame": str(destination),
            "display_frame_fresh": fresh,
            "display_frame_revision": revision,
        })
        if fresh:
            candidates = sorted(
                display_dir.glob(f"{target}.*.png"),
                key=lambda path: path.stat().st_mtime_ns,
                reverse=True,
            )
            for stale in candidates[DISPLAY_FRAME_RETENTION:]:
                try:
                    stale.unlink()
                except OSError:
                    pass
        return destination
    return None


def attach_snapshot_contract(state: dict[str, Any]) -> dict[str, Any]:
    """Bind every panel payload and the immutable preview to one revision."""
    input_state = state.setdefault("input", {})
    ledger = state.get("ledger") or {}
    decision = state.setdefault("decision", {})
    frame_id = input_state.get("target_frame_id")
    ledger_revision = ledger.get("revision")
    state_revision = f"{frame_id}:{ledger_revision}"
    state["state_revision"] = state_revision
    decision["state_revision"] = state_revision
    decision["ledger_revision"] = ledger_revision
    module_revisions = {
        module: state_revision
        for module in (
            "capture",
            "situation",
            "counter",
            "suggestion",
            "analysis",
        )
    }
    display_revision = input_state.get("display_frame_revision")
    display_fresh = bool(input_state.get("display_frame_fresh"))
    display_coherent = bool(
        not display_fresh
        or (
            display_revision is not None
            and str(display_revision) == str(frame_id)
        )
    )
    state["snapshot"] = {
        "schema": "mayou.atomic-panel-snapshot.v1",
        "revision": state_revision,
        "target_frame_id": frame_id,
        "ledger_revision": ledger_revision,
        "ledger_round_id": ledger.get("round_id"),
        "display_frame_revision": display_revision,
        "module_revisions": module_revisions,
        "coherent": bool(
            frame_id is not None
            and ledger_revision is not None
            and display_coherent
        ),
        "published_at_epoch": time.time(),
    }
    return state


def process_live_state(
    live_state: dict[str, Any], *, target: str,
    clean_target_frame: Path | None = None,
    decision_sequence: str | int | None = None,
    known_self_melds: dict[str, dict[str, Any]] | None = None,
    known_self_columns: dict[str, dict[str, Any]] | None = None,
    known_self_claims: dict[str, dict[str, Any]] | None = None,
    known_hand: dict[str, Any] | None = None,
    degraded_confirmation: dict[str, Any] | None = None,
    pending_self_claim: dict[str, Any] | None = None,
    round_public_memory: dict[str, Any] | None = None,
    ledger_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    controller_target_state = (
        live_state.get("devices", {}).get(target, {})
    )
    target_action_event_id = controller_target_state.get(
        "action_event_id", live_state.get("event_id"),
    )
    target_state = controller_target_state
    all_frames = frame_paths(live_state)
    frames = (
        {target: all_frames[target]}
        if target in all_frames else {}
    )
    controller_provenance = live_state.get("provenance") or {}
    controller_mode = controller_provenance.get(
        "mode", "production_single_view",
    )
    controller_inputs = controller_provenance.get(
        "strategy_input_devices", [target],
    )
    source_eligible = bool(
        controller_mode == "production_single_view"
        and controller_inputs == [target]
        and target_state.get("strategy_eligible", True)
    )
    target_source = (
        (target_state.get("capture") or {}).get("backend")
        or (live_state.get("capture") or {}).get("backend")
        or "controller_complete_h264"
    )
    if clean_target_frame is not None:
        clean_action = action_snapshot(clean_target_frame)
        frames[target] = clean_target_frame
        target_state = clean_action
        target_source = "complete_h264_preview"
    urgency = target_state.get("urgency", "unavailable")
    target_actions = target_state.get("actions") or {}
    stable_passive_table = (
        urgency in {"idle", "transition"}
        and bool(target_actions.get("game_table"))
    )
    target_missing = (
        target not in frames or not frames[target].exists()
    )
    if not source_eligible:
        result = lightweight_state(
            live_state,
            target=target,
            status="unavailable",
            reason="controller source is not production single-view eligible",
        )
    elif target_missing:
        result = lightweight_state(
            live_state,
            target=target,
            status="unavailable",
            reason=f"missing target frame: {target}",
        )
    elif urgency == "navigation" and target_actions.get("android_home"):
        result = lightweight_state(
            live_state,
            target=target,
            status="recommendation",
            reason="target game process is not in the foreground",
        )
        result["perception"] = {
            "screen": target_state.get("screen", "android_home"),
            "actions": copy.deepcopy(target_actions),
        }
        result["decision"] = {
            "status": "recommendation",
            "action": "launch_game",
            "reason": "launch the game from the verified Android home screen",
        }
    elif (
        urgency == "transition"
        and not stable_passive_table
        and not (
            set(target_state.get("active_actions") or [])
            & ACTIONABLE_TRANSITIONS
        )
    ):
        result = lightweight_state(
            live_state,
            target=target,
            status="observing",
            reason="controller reports a passive game animation",
        )
    elif urgency not in ANALYZE_URGENCIES and not stable_passive_table:
        result = lightweight_state(
            live_state,
            target=target,
            status="observing",
            reason=f"controller reports {urgency}; no local decision is required",
        )
    else:
        offered_code = None
        offered_code_source = None
        controller_event_id = live_state.get("event_id")
        if urgency == "response":
            event_context = target_state.get("event_context") or {}
            offered_code = event_context.get("response_tile")
            if offered_code is not None:
                offered_code_source = "target_stream_event"
            elif (
                round_public_memory
                and round_public_memory.get("response_event_id")
                == controller_event_id
            ):
                offered_code = round_public_memory.get(
                    "response_offered_code",
                )
                if offered_code is not None:
                    offered_code_source = "round_delta_memory"
        result = build_validation_state(
            frames,
            target=target,
            offered_code=offered_code,
            cross_view=False,
            include_full_strategy=True,
            known_self_melds=known_self_melds,
            known_self_columns=known_self_columns,
            known_self_claims=known_self_claims,
            known_hand=known_hand,
            pending_self_claim=pending_self_claim,
            source_mode="production_single_view",
            ledger_snapshot=ledger_snapshot,
        )
        if (
            urgency == "response"
            and offered_code is None
            and round_public_memory is not None
        ):
            inferred_code = infer_response_offered_code(
                round_public_memory, result,
            )
            if inferred_code is not None:
                offered_code = inferred_code
                offered_code_source = "public_count_delta"
                round_public_memory.update({
                    "response_event_id": controller_event_id,
                    "response_offered_code": inferred_code,
                })
                result = build_validation_state(
                    frames,
                    target=target,
                    offered_code=offered_code,
                    cross_view=False,
                    include_full_strategy=True,
                    known_self_melds=known_self_melds,
                    known_self_columns=known_self_columns,
                    known_self_claims=known_self_claims,
                    known_hand=known_hand,
                    pending_self_claim=pending_self_claim,
                    source_mode="production_single_view",
                    ledger_snapshot=ledger_snapshot,
                )
        elif (
            urgency == "response"
            and offered_code is not None
            and round_public_memory is not None
        ):
            round_public_memory.update({
                "response_event_id": controller_event_id,
                "response_offered_code": offered_code,
            })
        elif urgency != "response" and round_public_memory is not None:
            round_public_memory.pop("response_event_id", None)
            round_public_memory.pop("response_offered_code", None)
        result = enforce_decision_quality_gate(
            result,
            ledger_snapshot=ledger_snapshot,
        )
        confirm_repeated_degraded_discard(
            result,
            degraded_confirmation,
            controller_sequence=live_state.get("sequence"),
            controller_event_id=live_state.get("event_id"),
            ledger_snapshot=ledger_snapshot,
            target_action_event_id=target_action_event_id,
        )
        result["input"].update({
            "controller_epoch": live_state.get("controller_epoch"),
            "controller_sequence": live_state.get("sequence"),
            "controller_event_id": live_state.get("event_id"),
            "target_action_event_id": target_action_event_id,
            "target_frame_id": target_state.get("stream_frame_id"),
            "offered_code_source": offered_code_source,
        })
    result["provenance"] = {
        "mode": "production_single_view",
        "target_device": target,
        "strategy_input_devices": [target],
        "audit_only_devices": [
            device for device in live_state.get("devices", {}) if device != target
        ],
        "strategy_eligible": source_eligible and not target_missing,
        "controller_mode": controller_mode,
    }
    result["bridge"] = {
        "schema": "mayou.validation-bridge.v1",
        "controller_epoch": live_state.get("controller_epoch"),
        "controller_captured_at": live_state.get("captured_at"),
        "controller_sequence": live_state.get("sequence"),
        "decision_sequence": (
            decision_sequence
            if decision_sequence is not None
            else live_state.get("sequence")
        ),
        "controller_event_id": live_state.get("event_id"),
        "target_action_event_id": target_action_event_id,
        "target_urgency": urgency,
        "target_active_actions": target_state.get("active_actions", []),
        "target_frame_source": target_source,
        "frame_captured_at_epoch": target_state.get("frame_captured_at_epoch"),
        "target_capture_health": copy.deepcopy(
            target_state.get("capture") or {},
        ),
        "read_only": True,
    }
    return result


def should_reset_meld_memory(
    live_state: dict[str, Any], *, target: str,
) -> bool:
    target_state = live_state.get("devices", {}).get(target, {})
    actions = target_state.get("actions") or {}
    return any(
        actions.get(name)
        for name in (
            "final_score",
            "lobby",
            "ready",
            "room_released",
            "round_reveal_confirm",
            "round_settlement",
        )
    )


def update_round_public_memory(
    memory: dict[str, Any],
    state: dict[str, Any],
    *,
    confirmation_hits: int = 2,
) -> None:
    """Keep confirmed public tile counts monotonic within one round."""
    perception = state.get("perception") or {}
    signals = perception.get("strategy_signals") or {}
    raw_counts = signals.get("visible_public_counts") or {}
    if not isinstance(raw_counts, dict):
        return

    observed: dict[str, int] = {}
    for code, raw_count in raw_counts.items():
        try:
            count = int(raw_count)
        except (TypeError, ValueError):
            continue
        if (
            not isinstance(code, str)
            or code == "?"
            or count < 0
            or count > 4
        ):
            continue
        if count:
            observed[code] = count

    confirmed = memory.setdefault("public_counts", {})
    candidates = memory.setdefault("public_candidates", {})
    for code, count in observed.items():
        previous = int(confirmed.get(code, 0))
        if count <= previous:
            candidates.pop(code, None)
            continue
        candidate = candidates.get(code) or {}
        hits = (
            int(candidate.get("hits", 0)) + 1
            if int(candidate.get("count", -1)) == count
            else 1
        )
        if hits >= confirmation_hits:
            confirmed[code] = count
            candidates.pop(code, None)
        else:
            candidates[code] = {"count": count, "hits": hits}

    for code in list(candidates):
        if code not in observed:
            candidates.pop(code, None)
    memory["current_public_counts"] = observed
    memory["updated_event_id"] = (
        (state.get("bridge") or {}).get("controller_event_id")
        or (state.get("input") or {}).get("controller_event_id")
    )


def attach_round_continuity(
    state: dict[str, Any],
    memory: dict[str, Any],
    *,
    round_epoch: int,
    active: bool,
) -> None:
    """Expose bridge-owned continuity without changing strategy inputs."""
    current = memory.get("current_public_counts") or {}
    confirmed = memory.get("public_counts") or {}
    state["continuity"] = {
        "schema": "mayou.round-continuity.v1",
        "round_epoch": round_epoch,
        "active": active,
        "public_counts": dict(sorted(confirmed.items())),
        "current_public_counts": dict(sorted(current.items())),
        "public_counts_carried": any(
            int(confirmed.get(code, 0)) > int(current.get(code, 0))
            for code in confirmed
        ),
        "confirmation_hits_required": 2,
        "source": "round_monotonic_visible",
        "strategy_safe": False,
    }


def update_known_self_melds(
    known: dict[str, dict[str, Any]],
    state: dict[str, Any],
) -> None:
    perception = state.get("perception") or {}
    layouts = perception.get("meld_pile_layouts") or {}
    for seat, layout in layouts.items():
        for column in (layout or {}).get("columns", []):
            occupied_states = [
                slot.get("state")
                for slot in column.get("slots", [])
                if slot.get("state") != "empty"
            ]
            if "occluded" in occupied_states:
                continue
            visible_slots = int(column.get("visible_slots", 0))
            tiles = [
                tile for tile in column.get("visible_tiles", [])
                if (
                    tile.get("code")
                    and tile.get("code") != "?"
                    and not tile.get("ambiguous", False)
                    and float(tile.get("confidence", 0.0)) >= 0.70
                )
            ]
            tile_codes = [str(tile["code"]) for tile in tiles]
            structural_same_tile = bool(
                column.get("same_tile_group")
                or (
                    visible_slots in (3, 4)
                    and occupied_states.count("face") == 1
                    and occupied_states.count("back")
                    == visible_slots - 1
                )
            )
            covered_concealed_triplet = bool(
                visible_slots == 3
                and column.get("type_hint") == "kan_or_wei"
                and occupied_states.count("face") == 1
                and occupied_states.count("back") == 2
                and "occluded" not in occupied_states
            )
            evidence_codes: tuple[str, ...] | None = None
            evidence_same_tile = False
            evidence_source = None
            hits_required = 2
            confidence = 0.0

            if (
                visible_slots in (3, 4)
                and len(tile_codes) == visible_slots
            ):
                evidence_codes = tuple(tile_codes)
                evidence_same_tile = len(set(tile_codes)) == 1
                evidence_source = "complete_visual_group"
                confidence = min(
                    float(tile.get("confidence", 0.0))
                    for tile in tiles
                )
            elif len(tile_codes) >= 2 and len(set(tile_codes)) == 1:
                evidence_codes = (tile_codes[0],)
                evidence_same_tile = True
                evidence_source = "repeated_visible_same_code"
                confidence = min(
                    float(tile.get("confidence", 0.0))
                    for tile in tiles
                )
            elif structural_same_tile and len(tile_codes) == 1:
                evidence_codes = (tile_codes[0],)
                evidence_same_tile = True
                evidence_source = "visible_same_tile_group"
                confidence = float(tiles[0].get("confidence", 0.0))

            if evidence_codes is None and structural_same_tile:
                candidates = [
                    candidate
                    for candidate in column.get(
                        "identity_candidates", []
                    )
                    if (
                        candidate.get("code")
                        and candidate.get("code") != "?"
                        and not candidate.get("ambiguous", True)
                        and float(candidate.get("confidence", 0.0))
                        >= 0.60
                        and float(candidate.get("margin", 0.0)) >= 0.07
                    )
                ]
                if len(candidates) == 1:
                    evidence_codes = (str(candidates[0]["code"]),)
                    evidence_same_tile = True
                    evidence_source = "temporal_same_tile_candidate"
                    hits_required = 3
                    confidence = float(
                        candidates[0].get("confidence", 0.0)
                    )

            if (
                evidence_codes is None
                and covered_concealed_triplet
            ):
                # A concealed triplet exposes only one identity-bearing tile.
                # Its vertical crop is materially weaker than an ordinary hand
                # tile, so a correct face can remain below the generic 0.60
                # single-frame gate.  Do not trust that frame directly: accept
                # only the same leading candidate, at the same structural group,
                # across three independently analysed frames.  This keeps the
                # ordinary ambiguous-tile gate unchanged while allowing the
                # proven one-face/two-back group to enter the public ledger.
                candidates = [
                    candidate
                    for candidate in column.get(
                        "identity_candidates", []
                    )
                    if (
                        candidate.get("code")
                        and candidate.get("code") != "?"
                        and float(candidate.get("confidence", 0.0))
                        >= 0.50
                        and float(candidate.get("margin", 0.0)) >= 0.07
                    )
                ]
                if len(candidates) == 1:
                    evidence_codes = (str(candidates[0]["code"]),)
                    evidence_same_tile = True
                    evidence_source = (
                        "temporal_concealed_triplet_candidate"
                    )
                    hits_required = 3
                    confidence = float(
                        candidates[0].get("confidence", 0.0)
                    )

            temporal_candidate = column.get(
                "identity_resolution_candidate"
            ) or {}
            temporal_codes = tuple(
                str(code)
                for code in temporal_candidate.get("codes") or []
                if code and code != "?"
            )
            if (
                evidence_codes is None
                and visible_slots == 3
                and len(temporal_codes) == 3
            ):
                evidence_codes = temporal_codes
                evidence_same_tile = len(set(temporal_codes)) == 1
                evidence_source = "temporal_legal_candidate"
                hits_required = int(
                    temporal_candidate.get(
                        "confirmation_hits_required", 3,
                    )
                )
                confidence = float(
                    temporal_candidate.get("score", 0.0)
                )

            if evidence_codes is None:
                continue
            group_key = column.get("key")
            key = (
                str(group_key or column.get("x"))
                if seat == "self"
                else f"{seat}:{group_key or column.get('x')}"
            )
            current = known.get(key)
            signature = (
                evidence_codes,
                evidence_same_tile,
                visible_slots if not evidence_same_tile else None,
            )
            if current and current.get("candidate_signature") == signature:
                hits = int(current.get("confirmation_hits", 1)) + 1
                current.update({
                    "confidence": max(
                        float(current.get("confidence", 0.0)),
                        round(confidence, 4),
                    ),
                    "confirmation_hits": hits,
                    "confirmed": hits >= hits_required,
                    "confirmation_hits_required": hits_required,
                })
                continue
            candidate = {
                "code": (
                    evidence_codes[0] if evidence_same_tile else None
                ),
                "codes": list(evidence_codes),
                "confidence": round(confidence, 4),
                "visible_slots": visible_slots,
                "same_tile": evidence_same_tile,
                "type_hint": column.get("type_hint"),
                "source": evidence_source,
                "candidate_signature": signature,
                "confirmation_hits": 1,
                "confirmation_hits_required": hits_required,
                "confirmed": False,
            }
            if not current or not current.get("confirmed"):
                known[key] = candidate
                continue
            challenger_hits = (
                int(current.get("challenger_hits", 0)) + 1
                if current.get("challenger_signature") == signature
                else 1
            )
            if challenger_hits < hits_required:
                current.update({
                    "challenger_signature": signature,
                    "challenger_hits": challenger_hits,
                })
                continue
            known[key] = {
                **candidate,
                "confirmation_hits": challenger_hits,
                "confirmed": True,
            }


def update_known_self_columns(
    known: dict[str, dict[str, Any]],
    state: dict[str, Any],
) -> None:
    perception = state.get("perception") or {}
    hand = perception.get("hand") or {}
    if (
        int(hand.get("unknown_count", 0)) != 0
        or bool(hand.get("count_is_lower_bound"))
    ):
        return
    hand_signature = tuple(sorted(
        tile.get("code")
        for tile in hand.get("tiles", [])
        if tile.get("code")
    ))
    layout = (perception.get("meld_pile_layouts") or {}).get("self") or {}
    for column in layout.get("columns", []):
        if column.get("identity_source") in {
            "confirmed_claim",
            "temporal_column",
        }:
            continue
        tiles = column.get("visible_tiles") or []
        if not (
            int(column.get("visible_slots", 0)) == 3
            and int(column.get("face_count", 0)) == 3
            and len(tiles) == 3
            and all(
                tile.get("code")
                and float(tile.get("confidence", 0.0)) >= 0.85
                for tile in tiles
            )
        ):
            continue
        key = str(column.get("x"))
        signature = (
            hand_signature,
            tuple(tile["code"] for tile in tiles),
        )
        current = known.get(key)
        hits = (
            int(current.get("candidate_hits", 0)) + 1
            if current and current.get("candidate_signature") == signature
            else 1
        )
        known[key] = {
            "candidate_signature": signature,
            "candidate_hits": hits,
            "confirmed": hits >= 2,
            "hand_signature": hand_signature,
            "column": copy.deepcopy(column),
        }


def pending_self_claim_from_state(
    state: dict[str, Any],
) -> dict[str, Any] | None:
    """Capture the exact tiles behind a recommendation awaiting acceptance."""
    decision = state.get("decision") or {}
    action = decision.get("action")
    perception = state.get("perception") or {}
    layout = (perception.get("meld_pile_layouts") or {}).get("self") or {}
    before_column_count = int(layout.get("column_count", 0))
    controller_event_id = (
        (state.get("bridge") or {}).get("controller_event_id")
        or (state.get("input") or {}).get("controller_event_id")
    )
    if (
        decision.get("status") == "recommendation"
        and action == "choose_chi_option"
    ):
        choice = decision.get("chi_choice_decision") or {}
        selected_option = next(
            (
                option
                for option in (choice.get("ranked_options") or [])
                if (
                    option.get("selected")
                    or option.get("index") == choice.get("selected_index")
                )
            ),
            {},
        )
        offered = choice.get("offered_tile") or decision.get("code")
        support_tiles = (
            choice.get("resolved_hand_support_tiles")
            or selected_option.get("resolved_hand_support_tiles")
            or choice.get("support_tiles")
            or decision.get("support_tiles")
            or []
        )
        codes = [offered, *support_tiles]
        if (
            len(codes) == 3
            and all(
                isinstance(code, str) and code not in {"", "?"}
                for code in codes
            )
        ):
            pending = {
                "action": "chi",
                "meld_type": choice.get("meld_type"),
                "codes": codes,
                "consumed_codes": list(support_tiles),
                "before_column_count": before_column_count,
                "controller_event_id": controller_event_id,
                "selected_choice": True,
                "selected_option_index": choice.get("selected_index"),
                "bi_choice_seen": False,
            }
            ledger = state.get("ledger") or {}
            if "public_counts" in ledger:
                pending["public_counts_before"] = copy.deepcopy(
                    ledger.get("public_counts") or {},
                )
            _attach_pending_claim_identity(pending, state)
            return pending
    if (
        decision.get("status") == "recommendation"
        and action == "choose_bi_option"
    ):
        choice = decision.get("bi_choice_decision") or {}
        prior = choice.get("prior_claim") or {}
        offered = choice.get("offered_tile")
        current_codes = [offered, *(choice.get("support_tiles") or [])]
        prior_codes = prior.get("codes") or []
        if (
            len(prior_codes) == 3
            and len(current_codes) == 3
            and all(
                isinstance(code, str) and code not in {"", "?"}
                for code in [*prior_codes, *current_codes]
            )
        ):
            pending = {
                "action": "chi_chain",
                "codes": list(prior_codes),
                "consumed_codes": list(
                    prior.get("support_tiles") or prior_codes[1:]
                ),
                "claims": [
                    {
                        "action": "chi",
                        "meld_type": prior.get("meld_type"),
                        "codes": prior_codes,
                        "consumed_codes": (
                            prior.get("support_tiles")
                            or prior_codes[1:]
                        ),
                    },
                    {
                        "action": "bi",
                        "meld_type": choice.get("meld_type"),
                        "codes": current_codes,
                        "consumed_codes": current_codes,
                    },
                ],
                "before_column_count": before_column_count,
                "controller_event_id": controller_event_id,
                "selected_choice": True,
                "selected_option_index": choice.get("selected_index"),
                "bi_choice_seen": True,
            }
            ledger = state.get("ledger") or {}
            if "public_counts" in ledger:
                pending["public_counts_before"] = copy.deepcopy(
                    ledger.get("public_counts") or {},
                )
            _attach_pending_claim_identity(pending, state)
            return pending
    response = decision.get("response_decision") or {}
    if (
        decision.get("status") != "recommendation"
        or action not in {"chi", "peng"}
        or response.get("take") is not True
    ):
        return None
    if action == "chi":
        offered = response.get("offered_tile")
        support_tiles = response.get("support_tiles") or []
        codes = [offered, *support_tiles]
        consumed_codes = list(support_tiles)
    else:
        offered = response.get("tile")
        codes = [offered, offered, offered]
        consumed_codes = [offered, offered]
    if (
        len(codes) != 3
        or any(not isinstance(code, str) or code in {"", "?"} for code in codes)
    ):
        return None
    pending = {
        "action": action,
        "meld_type": response.get("meld_type"),
        "codes": codes,
        "consumed_codes": consumed_codes,
        "before_column_count": before_column_count,
        "controller_event_id": controller_event_id,
    }
    ledger = state.get("ledger") or {}
    if "public_counts" in ledger:
        pending["public_counts_before"] = copy.deepcopy(
            ledger.get("public_counts") or {},
        )
    _attach_pending_claim_identity(pending, state)
    return pending


def _meld_column_counts(state: dict[str, Any]) -> dict[str, int] | None:
    layouts = ((state.get("perception") or {}).get("meld_pile_layouts") or {})
    seats = ("self", "left", "top", "right")
    if any(
        not isinstance(layouts.get(seat), dict)
        or not isinstance(layouts[seat].get("column_count"), int)
        for seat in seats
    ):
        return None
    return {
        seat: max(0, int(layouts[seat]["column_count"]))
        for seat in seats
    }


def _attach_pending_claim_identity(
    pending: dict[str, Any],
    state: dict[str, Any],
) -> None:
    bridge = state.get("bridge") or {}
    input_state = state.get("input") or {}
    action_event_id = (
        bridge.get("target_action_event_id")
        or input_state.get("target_action_event_id")
    )
    controller_epoch = (
        bridge.get("controller_epoch")
        or input_state.get("controller_epoch")
    )
    ledger = state.get("ledger") or {}
    self_hand = ledger.get("self_hand") or {}
    meld_counts = _meld_column_counts(state)
    if isinstance(action_event_id, int):
        pending["target_action_event_id"] = action_event_id
    if isinstance(controller_epoch, str) and controller_epoch:
        pending["controller_epoch"] = controller_epoch
    if isinstance(ledger.get("round_id"), str) and ledger.get("round_id"):
        pending["ledger_round_id"] = ledger["round_id"]
    if self_hand.get("confirmed") and isinstance(self_hand.get("codes"), list):
        pending["hand_codes_before"] = sorted(
            str(code) for code in self_hand["codes"]
        )
    if meld_counts is not None:
        pending["before_meld_column_counts"] = meld_counts


def retain_pending_self_claim(
    current: dict[str, Any] | None,
    candidate: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Keep the first proof snapshot for one target action event."""
    if candidate is None:
        return current
    if current is None:
        return candidate
    current_code = (current.get("codes") or [None])[0]
    candidate_code = (candidate.get("codes") or [None])[0]
    current_identity = (
        current.get("controller_epoch"),
        current.get("ledger_round_id"),
        current.get("target_action_event_id"),
        current.get("action"),
        current_code,
    )
    candidate_identity = (
        candidate.get("controller_epoch"),
        candidate.get("ledger_round_id"),
        candidate.get("target_action_event_id"),
        candidate.get("action"),
        candidate_code,
    )
    return current if current_identity == candidate_identity else candidate


def mark_pending_bi_choice_seen(
    pending: dict[str, Any] | None,
    state: dict[str, Any],
) -> dict[str, Any] | None:
    """Latch an observed mandatory bi window into the exact claim lifecycle."""
    if not pending or pending.get("bi_choice_seen"):
        return pending
    actions = (state.get("perception") or {}).get("actions") or {}
    if not actions.get("bi_choice_popup"):
        return pending
    updated = copy.deepcopy(pending)
    updated["bi_choice_seen"] = True
    updated["bi_choice_controller_event_id"] = (
        (state.get("bridge") or {}).get("controller_event_id")
        or (state.get("input") or {}).get("controller_event_id")
    )
    updated["bi_choice_action_event_id"] = (
        (state.get("bridge") or {}).get("target_action_event_id")
        or (state.get("input") or {}).get("target_action_event_id")
    )
    return updated


def resolve_superseded_pending_self_claim(
    pending: dict[str, Any] | None,
    state: dict[str, Any],
) -> dict[str, Any] | None:
    """Prove that another seat's meld displaced a pending self claim."""
    if not pending or pending.get("action") not in {"chi", "peng"}:
        return None
    pending_event = pending.get("controller_event_id")
    pending_action_event = pending.get("target_action_event_id")
    current_event = (
        (state.get("bridge") or {}).get("controller_event_id")
        or (state.get("input") or {}).get("controller_event_id")
    )
    current_action_event = (
        (state.get("bridge") or {}).get("target_action_event_id")
        or (state.get("input") or {}).get("target_action_event_id")
    )
    current_epoch = (
        (state.get("bridge") or {}).get("controller_epoch")
        or (state.get("input") or {}).get("controller_epoch")
    )
    if (
        not isinstance(pending_event, int)
        or not isinstance(pending_action_event, int)
        or not isinstance(current_event, int)
        or not isinstance(current_action_event, int)
        or current_event <= pending_event
        or current_action_event <= pending_action_event
        or pending.get("controller_epoch") != current_epoch
    ):
        return None

    decision = state.get("decision") or {}
    actions = (state.get("perception") or {}).get("actions") or {}
    if (
        decision.get("action") in {"choose_chi_option", "choose_bi_option"}
        or any(
            actions.get(name)
            for name in (
                "chi_button",
                "peng_button",
                "pass_button",
                "chi_choice_popup",
                "bi_choice_popup",
            )
        )
    ):
        return None

    ledger = state.get("ledger") or {}
    health = ledger.get("health") or {}
    if (
        ledger.get("round_id") != pending.get("ledger_round_id")
        or ledger.get("phase") != "active"
        or not health.get("strategy_safe")
    ):
        return None
    previous_hand = sorted(
        str(code) for code in pending.get("hand_codes_before", [])
    )
    ledger_hand = ledger.get("self_hand") or {}
    current_hand = sorted(
        str(code) for code in ledger_hand.get("codes", [])
    )
    perceived_hand = (state.get("perception") or {}).get("hand") or {}
    perceived_codes = sorted(
        str(tile.get("code"))
        for tile in perceived_hand.get("tiles", [])
        if tile.get("code") not in {None, "?"}
    )
    if (
        not previous_hand
        or not ledger_hand.get("confirmed")
        or current_hand != previous_hand
        or int(perceived_hand.get("unknown_count", 0)) != 0
        or int(perceived_hand.get("count", len(perceived_codes)))
        != len(previous_hand)
        or perceived_codes != previous_hand
    ):
        return None

    before_counts = pending.get("before_meld_column_counts")
    current_counts = _meld_column_counts(state)
    if not isinstance(before_counts, dict) or current_counts is None:
        return None
    seats = ("self", "left", "top", "right")
    try:
        normalized_before = {
            seat: int(before_counts[seat])
            for seat in seats
        }
    except (KeyError, TypeError, ValueError):
        return None
    if current_counts["self"] != normalized_before["self"]:
        return None
    competing_seats = [
        seat
        for seat in seats[1:]
        if current_counts[seat] > normalized_before[seat]
    ]
    if (
        len(competing_seats) != 1
        or any(
            current_counts[seat] != normalized_before[seat]
            for seat in seats[1:]
            if seat not in competing_seats
        )
    ):
        return None

    code = str((pending.get("codes") or [None])[0] or "")
    try:
        parse(code)
    except ValueError:
        return None
    layouts = (state.get("perception") or {}).get("meld_pile_layouts") or {}
    identity_hits: dict[str, int] = {}
    for seat in competing_seats:
        columns = (layouts.get(seat) or {}).get("columns") or []
        new_columns = columns[normalized_before[seat]:]
        matching_hits = [
            sum(
                1
                for tile in column.get("visible_tiles", [])
                if (
                    tile.get("code") == code
                    and not tile.get("ambiguous", False)
                    and float(tile.get("confidence", 0.0)) >= 0.70
                )
            )
            for column in new_columns
        ]
        proven_columns = [hits for hits in matching_hits if hits >= 2]
        if len(proven_columns) != 1:
            return None
        identity_hits[seat] = proven_columns[0]
    if any(hits < 2 for hits in identity_hits.values()):
        return None

    public_before = int(
        (pending.get("public_counts_before") or {}).get(code, 0),
    )
    public_after = int((ledger.get("public_counts") or {}).get(code, 0))
    if public_after <= public_before:
        return None
    return {
        "ledger_round_id": ledger["round_id"],
        "controller_event_id": pending_event,
        "controller_action_event_id": pending_action_event,
        "confirmation_controller_event_id": current_event,
        "confirmation_action_event_id": current_action_event,
        "action": pending["action"],
        "code": code,
        "competing_seats": competing_seats,
        "competing_identity_hits": identity_hits,
        "before_meld_column_counts": normalized_before,
        "meld_column_counts": current_counts,
        "public_count_before": public_before,
        "public_count_after": public_after,
        "hand_codes_before": previous_hand,
        "hand_codes": current_hand,
    }


def promote_pending_self_claim(
    pending: dict[str, Any] | None,
    state: dict[str, Any],
    known: dict[str, dict[str, Any]],
) -> bool:
    """Confirm a pending claim once a new self meld column appears."""
    if not pending:
        return False
    perception = state.get("perception") or {}
    actions = perception.get("actions") or {}
    if actions.get("chi_choice_popup") or actions.get("bi_choice_popup"):
        return False
    layout = (perception.get("meld_pile_layouts") or {}).get("self") or {}
    before = int(pending.get("before_column_count", 0))
    current = int(layout.get("column_count", 0))
    claims = pending.get("claims")
    if not isinstance(claims, list) or not claims:
        claims = [pending]
    if current < before + len(claims):
        return False
    pending_event = pending.get("controller_event_id")
    current_event = (
        (state.get("bridge") or {}).get("controller_event_id")
        or (state.get("input") or {}).get("controller_event_id")
    )
    if (
        isinstance(pending_event, int)
        and isinstance(current_event, int)
        and current_event < pending_event
    ):
        return False
    for offset, claim in enumerate(claims):
        confirmed = {
            "confirmed": True,
            "action": claim["action"],
            "meld_type": claim.get("meld_type"),
            "codes": list(claim["codes"]),
            "consumed_codes": list(claim.get("consumed_codes") or []),
            "confirmed_event_id": current_event,
            "origin_controller_event_id": pending_event,
            "controller_action_event_id": pending.get(
                "target_action_event_id",
            ),
        }
        public_counts_before = (
            claim.get("public_counts_before")
            if "public_counts_before" in claim
            else pending.get("public_counts_before")
        )
        if public_counts_before is not None:
            confirmed["public_counts_before"] = copy.deepcopy(
                public_counts_before,
            )
        known[str(before + offset)] = confirmed
    return True


def update_known_hand(
    known: dict[str, Any],
    state: dict[str, Any],
) -> None:
    perception = state.get("perception") or {}
    hand = perception.get("hand") or {}
    quality = perception.get("quality") or {}
    tiles = [
        tile for tile in hand.get("tiles", [])
        if tile.get("code") and tile.get("code") != "?"
    ]
    detected_count = int(hand.get("count", len(tiles)))
    best_by_code: dict[str, float] = {}
    for tile in tiles:
        code = str(tile["code"])
        best_by_code[code] = max(
            best_by_code.get(code, 0.0),
            float(tile.get("confidence", 0.0)),
        )
    unsupported_low_confidence = any(
        float(tile.get("confidence", 0.0)) < 0.65
        and best_by_code.get(str(tile["code"]), 0.0) < 0.65
        for tile in tiles
    )
    if (
        not tiles
        or detected_count != len(tiles)
        or int(hand.get("unknown_count", 0)) != 0
        or bool(hand.get("count_is_lower_bound"))
        or unsupported_low_confidence
        or bool(hand.get("temporal_carried"))
        or bool(hand.get("opening_guide_recovered"))
    ):
        return
    observations = hand.get("observations") or []
    positions_confirmed = True
    if observations:
        if (
            len(observations) != detected_count
            or any(
                not observation.get("position_key")
                or observation.get("code") in {None, "?"}
                or bool(observation.get("ambiguous", False))
                for observation in observations
            )
        ):
            return
        position_evidence = known.setdefault("position_evidence", {})
        current_keys = set()
        for observation in observations:
            key = str(observation["position_key"])
            code = str(observation["code"])
            current_keys.add(key)
            current = position_evidence.get(key) or {}
            hits = (
                int(current.get("hits", 0)) + 1
                if current.get("code") == code
                else 1
            )
            position_evidence[key] = {
                "code": code,
                "hits": hits,
                "confirmed": hits >= 2,
                "confidence": float(
                    observation.get("confidence", 0.0),
                ),
                "runner_up_code": observation.get("runner_up_code"),
                "runner_up_confidence": observation.get(
                    "runner_up_confidence",
                ),
                "margin": observation.get("margin"),
            }
        positions_confirmed = all(
            position_evidence[key].get("confirmed") is True
            and position_evidence[key].get("code")
            == next(
                str(item["code"])
                for item in observations
                if str(item["position_key"]) == key
            )
            for key in current_keys
        )
    signature = tuple(sorted(tile["code"] for tile in tiles))
    if known.get("candidate_signature") == signature:
        hits = int(known.get("candidate_hits", 0)) + 1
    else:
        hits = 1
    known.update({
        "candidate_signature": signature,
        "candidate_hits": hits,
    })
    if hits < 2 or not positions_confirmed:
        return
    confidences = [float(tile.get("confidence", 0.0)) for tile in tiles]
    known.update({
        "confirmed": True,
        "signature": signature,
        "tiles": copy.deepcopy(tiles),
        "top": copy.deepcopy(hand.get("top") or []),
        "bottom": copy.deepcopy(hand.get("bottom") or []),
        "observations": copy.deepcopy(observations),
        "min_confidence": min(confidences),
        "avg_confidence": sum(confidences) / len(confidences),
    })


def _add_opening_guide_evidence(
    evidence: dict[str, dict[str, float | int]],
    code: str,
    confidence: float,
) -> None:
    current = evidence.setdefault(
        code,
        {"hits": 0, "confidence_sum": 0.0, "max_confidence": 0.0},
    )
    current["hits"] = int(current["hits"]) + 1
    current["confidence_sum"] = (
        float(current["confidence_sum"]) + confidence
    )
    current["max_confidence"] = max(
        float(current["max_confidence"]),
        confidence,
    )


def _dominant_opening_guide_code(
    position: dict[str, Any],
) -> dict[str, Any] | None:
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
        hits < OPENING_GUIDE_MIN_POSITION_HITS
        or average < OPENING_GUIDE_MIN_POSITION_CONFIDENCE
        or (second_hits and hits < second_hits * 4)
    ):
        return None
    return {
        "code": code,
        "hits": hits,
        "average_confidence": average,
        "max_confidence": float(evidence.get("max_confidence", 0.0)),
        "second_hits": second_hits,
    }


def _opening_guide_mixed_ten_frame_proof(
    state: dict[str, Any],
    top_position: dict[str, Any],
    bottom_position: dict[str, Any],
) -> dict[str, Any] | None:
    if state.get("target_device") != "V1-5":
        return None
    frame_value = (
        ((state.get("input") or {}).get("frames") or {}).get("V1-5")
    )
    if not isinstance(frame_value, str) or not frame_value:
        return None
    frame_path = Path(frame_value)
    if not frame_path.is_file():
        return None
    image = cv2.imread(str(frame_path))
    if image is None:
        return None
    templates = load_templates(str(OPENING_GUIDE_MIXED_TEN_TEMPLATE_DIR))
    if set(templates) != {"upper_10", "lower_10"}:
        return None

    results: dict[str, dict[str, Any]] = {}
    for row, position in (
        ("top", top_position),
        ("bottom", bottom_position),
    ):
        x = int(position.get("x", -1))
        y = int(position.get("y", -1))
        width = int(position.get("w", 0))
        height = int(position.get("h", 0))
        if (
            x < 0
            or y < 0
            or width <= 0
            or height <= 0
            or x + width > image.shape[1]
            or y + height > image.shape[0]
        ):
            return None
        cell = image[y:y + height, x:x + width]
        cell_result = rank_cell(cell, templates)
        glyph_result = rank_glyph(cell, templates)
        if (
            cell_result.ambiguous
            or glyph_result.ambiguous
            or cell_result.code != glyph_result.code
            or cell_result.code not in {"U10", "L10"}
            or cell_result.score
            < OPENING_GUIDE_MIXED_TEN_MIN_CELL_CONFIDENCE
            or cell_result.margin < OPENING_GUIDE_MIXED_TEN_MIN_CELL_MARGIN
            or glyph_result.score
            < OPENING_GUIDE_MIXED_TEN_MIN_GLYPH_CONFIDENCE
            or glyph_result.margin < OPENING_GUIDE_MIXED_TEN_MIN_GLYPH_MARGIN
        ):
            return None
        results[row] = {
            "code": cell_result.code,
            "cell_confidence": float(cell_result.score),
            "cell_margin": float(cell_result.margin),
            "glyph_confidence": float(glyph_result.score),
            "glyph_margin": float(glyph_result.margin),
        }
    if {results["top"]["code"], results["bottom"]["code"]} != {
        "U10",
        "L10",
    }:
        return None
    return {
        "top": results["top"],
        "bottom": results["bottom"],
        "confidence": min(
            results["top"]["cell_confidence"],
            results["top"]["glyph_confidence"],
            results["bottom"]["cell_confidence"],
            results["bottom"]["glyph_confidence"],
        ),
    }


def _record_opening_guide_mixed_ten_proof(
    memory: dict[str, Any],
    proof: dict[str, Any],
) -> None:
    signature = f"{proof['top']['code']}|{proof['bottom']['code']}"
    current = memory.setdefault("mixed_ten_pairs", {}).setdefault(
        signature,
        {
            "top_code": proof["top"]["code"],
            "bottom_code": proof["bottom"]["code"],
            "hits": 0,
            "confidence_sum": 0.0,
            "min_cell_confidence": 1.0,
            "min_cell_margin": 1.0,
            "min_glyph_confidence": 1.0,
            "min_glyph_margin": 1.0,
        },
    )
    current["hits"] = int(current["hits"]) + 1
    current["confidence_sum"] = (
        float(current["confidence_sum"]) + float(proof["confidence"])
    )
    for metric in (
        "cell_confidence",
        "cell_margin",
        "glyph_confidence",
        "glyph_margin",
    ):
        key = f"min_{metric}"
        current[key] = min(
            float(current[key]),
            float(proof["top"][metric]),
            float(proof["bottom"][metric]),
        )


def _dominant_opening_guide_mixed_ten_pair(
    memory: dict[str, Any],
) -> dict[str, Any] | None:
    ranked = sorted(
        (memory.get("mixed_ten_pairs") or {}).values(),
        key=lambda item: (
            -int(item.get("hits", 0)),
            -float(item.get("confidence_sum", 0.0)),
            str(item.get("top_code", "")),
            str(item.get("bottom_code", "")),
        ),
    )
    if not ranked:
        return None
    proof = copy.deepcopy(ranked[0])
    hits = int(proof.get("hits", 0))
    frames = int(memory.get("frames", 0))
    second_hits = (
        int(ranked[1].get("hits", 0))
        if len(ranked) > 1 else 0
    )
    average_confidence = (
        float(proof.get("confidence_sum", 0.0)) / hits
        if hits else 0.0
    )
    frame_ratio = hits / frames if frames else 0.0
    if (
        hits < OPENING_GUIDE_MIN_POSITION_HITS
        or frame_ratio < OPENING_GUIDE_MIXED_TEN_MIN_FRAME_RATIO
        or average_confidence
        < OPENING_GUIDE_MIXED_TEN_MIN_CELL_CONFIDENCE
        or (second_hits and hits < second_hits * 4)
    ):
        return None
    proof.update({
        "average_confidence": average_confidence,
        "frame_ratio": frame_ratio,
        "second_hits": second_hits,
    })
    return proof


def _opening_guide_same_stack_reference_frame_proof(
    state: dict[str, Any],
    top_position: dict[str, Any],
    bottom_position: dict[str, Any],
    inferred_code: str,
) -> dict[str, Any] | None:
    if state.get("target_device") != "V1-5" or inferred_code != "L4":
        return None
    frame_value = (
        ((state.get("input") or {}).get("frames") or {}).get("V1-5")
    )
    if not isinstance(frame_value, str) or not frame_value:
        return None
    frame_path = Path(frame_value)
    if not frame_path.is_file():
        return None
    image = cv2.imread(str(frame_path))
    if image is None:
        return None
    templates = load_templates(str(OPENING_GUIDE_SAME_STACK_REFERENCE_DIR))
    if set(templates) != {"lower_4"}:
        return None

    results: dict[str, dict[str, Any]] = {}
    for row, position in (
        ("top", top_position),
        ("bottom", bottom_position),
    ):
        x = int(position.get("x", -1))
        y = int(position.get("y", -1))
        width = int(position.get("w", 0))
        height = int(position.get("h", 0))
        if (
            x < 0
            or y < 0
            or width <= 0
            or height <= 0
            or x + width > image.shape[1]
            or y + height > image.shape[0]
        ):
            return None
        result = rank_cell(image[y:y + height, x:x + width], templates)
        if (
            result.ambiguous
            or result.code != inferred_code
            or result.score
            < OPENING_GUIDE_SAME_STACK_REFERENCE_MIN_CELL_CONFIDENCE
        ):
            return None
        results[row] = {
            "code": result.code,
            "cell_confidence": float(result.score),
            "cell_margin": float(result.margin),
        }
    return {
        "code": inferred_code,
        "top": results["top"],
        "bottom": results["bottom"],
        "confidence": min(
            results["top"]["cell_confidence"],
            results["bottom"]["cell_confidence"],
        ),
    }


def _record_opening_guide_same_stack_reference_proof(
    memory: dict[str, Any],
    top_key: str,
    bottom_key: str,
    proof: dict[str, Any],
) -> None:
    signature = f"{top_key}|{bottom_key}|{proof['code']}"
    current = memory.setdefault(
        "same_stack_references",
        {},
    ).setdefault(
        signature,
        {
            "top_position_key": top_key,
            "bottom_position_key": bottom_key,
            "code": proof["code"],
            "hits": 0,
            "confidence_sum": 0.0,
            "min_top_cell_confidence": 1.0,
            "min_bottom_cell_confidence": 1.0,
        },
    )
    current["hits"] = int(current["hits"]) + 1
    current["confidence_sum"] = (
        float(current["confidence_sum"]) + float(proof["confidence"])
    )
    current["min_top_cell_confidence"] = min(
        float(current["min_top_cell_confidence"]),
        float(proof["top"]["cell_confidence"]),
    )
    current["min_bottom_cell_confidence"] = min(
        float(current["min_bottom_cell_confidence"]),
        float(proof["bottom"]["cell_confidence"]),
    )


def _dominant_opening_guide_same_stack_reference(
    memory: dict[str, Any],
    top_key: str,
    bottom_key: str,
    code: str,
) -> dict[str, Any] | None:
    signature = f"{top_key}|{bottom_key}|{code}"
    raw = (memory.get("same_stack_references") or {}).get(signature)
    if not isinstance(raw, dict):
        return None
    proof = copy.deepcopy(raw)
    hits = int(proof.get("hits", 0))
    frames = int(memory.get("frames", 0))
    average_confidence = (
        float(proof.get("confidence_sum", 0.0)) / hits
        if hits else 0.0
    )
    frame_ratio = hits / frames if frames else 0.0
    if (
        hits < OPENING_GUIDE_MIN_POSITION_HITS
        or frame_ratio
        < OPENING_GUIDE_SAME_STACK_REFERENCE_MIN_FRAME_RATIO
        or average_confidence
        < OPENING_GUIDE_SAME_STACK_REFERENCE_MIN_CELL_CONFIDENCE
    ):
        return None
    proof.update({
        "average_confidence": average_confidence,
        "frame_ratio": frame_ratio,
    })
    return proof


def _opening_guide_burst_hand(raw: dict[str, Any]) -> dict[str, Any]:
    observations = copy.deepcopy(raw.get("observations") or [])
    known_by_row: dict[str, list[dict[str, Any]]] = {
        "top": [],
        "bottom": [],
    }
    for observation in observations:
        row = str(observation.get("row") or "")
        code = observation.get("code")
        if (
            row not in known_by_row
            or code in {None, "?"}
            or observation.get("ambiguous", False)
        ):
            continue
        known_by_row[row].append({
            "code": str(code),
            "confidence": float(observation.get("confidence", 0.0)),
            "ambiguous": False,
            "recognition_context": observation.get("context", "hand"),
            "position_key": observation.get("position_key"),
        })
    detected_count = int(
        raw.get("detected_count", len(observations)),
    )
    recognized_count = sum(len(row) for row in known_by_row.values())
    return {
        "tiles": known_by_row["top"] + known_by_row["bottom"],
        "top": known_by_row["top"],
        "bottom": known_by_row["bottom"],
        "observations": observations,
        "positions": copy.deepcopy(raw.get("positions") or {}),
        "count": detected_count,
        "recognized_count": recognized_count,
        "unknown_count": max(0, detected_count - recognized_count),
        "count_is_lower_bound": False,
    }


def ingest_opening_guide_burst(
    live_state: dict[str, Any],
    state: dict[str, Any],
    memory: dict[str, Any],
    ledger_snapshot: dict[str, Any],
    *,
    target: str,
) -> int:
    """Consume consecutive controller frames without relaxing action gates."""
    perception = state.get("perception") or {}
    input_state = state.get("input") or {}
    if not (perception.get("actions") or {}).get("discard_guide"):
        return 0
    target_state = (live_state.get("devices") or {}).get(target) or {}
    burst = target_state.get("opening_guide_burst")
    if (
        not isinstance(burst, dict)
        or burst.get("schema") != "mayou.opening-guide-burst.v1"
        or burst.get("controller_epoch")
        != input_state.get("controller_epoch")
        or burst.get("controller_action_event_id")
        != input_state.get("target_action_event_id")
    ):
        return 0
    frames = list(burst.get("frames") or [])
    if not frames or len(frames) > OPENING_GUIDE_BURST_MAX_FRAMES:
        return 0
    try:
        frame_ids = [int(item["stream_frame_id"]) for item in frames]
        captured = [float(item["captured_at_epoch"]) for item in frames]
        started_frame_id = int(burst["started_frame_id"])
    except (KeyError, TypeError, ValueError):
        return 0
    if (
        frame_ids != sorted(set(frame_ids))
        or frame_ids[0] < started_frame_id
        or captured != sorted(captured)
        or captured[-1] - captured[0]
        > OPENING_GUIDE_BURST_MAX_SPAN_SECONDS
    ):
        return 0

    frame_root = (ROOT / "runtime" / "frames").resolve()
    validated: list[tuple[int, Path]] = []
    for frame_id, item in zip(frame_ids, frames, strict=True):
        try:
            path = Path(str(item["frame"])).resolve()
            path.relative_to(frame_root)
        except (KeyError, OSError, ValueError):
            return 0
        if (
            not path.is_file()
            or not path.name.startswith(f"{target}.")
        ):
            return 0
        validated.append((frame_id, path))

    current_frame_id = input_state.get("target_frame_id")
    consumed = {
        int(token)
        for token in memory.get("burst_consumed_frame_ids") or []
    }
    consumed.update(
        int(token)
        for token in memory.get("live_frame_ids") or []
    )
    templates = hand_reader.load_templates()
    ingested = 0
    rejected = 0
    for frame_id, path in validated:
        if frame_id == current_frame_id or frame_id in consumed:
            continue
        image = cv2.imread(str(path))
        if image is None:
            rejected += 1
            continue
        consumed.add(frame_id)
        actions = detect_actions(image)
        if not actions.game_table or not actions.discard_guide:
            rejected += 1
            continue
        raw_hand = hand_reader.read_hand_image(image, templates)
        sample_perception = {
            "actions": copy.deepcopy(perception.get("actions") or {}),
            "hand": _opening_guide_burst_hand(raw_hand),
            "meld_pile_layouts": copy.deepcopy(
                perception.get("meld_pile_layouts") or {},
            ),
            "discard_piles": copy.deepcopy(
                perception.get("discard_piles") or {},
            ),
            "strategy_signals": copy.deepcopy(
                perception.get("strategy_signals") or {},
            ),
        }
        sample_perception["actions"]["discard_guide"] = True
        sample_state = {
            "target_device": target,
            "input": {
                "controller_epoch": input_state.get("controller_epoch"),
                "target_action_event_id": input_state.get(
                    "target_action_event_id",
                ),
                "target_frame_id": frame_id,
                "frames": {target: str(path)},
            },
            "perception": sample_perception,
            "decision": {"status": "needs_review", "action": None},
        }
        before = int(memory.get("frames", 0))
        recover_opening_guide_pointer_hand(
            sample_state,
            memory,
            ledger_snapshot,
        )
        if int(memory.get("frames", 0)) > before:
            ingested += 1
        else:
            rejected += 1
    memory["burst_frames_ingested"] = (
        int(memory.get("burst_frames_ingested", 0)) + ingested
    )
    memory["burst_consumed_frame_ids"] = sorted(consumed)[
        -OPENING_GUIDE_BURST_MAX_FRAMES:
    ]
    state.setdefault("bridge", {})["opening_guide_burst"] = {
        "offered_frames": len(frames),
        "ingested_frames": ingested,
        "rejected_frames": rejected,
        "total_ingested_frames": int(
            memory.get("burst_frames_ingested", 0),
        ),
        "complete": bool(burst.get("complete")),
    }
    return ingested


def record_opening_guide_live_frame(
    state: dict[str, Any],
    memory: dict[str, Any],
) -> None:
    """Prevent a later burst payload from recounting a normal analysis."""
    perception = state.get("perception") or {}
    input_state = state.get("input") or {}
    identity = (
        input_state.get("controller_epoch"),
        input_state.get("target_action_event_id"),
    )
    frame_id = input_state.get("target_frame_id")
    if (
        not (perception.get("actions") or {}).get("discard_guide")
        or memory.get("identity") != identity
        or not isinstance(frame_id, int)
        or isinstance(frame_id, bool)
    ):
        return
    frame_ids = memory.setdefault("live_frame_ids", [])
    if frame_id not in frame_ids:
        frame_ids.append(frame_id)
        del frame_ids[:-OPENING_GUIDE_BURST_MAX_FRAMES * 2]


def recover_opening_guide_pointer_hand(
    state: dict[str, Any],
    memory: dict[str, Any],
    ledger_snapshot: dict[str, Any],
) -> bool:
    """Recover one opening-guide tile from strict temporal stack proof."""
    perception = state.get("perception")
    if not isinstance(perception, dict):
        return False
    actions = perception.get("actions") or {}
    if not actions.get("discard_guide"):
        memory.clear()
        return False

    input_state = state.get("input") or {}
    controller_epoch = input_state.get("controller_epoch")
    action_event_id = input_state.get("target_action_event_id")
    identity = (controller_epoch, action_event_id)
    if (
        not isinstance(controller_epoch, str)
        or not controller_epoch
        or not isinstance(action_event_id, int)
        or isinstance(action_event_id, bool)
    ):
        return False
    if memory.get("identity") != identity:
        memory.clear()
        memory["identity"] = identity
        memory["frames"] = 0
        memory["positions"] = {}

    continuing_proof = bool(memory.get("proven"))
    ledger_phase = ledger_snapshot.get("phase")
    if (
        ledger_phase not in {"waiting", "settled"}
        and not continuing_proof
    ):
        return False
    if (
        continuing_proof
        and ledger_phase == "active"
        and sorted(
            (ledger_snapshot.get("self_hand") or {}).get("codes") or [],
        )
        != sorted(memory.get("recovered_codes") or [])
    ):
        return False
    ledger_events = list(ledger_snapshot.get("events") or [])
    boundary_index = max(
        (
            index
            for index, event in enumerate(ledger_events)
            if event.get("type") in {
                "round_settled",
                "next_round_armed",
            }
        ),
        default=-1,
    )
    current_round_events = ledger_events[boundary_index + 1:]
    if any(
        event.get("type") in {
            "self_auto_meld_applied",
            "self_claim_applied",
            "self_discard_applied",
        }
        for event in current_round_events
    ):
        return False

    decision = state.get("decision") or {}
    hand = perception.get("hand") or {}
    pile_layouts = perception.get("meld_pile_layouts") or {}
    self_layout = pile_layouts.get("self") or {}
    opponent_columns_are_back_only = all(
        all(
            int(column.get("face_count", 0)) == 0
            and not (column.get("visible_tiles") or [])
            and not column.get("identity_resolution")
            for column in (
                (pile_layouts.get(seat) or {}).get("columns") or []
            )
        )
        for seat in ("left", "top", "right")
    )
    positions = hand.get("positions") or {}
    top_positions = list(positions.get("top") or [])
    bottom_positions = list(positions.get("bottom") or [])
    observations = list(hand.get("observations") or [])
    if (
        decision.get("status") != "needs_review"
        or decision.get("action") is not None
        or int(self_layout.get("column_count", 0)) != 0
        or int(hand.get("count", 0)) != 15
        or int(hand.get("unknown_count", 0)) not in {0, 1, 2}
        or (len(top_positions), len(bottom_positions))
        not in {(5, 10), (6, 9)}
        or len(observations) != 15
    ):
        return False

    position_rows: dict[str, tuple[str, dict[str, Any]]] = {}
    for row, row_positions in (
        ("top", top_positions),
        ("bottom", bottom_positions),
    ):
        for position in row_positions:
            key = position.get("position_key")
            if not isinstance(key, str) or not key:
                return False
            position_rows[key] = (row, position)
    if len(position_rows) != 15:
        return False
    current_keys = tuple(sorted(position_rows))
    expected_keys = memory.get("position_keys")
    if expected_keys is None:
        memory["position_keys"] = current_keys
    elif tuple(expected_keys) != current_keys:
        if continuing_proof:
            return False
        preserved = {
            key: copy.deepcopy(memory[key])
            for key in (
                "identity",
                "burst_consumed_frame_ids",
                "burst_frames_ingested",
                "live_frame_ids",
            )
            if key in memory
        }
        memory.clear()
        memory.update(preserved)
        memory.update({
            "frames": 0,
            "positions": {},
            "position_keys": current_keys,
        })

    position_memory = memory.setdefault("positions", {})
    for observation in observations:
        key = observation.get("position_key")
        if key not in position_rows:
            return False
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
                "candidates": {},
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
            _add_opening_guide_evidence(
                evidence["accepted"],
                parsed_code,
                confidence,
            )
        for candidate in observation.get("candidates") or []:
            candidate_code = candidate.get("code")
            candidate_confidence = float(
                candidate.get("confidence", 0.0),
            )
            try:
                parsed_candidate = parse(str(candidate_code)).code
            except (TypeError, ValueError):
                continue
            if (
                candidate_confidence
                >= OPENING_GUIDE_MIN_OCCLUDED_CANDIDATE_CONFIDENCE
            ):
                _add_opening_guide_evidence(
                    evidence["candidates"],
                    parsed_candidate,
                    candidate_confidence,
                )
    mixed_top_key = str(top_positions[-1].get("position_key"))
    mixed_bottom_key = str(bottom_positions[-1].get("position_key"))
    mixed_top_evidence = position_memory[mixed_top_key]
    mixed_bottom_evidence = position_memory[mixed_bottom_key]
    mixed_keys = (mixed_top_key, mixed_bottom_key)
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
    current_observations = {
        str(observation.get("position_key")): observation
        for observation in observations
    }
    if len(current_unknown_keys) == 1:
        reference_bottom_key = next(iter(current_unknown_keys))
        reference_row, reference_bottom_position = position_rows[
            reference_bottom_key
        ]
        reference_bottom_evidence = position_memory[reference_bottom_key]
        reference_top_keys = [
            key for key, evidence in position_memory.items()
            if (
                evidence.get("row") == "top"
                and abs(
                    float(evidence.get("center_x", 0.0))
                    - float(
                        reference_bottom_evidence.get("center_x", 0.0),
                    )
                ) <= 3.0
            )
        ]
        if reference_row == "bottom" and len(reference_top_keys) == 1:
            reference_top_key = reference_top_keys[0]
            reference_top_position = position_rows[reference_top_key][1]
            top_observation = current_observations[reference_top_key]
            bottom_observation = current_observations[
                reference_bottom_key
            ]
            try:
                top_code = parse(str(top_observation.get("code"))).code
                bottom_best_code = parse(
                    str(bottom_observation.get("best_code")),
                ).code
            except (TypeError, ValueError):
                top_code = None
                bottom_best_code = None
            candidate_agrees = any(
                candidate.get("code") == top_code
                and float(candidate.get("confidence", 0.0))
                >= OPENING_GUIDE_MIN_OCCLUDED_CANDIDATE_CONFIDENCE
                for candidate in bottom_observation.get("candidates") or []
            )
            if (
                top_code is not None
                and top_code == bottom_best_code
                and not top_observation.get("ambiguous", False)
                and bottom_observation.get("ambiguous", False)
                and candidate_agrees
            ):
                reference_frame_proof = (
                    _opening_guide_same_stack_reference_frame_proof(
                        state,
                        reference_top_position,
                        reference_bottom_position,
                        top_code,
                    )
                )
                if reference_frame_proof is not None:
                    _record_opening_guide_same_stack_reference_proof(
                        memory,
                        reference_top_key,
                        reference_bottom_key,
                        reference_frame_proof,
                    )
    mixed_geometry = bool(
        float(mixed_bottom_evidence.get("center_x", 0.0)) >= 880.0
        and abs(
            float(mixed_top_evidence.get("center_x", 0.0))
            - float(mixed_bottom_evidence.get("center_x", 0.0))
        ) <= 3.0
    )
    mixed_pair_seen = tuple(
        memory.get("mixed_ten_occluded_keys") or (),
    )
    should_measure_mixed_pair = bool(
        mixed_geometry
        and (
            current_unknown_keys == set(mixed_keys)
            or mixed_pair_seen == mixed_keys
        )
    )
    if should_measure_mixed_pair:
        mixed_frame_proof = _opening_guide_mixed_ten_frame_proof(
            state,
            top_positions[-1],
            bottom_positions[-1],
        )
        if mixed_frame_proof is not None:
            if current_unknown_keys == set(mixed_keys):
                memory["mixed_ten_occluded_keys"] = mixed_keys
            if tuple(memory.get("mixed_ten_occluded_keys") or ()) == mixed_keys:
                _record_opening_guide_mixed_ten_proof(
                    memory,
                    mixed_frame_proof,
                )
    memory["frames"] = int(memory.get("frames", 0)) + 1
    if memory["frames"] < OPENING_GUIDE_MIN_FRAMES:
        return False

    dominant = {
        key: _dominant_opening_guide_code(evidence)
        for key, evidence in position_memory.items()
    }
    unresolved = [
        key for key in current_keys
        if dominant.get(key) is None
    ]
    current_right_guide_obscured_keys = [
        key
        for key in current_untrusted_keys
        if (
            key in position_memory
            and float(
                position_memory[key].get("center_x", 0.0),
            ) >= OPENING_GUIDE_GUIDE_OCCLUSION_MIN_CENTER_X
        )
    ]
    current_non_right_unknown_keys = [
        key
        for key in current_untrusted_keys
        if key not in current_right_guide_obscured_keys
    ]
    right_guide_hidden_key = (
        current_right_guide_obscured_keys[0]
        if len(current_right_guide_obscured_keys) == 1 else None
    )
    non_guide_partial_unresolved = [
        key for key in unresolved
        if key != right_guide_hidden_key
    ]
    visible_public_counts = (
        (perception.get("strategy_signals") or {}).get(
            "visible_public_counts",
        )
        or {}
    )
    discard_piles = perception.get("discard_piles") or {}
    no_recognized_discards = not any(
        int((discard_piles.get(seat) or {}).get("recognized_count", 0))
        for seat in ("self", "left", "top", "right")
    )
    if (
        len(unresolved) <= 2
        and len(current_right_guide_obscured_keys) == 1
        and all(
            position_memory.get(key, {}).get("row") == "top"
            for key in non_guide_partial_unresolved
        )
        and all(
            position_memory.get(key, {}).get("row") == "top"
            for key in current_non_right_unknown_keys
        )
        and opponent_columns_are_back_only
        and not visible_public_counts
        and no_recognized_discards
    ):
        trusted_position_codes = {
            key: str(proof["code"])
            for key in current_keys
            if (proof := dominant.get(key)) is not None
        }
        trusted_codes = list(trusted_position_codes.values())
        if (
            len(trusted_codes) == 15 - len(unresolved)
            and not any(
                count > DECK_COUNT_PER_KIND
                for count in Counter(trusted_codes).values()
            )
        ):
            partial_proof = {
                "type": "pointer_occluded_partial_visible_baseline",
                "controller_epoch": controller_epoch,
                "controller_action_event_id": action_event_id,
                "frames": int(memory["frames"]),
                "position_keys": list(current_keys),
                "unresolved_position_keys": list(unresolved),
                "current_unknown_position_keys": sorted(
                    current_unknown_keys,
                ),
                "current_untrusted_position_keys": sorted(
                    current_untrusted_keys,
                ),
                "right_guide_hidden_position_key": (
                    current_right_guide_obscured_keys[0]
                ),
                "trusted_position_codes": trusted_position_codes,
                "trusted_position_count": len(trusted_codes),
                "unknown_identity_metric_resolved": False,
                "strict_metric_increment": 0,
                "selected_tile_must_be_current_visible_bottom": True,
                "selected_tile_min_confidence": (
                    OPENING_GUIDE_PARTIAL_MIN_VISIBLE_CONFIDENCE
                ),
                "visible_position_min_hits": OPENING_GUIDE_MIN_POSITION_HITS,
                "burst_frames_ingested": int(
                    memory.get("burst_frames_ingested", 0),
                ),
            }
            hand["opening_guide_partial_proof"] = copy.deepcopy(
                partial_proof,
            )
            perception.setdefault("quality", {})[
                "opening_guide_partial_visible_baseline"
            ] = True
            memory["partial_proof"] = copy.deepcopy(partial_proof)
    inferred_position_sources: dict[str, str] = {}
    inferred_position_confidences: dict[str, float] = {}
    mixed_pair_proof = (
        _dominant_opening_guide_mixed_ten_pair(memory)
        if tuple(memory.get("mixed_ten_occluded_keys") or ()) == mixed_keys
        else None
    )
    if mixed_pair_proof is not None:
        mixed_codes = {
            mixed_top_key: str(mixed_pair_proof["top_code"]),
            mixed_bottom_key: str(mixed_pair_proof["bottom_code"]),
        }
        if (
            set(mixed_codes.values()) != {"U10", "L10"}
            or not mixed_geometry
        ):
            return False
        for key, code in mixed_codes.items():
            dominant[key] = {
                "code": code,
                "hits": int(mixed_pair_proof["hits"]),
                "average_confidence": OPENING_GUIDE_MIXED_TEN_CONFIDENCE,
                "max_confidence": OPENING_GUIDE_MIXED_TEN_CONFIDENCE,
                "second_hits": int(mixed_pair_proof["second_hits"]),
            }
            inferred_position_sources[key] = (
                "opening_guide_mixed_ten_reference_consensus"
            )
            inferred_position_confidences[key] = (
                OPENING_GUIDE_MIXED_TEN_CONFIDENCE
            )
        if any(dominant.get(key) is None for key in current_keys):
            return False
        proof_payload = {
            "type": "mixed_ten_reference_consensus",
            "controller_epoch": controller_epoch,
            "controller_action_event_id": action_event_id,
            "frames": int(memory["frames"]),
            "top_position_key": mixed_top_key,
            "bottom_position_key": mixed_bottom_key,
            "top_code": mixed_codes[mixed_top_key],
            "bottom_code": mixed_codes[mixed_bottom_key],
            "pair_hits": int(mixed_pair_proof["hits"]),
            "pair_frame_ratio": round(
                float(mixed_pair_proof["frame_ratio"]),
                4,
            ),
            "pair_average_confidence": round(
                float(mixed_pair_proof["average_confidence"]),
                4,
            ),
            "min_cell_confidence": round(
                float(mixed_pair_proof["min_cell_confidence"]),
                4,
            ),
            "min_cell_margin": round(
                float(mixed_pair_proof["min_cell_margin"]),
                4,
            ),
            "min_glyph_confidence": round(
                float(mixed_pair_proof["min_glyph_confidence"]),
                4,
            ),
            "min_glyph_margin": round(
                float(mixed_pair_proof["min_glyph_margin"]),
                4,
            ),
        }
    else:
        if len(unresolved) != 1:
            return False
        hidden_key = unresolved[0]
        hidden_evidence = position_memory[hidden_key]
        if hidden_evidence.get("row") != "bottom":
            return False
        aligned_top = [
            key for key, evidence in position_memory.items()
            if (
                evidence.get("row") == "top"
                and abs(
                    float(evidence.get("center_x", 0.0))
                    - float(hidden_evidence.get("center_x", 0.0))
                ) <= 3.0
                and dominant.get(key) is not None
            )
        ]
        if len(aligned_top) != 1:
            return False
        top_key = aligned_top[0]
        top_proof = dominant[top_key]
        inferred_code = str(top_proof["code"])
        standard_stack_proven = bool(
            hidden_key == bottom_positions[-1].get("position_key")
            and float(hidden_evidence.get("center_x", 0.0)) >= 880.0
            and top_key == top_positions[-1].get("position_key")
            and float(top_proof["average_confidence"])
            >= OPENING_GUIDE_MIN_STACK_CONFIDENCE
        )
        reference_stack_proof = (
            _dominant_opening_guide_same_stack_reference(
                memory,
                top_key,
                hidden_key,
                inferred_code,
            )
        )
        if not standard_stack_proven and reference_stack_proof is None:
            return False
        if (
            reference_stack_proof is not None
            and (
                str(reference_stack_proof.get("code")) != inferred_code
                or str(
                    reference_stack_proof.get("top_position_key"),
                ) != top_key
                or str(
                    reference_stack_proof.get("bottom_position_key"),
                ) != hidden_key
            )
        ):
            return False
        candidate_proof = (
            hidden_evidence.get("candidates") or {}
        ).get(inferred_code)
        if not isinstance(candidate_proof, dict):
            return False
        candidate_hits = int(candidate_proof.get("hits", 0))
        candidate_average = (
            float(candidate_proof.get("confidence_sum", 0.0))
            / candidate_hits
            if candidate_hits else 0.0
        )
        candidate_frame_ratio = candidate_hits / int(memory["frames"])
        if (
            candidate_hits < OPENING_GUIDE_MIN_POSITION_HITS
            or candidate_frame_ratio
            < OPENING_GUIDE_MIN_CANDIDATE_FRAME_RATIO
            or candidate_average
            < OPENING_GUIDE_MIN_OCCLUDED_CANDIDATE_CONFIDENCE
        ):
            return False

        inferred_confidence = OPENING_GUIDE_INFERRED_CONFIDENCE
        inferred_source = "opening_guide_same_stack_inference"
        proof_type = "same_stack_inference"
        if reference_stack_proof is not None:
            inferred_confidence = (
                OPENING_GUIDE_SAME_STACK_REFERENCE_CONFIDENCE
            )
            inferred_source = (
                "opening_guide_exact_stack_reference_consensus"
            )
            proof_type = "exact_stack_reference_consensus"
        dominant[hidden_key] = {
            "code": inferred_code,
            "hits": candidate_hits,
            "average_confidence": inferred_confidence,
            "max_confidence": inferred_confidence,
            "second_hits": 0,
        }
        inferred_position_sources[hidden_key] = inferred_source
        inferred_position_confidences[hidden_key] = inferred_confidence
        proof_payload = {
            "type": proof_type,
            "controller_epoch": controller_epoch,
            "controller_action_event_id": action_event_id,
            "frames": int(memory["frames"]),
            "hidden_position_key": hidden_key,
            "aligned_top_position_key": top_key,
            "inferred_code": inferred_code,
            "top_hits": int(top_proof["hits"]),
            "top_average_confidence": round(
                float(top_proof["average_confidence"]),
                4,
            ),
            "candidate_hits": candidate_hits,
            "candidate_frame_ratio": round(candidate_frame_ratio, 4),
            "candidate_average_confidence": round(candidate_average, 4),
        }
        if reference_stack_proof is not None:
            proof_payload.update({
                "reference_hits": int(reference_stack_proof["hits"]),
                "reference_frame_ratio": round(
                    float(reference_stack_proof["frame_ratio"]),
                    4,
                ),
                "reference_average_confidence": round(
                    float(reference_stack_proof["average_confidence"]),
                    4,
                ),
                "reference_min_top_cell_confidence": round(
                    float(
                        reference_stack_proof[
                            "min_top_cell_confidence"
                        ]
                    ),
                    4,
                ),
                "reference_min_bottom_cell_confidence": round(
                    float(
                        reference_stack_proof[
                            "min_bottom_cell_confidence"
                        ]
                    ),
                    4,
                ),
            })
    ordered_positions = top_positions + bottom_positions
    recovered_codes = [
        str(dominant[str(position["position_key"])]["code"])
        for position in ordered_positions
    ]
    if any(count > DECK_COUNT_PER_KIND for count in Counter(recovered_codes).values()):
        return False

    current_observations = {
        str(item.get("position_key")): item
        for item in observations
    }
    recovered_rows: dict[str, list[dict[str, Any]]] = {
        "top": [],
        "bottom": [],
    }
    recovered_observations = []
    confidences = []
    for position in ordered_positions:
        key = str(position["position_key"])
        proof = dominant[key]
        code = str(proof["code"])
        confidence = (
            inferred_position_confidences[key]
            if key in inferred_position_confidences
            else max(
                OPENING_GUIDE_MIN_POSITION_CONFIDENCE,
                min(1.0, float(proof["average_confidence"])),
            )
        )
        row = str(position_memory[key]["row"])
        source = inferred_position_sources.get(
            key,
            "opening_guide_position_consensus",
        )
        tile = {
            "code": code,
            "confidence": round(confidence, 4),
            "ambiguous": False,
            "recognition_context": "hand",
            "position_key": key,
            "source": source,
        }
        recovered_rows[row].append(tile)
        observation = copy.deepcopy(current_observations.get(key) or {})
        observation.update({
            "row": row,
            "position_key": key,
            "code": code,
            "best_code": code,
            "confidence": round(confidence, 4),
            "ambiguous": False,
            "context": "hand",
            "source": source,
        })
        recovered_observations.append(observation)
        recognition = position.setdefault("recognition", {})
        recognition.update({
            "code": code,
            "best_code": code,
            "confidence": round(confidence, 4),
            "ambiguous": False,
            "context": "hand",
            "source": source,
        })
        confidences.append(confidence)

    hand.update({
        "tiles": copy.deepcopy(
            recovered_rows["top"] + recovered_rows["bottom"],
        ),
        "top": copy.deepcopy(recovered_rows["top"]),
        "bottom": copy.deepcopy(recovered_rows["bottom"]),
        "observations": recovered_observations,
        "count": 15,
        "recognized_count": 15,
        "unknown_count": 0,
        "count_is_lower_bound": False,
        "opening_guide_recovered": True,
        "opening_guide_proof": proof_payload,
    })
    quality = perception.setdefault("quality", {})
    quality.update({
        "hand_min_confidence": round(min(confidences), 4),
        "hand_avg_confidence": round(
            sum(confidences) / len(confidences),
            4,
        ),
        "hand_low_confidence": (
            min(confidences) < MIN_STRATEGY_TILE_CONFIDENCE
        ),
        "hand_recognition_coverage": 1.0,
        "opening_guide_pointer_recovery": True,
    })
    memory.update({
        "proven": True,
        "recovered_codes": recovered_codes,
        "proof": proof_payload,
    })
    return True


def _opening_guide_preledger_context(
    ledger: dict[str, Any],
) -> dict[str, Any] | None:
    """Separate a new tutorial deal from the preserved prior-round ledger."""
    phase = ledger.get("phase")
    events = list(ledger.get("events") or [])
    forbidden = {
        "hand_confirmed",
        "hand_updated",
        "public_tiles_confirmed",
        "self_auto_meld_applied",
        "self_claim_applied",
        "self_discard_applied",
    }
    if phase == "waiting":
        if (
            (ledger.get("self_hand") or {}).get("confirmed")
            or (ledger.get("public_counts") or {})
            or any(event.get("type") in forbidden for event in events)
        ):
            return None
        return {
            "phase": "waiting",
            "prior_ledger_round_id": None,
        }
    if phase != "settled" or not ledger.get("awaiting_next_round"):
        return None
    boundary_index = max(
        (
            index
            for index, event in enumerate(events)
            if event.get("type") == "next_round_armed"
        ),
        default=-1,
    )
    if boundary_index < 0 or not any(
        event.get("type") == "round_settled"
        for event in events[:boundary_index]
    ):
        return None
    if any(
        event.get("type") in forbidden
        for event in events[boundary_index + 1:]
    ):
        return None
    return {
        "phase": "settled",
        "prior_ledger_round_id": ledger.get("round_id"),
        "boundary_event_index": boundary_index,
    }


def promote_opening_guide_partial_discard(
    state: dict[str, Any],
    ledger: dict[str, Any],
) -> bool:
    """Progress one opening tutorial without guessing covered identities."""
    perception = state.get("perception")
    if not isinstance(perception, dict):
        return False
    actions = perception.get("actions") or {}
    hand = perception.get("hand") or {}
    proof = hand.get("opening_guide_partial_proof") or {}
    decision = state.get("decision") or {}
    input_state = state.get("input") or {}
    preledger_context = _opening_guide_preledger_context(ledger)
    if (
        not actions.get("discard_guide")
        or proof.get("type")
        != "pointer_occluded_partial_visible_baseline"
        or int(proof.get("frames", 0)) < OPENING_GUIDE_MIN_FRAMES
        or proof.get("controller_epoch")
        != input_state.get("controller_epoch")
        or proof.get("controller_action_event_id")
        != input_state.get("target_action_event_id")
        or decision.get("status") != "needs_review"
        or decision.get("action") is not None
        or preledger_context is None
        or int(hand.get("count", 0)) != 15
        or int(hand.get("unknown_count", 0)) not in {1, 2}
    ):
        return False

    unresolved = list(proof.get("unresolved_position_keys") or [])
    current_unknown = list(
        proof.get("current_unknown_position_keys") or [],
    )
    current_untrusted = list(
        proof.get("current_untrusted_position_keys") or current_unknown,
    )
    trusted_position_codes = dict(
        proof.get("trusted_position_codes") or {},
    )
    guide_hidden_key = proof.get("right_guide_hidden_position_key")
    position_rows: dict[str, str] = {}
    positions = hand.get("positions") or {}
    for row in ("top", "bottom"):
        for position in positions.get(row) or []:
            key = position.get("position_key")
            if not isinstance(key, str) or not key:
                return False
            position_rows[key] = row
    if (
        len(position_rows) != 15
        or set(position_rows) != (
            set(trusted_position_codes) | set(unresolved)
        )
        or len(unresolved) > 2
        or any(
            position_rows.get(key) != "top"
            for key in unresolved
            if key != guide_hidden_key
        )
        or len(current_untrusted) not in {1, 2}
        or int(hand.get("unknown_count", 0)) != len(current_unknown)
        or guide_hidden_key not in current_untrusted
        or any(
            position_rows.get(key) != "top"
            for key in current_untrusted
            if key != guide_hidden_key
        )
    ):
        return False

    trusted_codes = list(trusted_position_codes.values())
    if (
        len(trusted_codes) != 15 - len(unresolved)
        or any(
            count > DECK_COUNT_PER_KIND
            for count in Counter(trusted_codes).values()
        )
    ):
        return False
    visible_public_counts = (
        (perception.get("strategy_signals") or {}).get(
            "visible_public_counts",
        )
        or {}
    )
    if (
        visible_public_counts
        or (
            preledger_context["phase"] == "waiting"
            and (ledger.get("public_counts") or {})
        )
    ):
        return False

    pile_layouts = perception.get("meld_pile_layouts") or {}
    if not all(
        all(
            int(column.get("face_count", 0)) == 0
            and not (column.get("visible_tiles") or [])
            and not column.get("identity_resolution")
            for column in (
                (pile_layouts.get(seat) or {}).get("columns") or []
            )
        )
        for seat in ("left", "top", "right")
    ):
        return False

    bottom_positions = list(positions.get("bottom") or [])
    observations = {
        str(observation.get("position_key")): observation
        for observation in hand.get("observations") or []
        if observation.get("position_key")
    }
    if len(bottom_positions) not in {9, 10} or len(observations) != 15:
        return False
    safe_rows = []
    for index, position in enumerate(bottom_positions):
        key = position.get("position_key")
        tile = observations.get(str(key)) or {}
        code = tile.get("code")
        confidence = float(tile.get("confidence", 0.0))
        point = (
            int(position.get("x", 0) + position.get("w", 0) / 2),
            int(position.get("y", 0) + position.get("h", 0) / 2),
        )
        if (
            key in unresolved
            or key in current_untrusted
            or code in {None, "?"}
            or bool(tile.get("ambiguous", False))
            or trusted_position_codes.get(str(key)) != str(code)
            or confidence < OPENING_GUIDE_PARTIAL_MIN_VISIBLE_CONFIDENCE
            or not (200 <= point[0] <= 950 and 610 <= point[1] <= 710)
        ):
            continue
        safe_rows.append((index, str(code), confidence, point, str(key)))
    if not safe_rows:
        return False

    viewer = (
        (state.get("multiview") or {}).get("viewers", {}).get(
            state.get("target_device"),
        )
    )
    if not isinstance(viewer, dict):
        return False
    snapshot = copy.deepcopy(perception)
    snapshot_viewer = copy.deepcopy(viewer)
    for opponent in (
        snapshot_viewer.get("opponents") or {}
    ).values():
        groups = [
            group
            for group in opponent.get("groups") or []
            if (
                group.get("code") not in {None, "?"}
                and group.get("identity_source") != "unknown"
            )
        ]
        opponent["groups"] = groups
        opponent["group_count"] = len(groups)
    snapshot_hand = snapshot.setdefault("hand", {})
    snapshot_hand["tiles"] = [
        {
            "code": code,
            "confidence": 1.0,
            "source": "opening_guide_temporal_position_consensus",
        }
        for code in trusted_codes
    ]
    snapshot_hand["count"] = len(trusted_codes)
    snapshot_hand["recognized_count"] = len(trusted_codes)
    snapshot_hand["unknown_count"] = 0
    snapshot_hand["count_is_lower_bound"] = False
    snapshot_hand["temporal_carried"] = False
    safe_codes = list(dict.fromkeys(row[1] for row in safe_rows))
    try:
        strategy = recommend_live_discard(
            snapshot,
            snapshot_viewer,
            visible_public_counts={},
            candidate_codes=safe_codes,
        )
    except (KeyError, TypeError, ValueError):
        return False
    best_code = strategy.get("best_code")
    matching_rows = [row for row in safe_rows if row[1] == best_code]
    if not matching_rows:
        return False
    index, code, confidence, point, position_key = max(
        matching_rows,
        key=lambda row: row[2],
    )
    selected_proof = copy.deepcopy(proof)
    selected_proof.update({
        "selected_position_key": position_key,
        "selected_code": code,
        "selected_confidence": round(confidence, 4),
        "candidate_codes": safe_codes,
        "prior_ledger_round_id": preledger_context.get(
            "prior_ledger_round_id",
        ),
        "preledger_phase": preledger_context["phase"],
    })
    state["decision"] = {
        "status": "recommendation",
        "action": "discard",
        "point": point,
        "code": code,
        "confidence": round(confidence, 2),
        "strategy_ready": True,
        "decision_mode": "opening_guide_partial_visible_baseline",
        "bottom_index": index,
        "hand_codes": trusted_codes,
        "hand_quality": {
            "strategy_ready": True,
            "strict_strategy_ready": False,
            "opening_guide_partial_visible_baseline": True,
            "recognized_count": len(trusted_codes),
            "unknown_count": len(current_untrusted),
            "threshold": OPENING_GUIDE_PARTIAL_MIN_VISIBLE_CONFIDENCE,
        },
        "ranked_options": copy.deepcopy(
            strategy.get("ranked_options") or [],
        ),
        "strategy": {
            "selection_policy": (
                "opening_guide_temporal_visible_bottom_only"
            ),
            "partial": strategy,
            "candidate_evaluation": {
                "mode": "unambiguous_visible_bottom_only",
                "candidate_codes": safe_codes,
                "unresolved_position_keys": unresolved,
                "current_unknown_position_keys": current_unknown,
                "current_untrusted_position_keys": current_untrusted,
            },
        },
        "opening_guide_partial_proof": selected_proof,
        "ledger_revision": ledger.get("revision"),
        "prior_ledger_round_id": preledger_context.get(
            "prior_ledger_round_id",
        ),
        "counter_mode": "opening-guide-known-information-baseline",
        "reason": (
            "same-event opening-guide burst proves 15 stable physical "
            "slots while pointer-covered identities remain unresolved; "
            "strategy uses the "
            "trusted partial hand and can drag only a current >=0.75 "
            "unambiguous visible bottom tile"
        ),
    }
    return True


def decision_signature(state: dict[str, Any]) -> str:
    decision = state.get("decision", {})
    stable = {
        "status": decision.get("status"),
        "action": decision.get("action"),
        "code": decision.get("code"),
        "hand_codes": decision.get("hand_codes", []),
        "active_actions": (
            (state.get("perception") or {}).get("actions", {})
        ),
    }
    return json.dumps(stable, ensure_ascii=True, sort_keys=True)


def update_metrics(
    metrics: dict[str, Any], state: dict[str, Any],
) -> dict[str, Any]:
    total = int(metrics.get("processed", 0)) + 1
    previous_latency = float(metrics.get("average_latency_ms", 0.0))
    latency = float(state["latency_ms"]["total"])
    decision_status = state["decision"]["status"]
    analyzed = decision_status in {
        "recommendation", "needs_review", "terminal", "error",
    }
    analyzed_total = int(metrics.get("analyzed", 0)) + analyzed
    previous_analyzed_latency = float(
        metrics.get("average_analyzed_latency_ms", 0.0)
    )
    action = state["decision"].get("action") or "none"
    action_counts = dict(metrics.get("recommendations_by_action", {}))
    if decision_status == "recommendation":
        action_counts[action] = int(action_counts.get(action, 0)) + 1
    return {
        "schema": "mayou.validation-metrics.v1",
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "target_device": state["target_device"],
        "processed": total,
        "recommendations": int(metrics.get("recommendations", 0))
        + (decision_status == "recommendation"),
        "needs_review": int(metrics.get("needs_review", 0))
        + (decision_status == "needs_review"),
        "unavailable": int(metrics.get("unavailable", 0))
        + (decision_status == "unavailable"),
        "average_latency_ms": round(
            (previous_latency * (total - 1) + latency) / total, 2,
        ),
        "analyzed": analyzed_total,
        "average_analyzed_latency_ms": round(
            (
                previous_analyzed_latency * (analyzed_total - 1) + latency
            ) / analyzed_total,
            2,
        ) if analyzed else round(previous_analyzed_latency, 2),
        "max_analyzed_latency_ms": round(
            max(float(metrics.get("max_analyzed_latency_ms", 0.0)), latency)
            if analyzed else float(metrics.get("max_analyzed_latency_ms", 0.0)),
            2,
        ),
        "recommendations_by_action": action_counts,
        "last_sequence": state.get("bridge", {}).get("controller_sequence"),
        "last_status": decision_status,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=SINGLE_DEVICE_NAMES, default="V1-5")
    parser.add_argument(
        "--strategy-variant",
        choices=SUPPORTED_STRATEGY_VARIANTS,
        default=RULES_STRATEGY_VARIANT,
    )
    parser.add_argument("--live-state", default="runtime/live_state.json")
    parser.add_argument("--out", default="runtime/validation/live.json")
    parser.add_argument(
        "--metrics", default="runtime/validation/live-metrics.json",
    )
    parser.add_argument(
        "--history-dir", default="runtime/validation/live-history",
    )
    parser.add_argument(
        "--claim-memory", default="runtime/validation/claim-memory.json",
    )
    parser.add_argument(
        "--ledger-dir", default="runtime/ledger",
    )
    parser.add_argument(
        "--execution-receipts-dir",
        default="runtime/validation/execution-receipts",
    )
    parser.add_argument(
        "--execution-state",
        default="runtime/validation/execution-state.json",
    )
    parser.add_argument(
        "--display-dir", default="runtime/validation/display",
    )
    parser.add_argument(
        "--room-manager-state", default="runtime/room_manager.json",
    )
    parser.add_argument("--room-manager-max-age", type=float, default=10.0)
    parser.add_argument("--preview-state")
    parser.add_argument("--preview-max-age", type=float, default=8.0)
    parser.add_argument("--poll", type=float, default=0.1)
    parser.add_argument(
        "--idle-heartbeat-seconds",
        type=float,
        default=DEFAULT_IDLE_HEARTBEAT_SECONDS,
    )
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    configure_default_strategy_variant(args.strategy_variant)
    if not args.once and not acquire_bridge_mutex(args.target):
        print(f"Validation bridge already running for {args.target}; exit.")
        return 2

    live_path = ROOT / args.live_state
    out_path = ROOT / args.out
    metrics_path = ROOT / args.metrics
    history_dir = ROOT / args.history_dir
    claim_memory_path = ROOT / args.claim_memory
    ledger_root = ROOT / args.ledger_dir
    receipt_dir = ROOT / args.execution_receipts_dir
    execution_state_path = ROOT / args.execution_state
    display_dir = ROOT / args.display_dir
    room_manager_state_path = ROOT / args.room_manager_state
    preview_state_path = Path(args.preview_state) if args.preview_state else None
    if preview_state_path is not None and not preview_state_path.is_absolute():
        preview_state_path = ROOT / preview_state_path
    last_input_key = None
    last_saved_signature = None
    known_self_melds: dict[str, dict[str, Any]] = {}
    known_self_columns: dict[str, dict[str, Any]] = {}
    known_self_claims = load_claim_memory(
        claim_memory_path, target=args.target,
    )
    known_hand: dict[str, Any] = {}
    opening_guide_confirmation: dict[str, Any] = {}
    round_start_tenpai_confirmation: dict[str, Any] = {}
    degraded_confirmation: dict[str, Any] = {}
    compact_claim_confirmation: dict[str, Any] = {}
    conservation_hand_confirmation: dict[str, Any] = {}
    auto_meld_confirmation: dict[str, Any] = {}
    pending_self_claim: dict[str, Any] | None = None
    round_public_memory: dict[str, Any] = {}
    round_epoch = 0
    round_active = False
    ledger = RoundLedger(target=args.target, root=ledger_root)
    metrics = read_json(metrics_path) if metrics_path.exists() else {}
    last_publish_at = 0.0

    try:
        while True:
            if not live_path.exists():
                if args.once:
                    raise FileNotFoundError(live_path)
                time.sleep(args.poll)
                continue
            live_state = read_json(live_path)
            reset_round = should_reset_meld_memory(
                live_state, target=args.target,
            )
            if reset_round:
                round_active = False
                round_public_memory.clear()
                known_self_melds.clear()
                known_self_columns.clear()
                if known_self_claims:
                    known_self_claims.clear()
                    save_claim_memory(
                        claim_memory_path,
                        target=args.target,
                        known_self_claims=known_self_claims,
                    )
                known_hand.clear()
                opening_guide_confirmation.clear()
                round_start_tenpai_confirmation.clear()
                degraded_confirmation.clear()
                compact_claim_confirmation.clear()
                conservation_hand_confirmation.clear()
                auto_meld_confirmation.clear()
                pending_self_claim = None
            elif not round_active:
                round_epoch += 1
                round_active = True
            sequence = live_state.get("sequence")
            target_state = live_state.get("devices", {}).get(args.target, {})
            target_frame_id = (
                target_state.get("stream_frame_id")
                or live_state.get("target_frame_id")
                or sequence
            )
            clean_target_frame = (
                usable_clean_preview(
                    preview_state_path,
                    target=args.target,
                    max_age=args.preview_max_age,
                )
                if preview_state_path is not None
                else None
            )
            preview_version = (
                preview_state_path.stat().st_mtime_ns
                if clean_target_frame is not None
                and preview_state_path is not None
                else None
            )
            input_key = (target_frame_id, preview_version)
            if input_key == last_input_key:
                if args.once:
                    return 0
                now = time.time()
                if now - last_publish_at >= args.idle_heartbeat_seconds:
                    heartbeat = idle_heartbeat_state(
                        live_state,
                        target=args.target,
                        target_frame_id=target_frame_id,
                        ledger_snapshot=ledger.snapshot(),
                        execution_state_path=execution_state_path,
                    )
                    room_context = read_active_room_context(
                        room_manager_state_path,
                        max_age=args.room_manager_max_age,
                    )
                    if room_context is not None:
                        heartbeat["room_context"] = room_context
                    atomic_write_json(out_path, heartbeat)
                    last_publish_at = now
                    print(
                        f"{sequence} {args.target} unavailable None None "
                        "idle-heartbeat",
                        flush=True,
                    )
                time.sleep(args.poll)
                continue
            try:
                decision_sequence = (
                    f"{sequence}:{preview_version}"
                    if preview_version is not None else sequence
                )
                state = process_live_state(
                    live_state,
                    target=args.target,
                    clean_target_frame=clean_target_frame,
                    decision_sequence=decision_sequence,
                    known_self_melds=known_self_melds,
                    known_self_columns=known_self_columns,
                    known_self_claims=known_self_claims,
                    known_hand=known_hand,
                    degraded_confirmation=degraded_confirmation,
                    pending_self_claim=pending_self_claim,
                    round_public_memory=round_public_memory,
                    ledger_snapshot=ledger.snapshot(),
                )
                ingest_opening_guide_burst(
                    live_state,
                    state,
                    opening_guide_confirmation,
                    ledger.snapshot(),
                    target=args.target,
                )
                recover_opening_guide_pointer_hand(
                    state,
                    opening_guide_confirmation,
                    ledger.snapshot(),
                )
                record_opening_guide_live_frame(
                    state,
                    opening_guide_confirmation,
                )
                recover_round_start_tenpai_badge_hand(
                    state,
                    round_start_tenpai_confirmation,
                    ledger.snapshot(),
                    controller_sequence=decision_sequence,
                )
                pending_self_claim = mark_pending_bi_choice_seen(
                    pending_self_claim,
                    state,
                )
                superseded_claim = resolve_superseded_pending_self_claim(
                    pending_self_claim, state,
                )
                recorded_supersession = False
                if superseded_claim is not None:
                    resolution_key = (
                        f"{superseded_claim['ledger_round_id']}:"
                        f"{superseded_claim['controller_event_id']}:"
                        f"{superseded_claim['controller_action_event_id']}:"
                        f"{superseded_claim['action']}:"
                        f"{superseded_claim['code']}"
                    )
                    recorded_supersession = ledger.record_self_claim_superseded(
                        superseded_claim,
                        source_key=(
                            "claim-superseded:"
                            f"{superseded_claim['confirmation_controller_event_id']}"
                        ),
                        resolution_key=resolution_key,
                    )
                    pending_self_claim = None
                promoted_claim = (
                    False
                    if superseded_claim is not None
                    else promote_pending_self_claim(
                        pending_self_claim, state, known_self_claims,
                    )
                )
                if promoted_claim:
                    save_claim_memory(
                        claim_memory_path,
                        target=args.target,
                        known_self_claims=known_self_claims,
                    )
                applied_claims = apply_confirmed_claims_for_event(
                    ledger, known_self_claims, state,
                )
                applied_discards = apply_confirmed_discard_receipts(
                    ledger, receipt_dir, state,
                )
                if (
                    recorded_supersession
                    or promoted_claim
                    or applied_claims
                    or applied_discards
                ):
                    state = process_live_state(
                        live_state,
                        target=args.target,
                        clean_target_frame=clean_target_frame,
                        decision_sequence=decision_sequence,
                        known_self_melds=known_self_melds,
                        known_self_columns=known_self_columns,
                        known_self_claims=known_self_claims,
                        known_hand=known_hand,
                        degraded_confirmation=degraded_confirmation,
                        pending_self_claim=pending_self_claim,
                        round_public_memory=round_public_memory,
                        ledger_snapshot=ledger.snapshot(),
                    )
                    ingest_opening_guide_burst(
                        live_state,
                        state,
                        opening_guide_confirmation,
                        ledger.snapshot(),
                        target=args.target,
                    )
                    recover_opening_guide_pointer_hand(
                        state,
                        opening_guide_confirmation,
                        ledger.snapshot(),
                    )
                    record_opening_guide_live_frame(
                        state,
                        opening_guide_confirmation,
                    )
                    recover_round_start_tenpai_badge_hand(
                        state,
                        round_start_tenpai_confirmation,
                        ledger.snapshot(),
                        controller_sequence=decision_sequence,
                    )
                    if promoted_claim or recorded_supersession:
                        pending_self_claim = None
                next_pending_claim = pending_self_claim_from_state(state)
                pending_self_claim = retain_pending_self_claim(
                    pending_self_claim,
                    next_pending_claim,
                )
                update_known_self_melds(known_self_melds, state)
                update_known_self_columns(known_self_columns, state)
                update_known_hand(known_hand, state)
                update_round_public_memory(round_public_memory, state)
            except Exception as exc:
                state = lightweight_state(
                    live_state,
                    target=args.target,
                    status="error",
                    reason=f"validation pipeline failed: {exc}",
                )
                state["bridge"] = {
                    "schema": "mayou.validation-bridge.v1",
                    "controller_sequence": sequence,
                    "target_urgency": live_state.get("devices", {}).get(
                        args.target, {}
                    ).get("urgency", "unavailable"),
                    "read_only": True,
                    "error": repr(exc),
                }
                state["provenance"] = {
                    "mode": "production_single_view",
                    "target_device": args.target,
                    "strategy_input_devices": [args.target],
                    "audit_only_devices": [
                        device for device in DEVICE_ORDER
                        if device != args.target
                    ],
                    "strategy_eligible": False,
                }
            state.setdefault("input", {})["target_frame_id"] = target_frame_id
            room_context = read_active_room_context(
                room_manager_state_path,
                max_age=args.room_manager_max_age,
            )
            if room_context is not None:
                state["room_context"] = room_context
            state["account_context"] = account_context(args.target)
            ledger_state = ledger.observe(state)
            if reconcile_conservation_proven_discard(ledger, state):
                ledger_state = ledger.snapshot()
            if reconcile_conservation_proven_hand(
                ledger,
                state,
                conservation_hand_confirmation,
                controller_sequence=sequence,
            ):
                ledger_state = ledger.snapshot()
            promote_conservation_reconciled_discard(
                state, ledger_state,
            )
            state["ledger"] = ledger_state
            state["state_revision"] = (
                f"{target_frame_id}:{ledger_state.get('revision')}"
            )
            enforce_ledger_strategy_gate(state, ledger_state)
            if reconcile_confirmed_auto_meld(
                ledger,
                state,
                auto_meld_confirmation,
                controller_sequence=sequence,
            ):
                ledger_state = ledger.snapshot()
                state["ledger"] = ledger_state
                state["state_revision"] = (
                    f"{target_frame_id}:{ledger_state.get('revision')}"
                )
            recover_claim_ledger_discard(state, ledger_state)
            confirm_compact_claim_ledger_discard(
                state,
                ledger_state,
                compact_claim_confirmation,
                controller_sequence=sequence,
            )
            recover_initial_ledger_occluded_discard(
                state, ledger_state,
            )
            recover_ledger_chi_choice(state, ledger_state)
            enforce_ledger_strategy_gate(state, ledger_state)
            promote_opening_guide_partial_discard(
                state, ledger_state,
            )
            attach_round_continuity(
                state,
                round_public_memory,
                round_epoch=round_epoch,
                active=round_active and not reset_round,
            )
            state["execution"] = read_execution_context(
                execution_state_path,
                state,
                target=args.target,
            )
            publish_display_frame(
                state,
                target=args.target,
                display_dir=display_dir,
            )
            attach_snapshot_contract(state)
            promote_pass_only_recovery(state)
            atomic_write_json(out_path, state)
            last_publish_at = time.time()
            metrics = update_metrics(metrics, state)
            atomic_write_json(metrics_path, metrics)

            signature = decision_signature(state)
            decision_status = state["decision"]["status"]
            if (
                decision_status in {"recommendation", "needs_review", "terminal"}
                and signature != last_saved_signature
            ):
                history_sequence = str(
                    state.get("bridge", {}).get("decision_sequence", sequence)
                ).replace(":", "-")
                history_path = history_dir / (
                    f"{history_sequence}-{args.target}.json"
                )
                history_state = archive_history_frames(
                    state,
                    history_dir=history_dir,
                    sequence=sequence,
                )
                atomic_write_json(history_path, history_state)
                last_saved_signature = signature
            last_input_key = input_key
            print(
                f"{sequence} {args.target} {decision_status} "
                f"{state['decision'].get('action')} "
                f"{state['decision'].get('code')} "
                f"{state['latency_ms']['total']:.0f}ms",
                flush=True,
            )
            if args.once:
                return 0
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
