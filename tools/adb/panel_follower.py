#!/usr/bin/env python3
"""Execute one target device strictly from the auxiliary panel JSON."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.adb.game_commands import (
    ANNOUNCEMENT_CLOSE_POINT,
    BAOJING_CONFIRM_POINT,
    CHI_POINT,
    BEANS_POPUP_CLOSE_POINT,
    CONFIRM_POINT,
    discard_drag_target,
    GAME_LAUNCH_POINT,
    HU_POINT,
    PASS_POINT,
    PENG_POINT,
    PERMISSION_DENY_POINT,
    PERMISSION_GUIDANCE_CONFIRM_POINT,
    PLAYER_INFO_CLOSE_POINT,
    POPUP_CONFIRM_POINT,
    READY_POINT,
    ROOM_ERROR_CONFIRM_POINT,
    SUBMIT_SELECTED_POINT,
    PROMOTION_CLOSE_POINT,
    VICTORY_BACK_POINT,
    WELFARE_CLOSE_POINT,
    command_pending,
    write_command,
)
from src.state.operation_mode import (
    actions_allowed as operation_actions_allowed,
    set_operation_mode,
)


ACTION_POINTS = {
    "hu": HU_POINT,
    "peng": PENG_POINT,
    "chi": CHI_POINT,
    "pass": PASS_POINT,
    "ready": READY_POINT,
    "submit": SUBMIT_SELECTED_POINT,
    "final_back": VICTORY_BACK_POINT,
    "close_player_info": PLAYER_INFO_CLOSE_POINT,
    "close_beans": BEANS_POPUP_CLOSE_POINT,
    "close_welfare": WELFARE_CLOSE_POINT,
    "deny_permission": PERMISSION_DENY_POINT,
    "confirm_permission_guidance": PERMISSION_GUIDANCE_CONFIRM_POINT,
    "close_announcement": ANNOUNCEMENT_CLOSE_POINT,
    "close_promotion": PROMOTION_CLOSE_POINT,
    "launch_game": GAME_LAUNCH_POINT,
    "confirm_room_error": ROOM_ERROR_CONFIRM_POINT,
    "confirm_baojing": BAOJING_CONFIRM_POINT,
}

ACTION_VISIBILITY_FLAGS = {
    "hu": "hu_button",
    "peng": "peng_button",
    "chi": "chi_button",
    "pass": "pass_button",
    "ready": "ready",
    "confirm_baojing": "baojing_confirm",
}

RECOGNITION_DEPENDENT_ACTIONS = {
    "discard", "hu", "peng", "chi", "pass",
    "choose_chi_option", "choose_bi_option",
}
SUPPORTED_ACTIONS = {
    *ACTION_POINTS,
    "discard",
    "confirm",
    "back",
    "choose_chi_option",
    "choose_bi_option",
}
PEER_CLAIM_SUPERSESSION_SECONDS = 15.0
CLAIM_RESOLUTION_MAX_SECONDS = 120.0


def controller_action_event_id(state: dict) -> int | None:
    bridge = state.get("bridge") or {}
    input_state = state.get("input") or {}
    value = (
        bridge.get("target_action_event_id")
        if bridge.get("target_action_event_id") is not None
        else input_state.get("target_action_event_id")
        if input_state.get("target_action_event_id") is not None
        else bridge.get("controller_event_id")
    )
    return (
        value
        if isinstance(value, int) and not isinstance(value, bool)
        else None
    )


def controller_event_id(state: dict) -> int | None:
    bridge = state.get("bridge") or {}
    input_state = state.get("input") or {}
    value = (
        bridge.get("controller_event_id")
        if bridge.get("controller_event_id") is not None
        else input_state.get("controller_event_id")
    )
    return (
        value
        if isinstance(value, int) and not isinstance(value, bool)
        else None
    )


def controller_epoch(state: dict) -> str:
    bridge = state.get("bridge") or {}
    input_state = state.get("input") or {}
    value = (
        bridge.get("controller_epoch")
        if bridge.get("controller_epoch") is not None
        else input_state.get("controller_epoch")
    )
    return value if isinstance(value, str) and value else "legacy"


def room_manager_allows_gameplay(path: Path, *, max_age: float = 10.0) -> bool:
    try:
        if time.time() - path.stat().st_mtime > max_age:
            return True
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    return state.get("stage") == "monitoring"


def action_is_allowed(action: str, allowed: list[str] | None) -> bool:
    return allowed is None or action in allowed


def terminal_should_exit(status: str | None, hold_final_score: bool) -> bool:
    return status == "terminal" and not hold_final_score


def command_for_decision(state: dict, target: str) -> tuple[str, str] | None:
    if state.get("target_device") != target:
        return None
    decision = state.get("decision", {})
    if decision.get("status") != "recommendation":
        return None
    action = decision.get("action")
    event_id = controller_action_event_id(state)
    if action in {"choose_chi_option", "choose_bi_option"}:
        point = decision.get("point")
        if event_id is None or not point or len(point) != 2:
            return None
        choice_flag = (
            "chi_choice_popup"
            if action == "choose_chi_option"
            else "bi_choice_popup"
        )
        line = (
            f"tapchoiceeventfast {target} {choice_flag} {event_id} "
            f"{point[0]} {point[1]}"
        )
        return action, line
    if action == "discard":
        hand_quality = decision.get("hand_quality") or {}
        if (
            decision.get("strategy_ready") is not True
            or hand_quality.get("strategy_ready") is not True
        ):
            return None
        point = decision.get("point")
        if event_id is None or not point or len(point) != 2:
            return None
        target_point = discard_drag_target(point)
        line = (
            f"swipeactionfast {target} discard_guide {event_id} "
            f"{point[0]} {point[1]} "
            f"{target_point[0]} {target_point[1]} 450"
        )
        return "discard", line
    if action == "confirm":
        actions = (state.get("perception") or {}).get("actions", {})
        visibility_flag, point = (
            ("round_reveal_confirm", SUBMIT_SELECTED_POINT)
            if actions.get("round_reveal_confirm")
            else ("center_popup_confirm", POPUP_CONFIRM_POINT)
            if actions.get("center_popup_confirm")
            else ("confirm_button", CONFIRM_POINT)
        )
        line = (
            f"tapactioneventfast {target} {visibility_flag} {event_id} "
            f"{point[0]} {point[1]}"
            if event_id is not None
            else f"tapfast {target} {point[0]} {point[1]}"
        )
        return action, line
    if action == "back":
        return action, f"key {target} 4"
    if action == "deny_permission":
        return action, f"key {target} 4"
    point = ACTION_POINTS.get(action)
    if point is None:
        return None
    visibility_flag = ACTION_VISIBILITY_FLAGS.get(action)
    if visibility_flag is not None:
        if event_id is None:
            return None
        operation = (
            f"tapactioneventfast {target} {visibility_flag} {event_id} "
        )
        return (
            action,
            f"{operation}{point[0]} {point[1]}",
        )
    return action, f"tapfast {target} {point[0]} {point[1]}"


def recognition_consensus_key(state: dict) -> str | None:
    """Describe a recognition-dependent decision across consecutive frames."""
    decision = state.get("decision") or {}
    action = decision.get("action")
    if (
        decision.get("status") != "recommendation"
        or action not in RECOGNITION_DEPENDENT_ACTIONS
    ):
        return None
    pass_only_recovery = (
        decision.get("decision_mode") == "guarded_pass_only_recovery"
        and decision.get("pass_only_recovery_eligible") is True
    )
    hand_codes = [] if pass_only_recovery else (
        decision.get("hand_codes") or [
            item.get("code")
            for item in ((state.get("perception") or {}).get("hand") or {}).get(
                "tiles", []
            )
            if item.get("code")
        ]
    )
    # A discard can be independently proven by a strict full-hand frame and by
    # the already-confirmed round ledger with a temporarily degraded visual
    # frame.  Requiring the proof-path label itself to match discards two
    # agreeing samples and can leave a moving guide-hand overlay on screen until
    # the watchdog fires.  The event id, selected code, and exact trusted hand
    # multiset remain mandatory.  Claim/response modes retain their existing
    # mode-specific consensus because their proof paths are not interchangeable.
    consensus_mode = None if action == "discard" else decision.get(
        "decision_mode",
    )
    return json.dumps(
        {
            "action": action,
            "code": decision.get("code"),
            "controller_action_event_id": controller_action_event_id(state),
            "hand_codes": sorted(hand_codes),
            "option_index": decision.get("option_index"),
            "support_tiles": sorted(decision.get("support_tiles") or []),
            "decision_mode": consensus_mode,
        },
        ensure_ascii=True,
        sort_keys=True,
    )


def recognition_consensus_required(state: dict) -> int:
    """Return the independent-frame proof required before an action."""
    action = (state.get("decision") or {}).get("action")
    if action in {"choose_chi_option", "choose_bi_option"}:
        # Choice windows are short-lived follow-ups. They are still protected by
        # the current event id and a fresh, visibly open choice popup.
        return 1
    source = (state.get("bridge") or {}).get("target_frame_source")
    return 1 if source == "stable_remote_png" else 2


def action_signature(state: dict) -> str:
    decision = state.get("decision", {})
    action = decision.get("action")
    family = (
        "response"
        if action in {"hu", "peng", "chi", "pass"}
        else "bi_choice"
        if action == "choose_bi_option"
        else "claim_choice"
        if action == "choose_chi_option"
        else "discard_window"
        if action == "discard"
        else action
    )
    return json.dumps(
        {
            "action_family": family,
            "screen": (state.get("perception") or {}).get("screen"),
        },
        ensure_ascii=True,
        sort_keys=True,
    )


def action_is_locked(
    signature: str,
    locked_signature: str | None,
    locked_at: float,
    now: float,
    *,
    retry_after: float = 30.0,
) -> bool:
    return (
        signature == locked_signature
        and now - locked_at < retry_after
    )


def command_action_family(command: str) -> str | None:
    parts = command.split()
    if not parts:
        return None
    operation = parts[0]
    if operation == "swipeactionfast":
        return "discard"
    if operation == "tapchoiceeventfast" and len(parts) >= 3:
        return (
            "chi_choice"
            if parts[2] == "chi_choice_popup"
            else "bi_choice"
            if parts[2] == "bi_choice_popup"
            else None
        )
    if operation == "tapactioneventfast" and len(parts) >= 3:
        flag = parts[2]
        if flag in {"hu_button", "peng_button", "chi_button", "pass_button"}:
            return "response"
        return flag
    return operation


def event_command_key(
    state: dict,
    command: str,
) -> tuple[str, int, str] | None:
    event_id = controller_action_event_id(state)
    family = command_action_family(command) if isinstance(command, str) else None
    if (
        not isinstance(event_id, int)
        or isinstance(event_id, bool)
        or not family
    ):
        return None
    return controller_epoch(state), event_id, family


def load_executed_event_command_state(
    path: Path,
) -> tuple[set[tuple[str, int, str]], int | None]:
    executed: set[tuple[str, int, str]] = set()
    last_controller_event_id = None
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return executed, last_controller_event_id
    for line in lines:
        try:
            record = json.loads(line)
        except (TypeError, ValueError):
            continue
        record_event_id = record.get("controller_event_id")
        if (
            isinstance(record_event_id, int)
            and not isinstance(record_event_id, bool)
        ):
            if (
                last_controller_event_id is not None
                and record_event_id < last_controller_event_id
            ):
                executed.clear()
            last_controller_event_id = record_event_id
        key = event_command_key(
            {
                "bridge": {
                    "controller_epoch": record.get("controller_epoch"),
                    "target_action_event_id": record.get(
                        "controller_action_event_id",
                    ),
                    "controller_event_id": record.get(
                        "controller_event_id",
                    ),
                },
            },
            record.get("command"),
        )
        if key is not None:
            executed.add(key)
    return executed, last_controller_event_id


def load_executed_event_commands(path: Path) -> set[tuple[str, int, str]]:
    return load_executed_event_command_state(path)[0]


def live_state_supports_action(live_state: dict, target: str, action: str) -> bool:
    device = (live_state.get("devices") or {}).get(target) or {}
    urgency = device.get("urgency")
    active = set(device.get("active_actions") or [])
    visible = device.get("actions") or {}
    required = {
        "hu": "hu_button",
        "peng": "peng_button",
        "chi": "chi_button",
        "pass": "pass_button",
        "ready": "ready",
        "submit": "submit_selected",
        "close_player_info": "player_info_popup",
        "close_beans": "beans_popup",
        "close_welfare": "welfare_popup",
        "deny_permission": "permission_dialog",
        "launch_game": "android_home",
        "confirm_permission_guidance": "permission_guidance",
        "confirm_room_error": "room_not_found_popup",
        "confirm_baojing": "baojing_confirm",
        "close_announcement": "announcement_popup",
        "close_promotion": "promotion_popup",
        "choose_chi_option": "chi_choice_popup",
        "choose_bi_option": "bi_choice_popup",
    }
    if action == "discard":
        return urgency == "discard"
    if action == "choose_chi_option":
        return urgency == "claim_choice" and bool(
            required[action] in active or visible.get(required[action])
        )
    if action == "choose_bi_option":
        return urgency == "bi_choice" and bool(
            required[action] in active or visible.get(required[action])
        )
    if action == "confirm":
        if visible.get("center_popup_confirm"):
            return urgency == "blocking_popup"
        return urgency in {"transition", "settlement"} and bool(
            visible.get("confirm_button")
            or visible.get("round_reveal_confirm")
        )
    if action == "back":
        return urgency == "blocking_popup" and bool(
            visible.get("system_settings") or "system_settings" in active
        ) and not bool(
            visible.get("pregame_room") or "pregame_room" in active
        )
    if action == "final_back":
        return urgency in {"terminal", "settlement"} and bool(
            visible.get("final_score") or "final_score" in active
        )
    required_action = required.get(action)
    if action in {
        "close_player_info", "close_beans", "close_welfare", "deny_permission",
        "launch_game", "confirm_permission_guidance", "close_announcement",
        "close_promotion", "confirm_room_error", "confirm_baojing",
    }:
        expected_urgency = "navigation" if action == "launch_game" else "blocking_popup"
        return urgency == expected_urgency and bool(
            required_action in active or visible.get(required_action)
        )
    return required_action is not None and bool(
        required_action in active or visible.get(required_action)
    )


def effective_action_state(
    state: dict,
    live_state: dict,
    target: str,
) -> dict:
    """Prefer the stable remote PNG action window over a smeared H264 frame."""
    bridge = state.get("bridge") or {}
    perception = state.get("perception") or {}
    actions = perception.get("actions")
    if (
        bridge.get("target_frame_source") != "stable_remote_png"
        or not isinstance(actions, dict)
    ):
        return live_state
    return {
        "devices": {
            target: {
                "urgency": bridge.get("target_urgency", "unavailable"),
                "active_actions": bridge.get("target_active_actions") or [],
                "actions": actions,
            },
        },
    }


def action_window_is_open(
    live_state: dict,
    target: str,
    action: str,
) -> bool:
    """Keep one lock across changing recommendations in the same UI window."""
    device = (live_state.get("devices") or {}).get(target) or {}
    urgency = device.get("urgency")
    active = set(device.get("active_actions") or [])
    visible = device.get("actions") or {}
    if action == "discard":
        return urgency in {"discard", "discard_confirm"} or bool(
            visible.get("discard_guide")
        )
    if action == "choose_chi_option":
        return urgency == "claim_choice" or bool(
            visible.get("chi_choice_popup")
            or "chi_choice_popup" in active
        )
    if action == "choose_bi_option":
        return urgency == "bi_choice" or bool(
            visible.get("bi_choice_popup")
            or "bi_choice_popup" in active
        )
    if action in {"hu", "peng", "chi", "pass"}:
        return urgency == "response" or bool(
            visible.get("action_bar")
            or {"chi_button", "peng_button", "hu_button", "pass_button"}
            & active
        )
    return live_state_supports_action(live_state, target, action)


def queued_action_event_has_advanced(execution: dict, state: dict) -> bool:
    """Return whether the command's guarded UI event has been superseded."""
    queued_event_id = execution.get("controller_action_event_id")
    current_event_id = controller_action_event_id(state)
    return bool(
        isinstance(queued_event_id, int)
        and not isinstance(queued_event_id, bool)
        and isinstance(current_event_id, int)
        and not isinstance(current_event_id, bool)
        and current_event_id > queued_event_id
    )


def update_execution_metrics(
    metrics: dict,
    state: dict,
    *,
    action: str,
    executed: bool,
    now: float,
) -> dict:
    updated = dict(metrics)
    if not executed:
        updated["suppressed_duplicate_recommendations"] = int(
            updated.get("suppressed_duplicate_recommendations", 0)
        ) + 1
        return updated
    executed_count = int(updated.get("executed", 0)) + 1
    sequence = (state.get("bridge") or {}).get("controller_sequence")
    end_to_end_ms = (
        max(0.0, (now - float(sequence) / 1000.0) * 1000.0)
        if sequence else 0.0
    )
    previous_average = float(updated.get("average_end_to_end_ms", 0.0))
    by_action = dict(updated.get("executed_by_action", {}))
    by_action[action] = int(by_action.get(action, 0)) + 1
    return {
        **updated,
        "schema": "mayou.panel-follower-metrics.v1",
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "target_device": state.get("target_device"),
        "executed": executed_count,
        "executed_by_action": by_action,
        "average_end_to_end_ms": round(
            (previous_average * (executed_count - 1) + end_to_end_ms)
            / executed_count,
            2,
        ),
        "max_end_to_end_ms": round(
            max(float(updated.get("max_end_to_end_ms", 0.0)), end_to_end_ms),
            2,
        ),
        "last_action": action,
        "last_code": (state.get("decision") or {}).get("code"),
        "last_sequence": sequence,
        "last_analysis_latency_ms": float(
            (state.get("latency_ms") or {}).get("total", 0.0)
        ),
        "last_end_to_end_ms": round(end_to_end_ms, 2),
    }


def write_metrics(path: Path, metrics: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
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


def heartbeat_execution_metrics(
    metrics: dict,
    *,
    target: str,
    now: float,
) -> dict:
    return {
        **metrics,
        "schema": "mayou.panel-follower-metrics.v1",
        "updated_at": time.strftime(
            "%Y-%m-%d %H:%M:%S", time.localtime(now),
        ),
        "updated_at_epoch": now,
        "target_device": target,
    }


def append_execution_trace(
    path: Path,
    state: dict,
    *,
    action: str,
    command: str,
    now: float,
) -> None:
    """Append one record only after a real controller command is queued."""
    record = execution_record(
        state,
        action=action,
        command=command,
        now=now,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def execution_record(
    state: dict,
    *,
    action: str,
    command: str,
    now: float,
) -> dict:
    decision = state.get("decision") or {}
    bridge = state.get("bridge") or {}
    ledger = state.get("ledger") or {}
    hand_codes = decision.get("hand_codes") or [
        tile.get("code")
        for tile in (
            ((state.get("perception") or {}).get("hand") or {}).get(
                "tiles", []
            )
        )
        if tile.get("code")
    ]
    sequence = bridge.get("controller_sequence")
    end_to_end_ms = (
        max(0.0, (now - float(sequence) / 1000.0) * 1000.0)
        if sequence else None
    )
    record = {
        "schema": "mayou.execution-trace.v1",
        "executed_at": time.strftime(
            "%Y-%m-%d %H:%M:%S", time.localtime(now),
        ),
        "executed_at_epoch": now,
        "target_device": state.get("target_device"),
        "action": action,
        "command": command,
        "code": decision.get("code"),
        "reason": decision.get("reason"),
        "decision_mode": decision.get("decision_mode"),
        "opening_guide_partial_proof": decision.get(
            "opening_guide_partial_proof",
        ),
        "decision_sequence": bridge.get("decision_sequence"),
        "controller_sequence": sequence,
        "controller_epoch": controller_epoch(state),
        "controller_event_id": bridge.get("controller_event_id"),
        "controller_action_event_id": controller_action_event_id(state),
        "state_revision": state.get("state_revision"),
        "ledger_revision": ledger.get("revision"),
        "ledger_round_id": ledger.get("round_id"),
        "ledger_verified": (ledger.get("health") or {}).get(
            "strategy_safe"
        ),
        "public_count_before": int(
            (ledger.get("public_counts") or {}).get(
                decision.get("code"), 0,
            )
        ),
        "round_epoch": (state.get("continuity") or {}).get("round_epoch"),
        "hand_codes": hand_codes,
        "analysis_latency_ms": float(
            (state.get("latency_ms") or {}).get("total", 0.0)
        ),
        "end_to_end_ms": (
            round(end_to_end_ms, 2)
            if end_to_end_ms is not None else None
        ),
    }
    if is_preledger_opening_guide_execution(record):
        record["prior_ledger_round_id"] = ledger.get("round_id")
        record["ledger_round_id"] = None
        record["public_count_before"] = 0
    return record


def write_execution_receipt(
    directory: Path,
    state: dict,
    *,
    action: str,
    command: str,
    now: float,
    require_observation: bool = False,
) -> Path | None:
    """Persist an event-bound discard receipt for later visual confirmation."""
    if action != "discard":
        return None
    record = execution_record(
        state,
        action=action,
        command=command,
        now=now,
    )
    event_id = record.get("controller_event_id")
    round_id = record.get("ledger_round_id")
    code = record.get("code")
    if (
        not isinstance(event_id, int)
        or not isinstance(round_id, str)
        or not round_id
        or not isinstance(code, str)
    ):
        return None
    directory.mkdir(parents=True, exist_ok=True)
    if require_observation:
        record["require_observation"] = True
        pile = ((state.get("perception") or {}).get("discard_piles") or {}).get("self") or {}
        record["own_discard_count_before"] = sum(
            t.get("code") == code for t in pile.get("tiles", [])
        ) if pile and not pile.get("unknown_count") else None
    path = directory / f"{round_id}-{event_id}-{code}.json"
    write_metrics(path, {
        **record,
        "schema": "mayou.execution-receipt.v2",
    })
    return path


def queued_execution_state(
    state: dict,
    *,
    action: str,
    command: str,
    now: float,
) -> dict:
    """Create the durable lifecycle record for one queued command."""
    record = execution_record(
        state,
        action=action,
        command=command,
        now=now,
    )
    preledger_opening_guide = is_preledger_opening_guide_execution(record)
    return {
        "schema": "mayou.execution-state.v1",
        "target_device": state.get("target_device"),
        "stage": "queued",
        "action": action,
        "code": (state.get("decision") or {}).get("code"),
        "command": command,
        "controller_epoch": record.get("controller_epoch"),
        "controller_event_id": record.get("controller_event_id"),
        "controller_action_event_id": record.get(
            "controller_action_event_id",
        ),
        "state_revision": record.get("state_revision"),
        "ledger_round_id": record.get("ledger_round_id"),
        "prior_ledger_round_id": record.get("prior_ledger_round_id"),
        "ledger_revision_at_queue": record.get("ledger_revision"),
        "decision_mode": record.get("decision_mode"),
        "opening_guide_partial_proof": record.get(
            "opening_guide_partial_proof",
        ),
        "requires_ledger_commit": bool(
            action in {"discard", "chi", "peng"}
            and not preledger_opening_guide
        ),
        "queued_at_epoch": now,
        "updated_at_epoch": now,
        "updated_at": time.strftime(
            "%Y-%m-%d %H:%M:%S", time.localtime(now),
        ),
    }


def is_preledger_opening_guide_execution(record: dict) -> bool:
    """Identify the one discard allowed to complete without a round ledger."""
    proof = record.get("opening_guide_partial_proof")
    return bool(
        record.get("action") == "discard"
        and record.get("decision_mode")
        == "opening_guide_partial_visible_baseline"
        and isinstance(proof, dict)
        and proof.get("selected_tile_must_be_current_visible_bottom") is True
        and proof.get("unknown_identity_metric_resolved") is False
    )


def visual_confirmation_basis(execution: dict) -> str:
    if is_preledger_opening_guide_execution(execution):
        return "opening_guide_preledger_visual_confirmation"
    return "visual_confirmation"


def _execution_ledger_event(
    execution: dict,
    state: dict,
) -> dict | None:
    action = execution.get("action")
    event_id = execution.get("controller_event_id")
    action_event_id = execution.get("controller_action_event_id")
    code = execution.get("code")
    ledger = state.get("ledger") or {}
    execution_round_id = execution.get("ledger_round_id")
    if (
        execution_round_id
        and ledger.get("round_id") != execution_round_id
    ):
        return None
    for event in reversed(ledger.get("events") or []):
        if action == "discard" and (
            event.get("type") == "self_discard_applied"
            and event.get("controller_event_id") == event_id
            and event.get("code") == code
        ):
            return event
        if action not in {"chi", "peng"}:
            continue
        event_action_event_id = event.get("controller_action_event_id")
        if (
            isinstance(action_event_id, int)
            and isinstance(event_action_event_id, int)
        ):
            identity_matches = event_action_event_id == action_event_id
        else:
            identity_matches = event.get("controller_event_id") == event_id
        if (
            identity_matches
            and event.get("type") in {
                "self_claim_applied",
                "self_claim_superseded",
            }
            and event.get("action") == action
            and event.get("code") in {None, code}
        ):
            return event
    return None


def advance_execution_state(
    execution: dict,
    state: dict,
    action_state: dict,
    *,
    target: str,
    now: float,
    peer_execution_records: list[dict] | None = None,
) -> dict:
    """Advance queued commands from visual proof to ledger commitment."""
    if (
        not execution
        or execution.get("target_device") != target
        or execution.get("stage") in {
            "completed",
            "ledger_committed",
            "failed",
        }
    ):
        return execution
    updated = dict(execution)
    if execution.get("controller_epoch") != controller_epoch(state):
        updated.update({
            "stage": "failed",
            "failure_reason": "controller epoch changed before confirmation",
            "updated_at_epoch": now,
        })
        return updated

    followup_action = (state.get("decision") or {}).get("action")
    action_event_advanced = queued_action_event_has_advanced(execution, state)
    if (
        execution.get("action") == "chi"
        and followup_action == "choose_chi_option"
        and live_state_supports_action(
            action_state, target, "choose_chi_option",
        )
    ):
        updated.update({
            "stage": "completed",
            "completion_basis": "followup_action_window",
            "visual_confirmed_at_epoch": now,
            "completed_at_epoch": now,
            "updated_at_epoch": now,
        })
        return updated

    if (
        execution.get("stage") == "visual_confirmed"
        and not execution.get("requires_ledger_commit", True)
    ):
        updated.update({
            "stage": "completed",
            "completion_basis": visual_confirmation_basis(execution),
            "completed_at_epoch": now,
            "updated_at_epoch": now,
        })
        return updated

    if (
        execution.get("action") == "discard"
        and execution.get("stage") == "queued"
    ):
        if (
            action_window_is_open(action_state, target, "discard")
            and not action_event_advanced
        ):
            return updated
        updated.update({
            "stage": "visual_confirmed",
            "visual_confirmed_at_epoch": now,
            "updated_at_epoch": now,
        })
        if action_event_advanced:
            updated["visual_confirmation_basis"] = "action_event_advanced"
        return updated

    ledger_event = _execution_ledger_event(execution, state)
    if ledger_event is not None:
        if ledger_event.get("type") == "self_claim_superseded":
            updated.update({
                "stage": "completed",
                "completion_basis": "ledger_claim_superseded",
                "outcome": "superseded",
                "claim_applied": False,
                "ledger_event_index": ledger_event.get("index"),
                "ledger_revision": (state.get("ledger") or {}).get("revision"),
                "completed_at_epoch": now,
                "updated_at_epoch": now,
            })
        else:
            updated.update({
                "stage": "ledger_committed",
                "ledger_event_index": ledger_event.get("index"),
                "ledger_revision": (state.get("ledger") or {}).get("revision"),
                "ledger_committed_at_epoch": now,
                "updated_at_epoch": now,
            })
            if ledger_event.get("type") == "self_claim_applied":
                updated.update({
                    "outcome": "applied",
                    "claim_applied": True,
                })
        return updated

    peer_evidence = peer_claim_supersession_evidence(
        execution,
        peer_execution_records or [],
    )
    if peer_evidence is not None:
        updated.update({
            "stage": "completed",
            "completion_basis": (
                "peer_higher_priority_claim_followed_by_discard"
            ),
            "outcome": "superseded",
            "claim_applied": False,
            "peer_supersession_evidence": peer_evidence,
            "completed_at_epoch": now,
            "updated_at_epoch": now,
        })
        return updated

    peer_progress = peer_claim_resolution_progress(
        execution,
        peer_execution_records or [],
    )
    if peer_progress is not None:
        progress_at = float(peer_progress["executed_at_epoch"])
        updated.update({
            "updated_at_epoch": progress_at,
            "updated_at": time.strftime(
                "%Y-%m-%d %H:%M:%S", time.localtime(progress_at),
            ),
            "claim_resolution_progress": peer_progress,
        })
        return updated

    action = str(execution.get("action") or "")
    if (
        execution.get("stage") == "queued"
        and action
        and (
            action_event_advanced
            or not action_window_is_open(action_state, target, action)
        )
    ):
        updated.update({
            "stage": (
                "visual_confirmed"
                if execution.get("requires_ledger_commit", True)
                else "completed"
            ),
            "visual_confirmed_at_epoch": now,
            "updated_at_epoch": now,
        })
        if updated["stage"] == "completed":
            updated.update({
                "completion_basis": (
                    "action_event_advanced"
                    if action_event_advanced
                    else visual_confirmation_basis(execution)
                ),
                "completed_at_epoch": now,
            })
    return updated


def read_execution_trace(path: Path, *, limit: int = 256) -> list[dict]:
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return []
    records = []
    for line in lines[-limit:]:
        try:
            record = json.loads(line)
        except (ValueError, TypeError):
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def peer_claim_supersession_evidence(
    execution: dict,
    records: list[dict],
) -> dict | None:
    """Prove a target chi lost to a peer peng in the same response window."""
    if (
        execution.get("stage") != "visual_confirmed"
        or execution.get("action") != "chi"
        or not isinstance(execution.get("code"), str)
        or not isinstance(execution.get("queued_at_epoch"), (int, float))
    ):
        return None
    target = execution.get("target_device")
    code = execution["code"]
    epoch = execution.get("controller_epoch")
    target_at = float(execution["queued_at_epoch"])
    candidates = [
        record
        for record in records
        if (
            record.get("status") == "queued"
            and record.get("device") != target
            and record.get("action") == "peng"
            and record.get("code") == code
            and record.get("controller_epoch") == epoch
            and isinstance(record.get("executed_at_epoch"), (int, float))
            and abs(float(record["executed_at_epoch"]) - target_at)
            <= PEER_CLAIM_SUPERSESSION_SECONDS
            and isinstance(record.get("controller_event_id"), int)
        )
    ]
    for claim in sorted(
        candidates,
        key=lambda record: abs(float(record["executed_at_epoch"]) - target_at),
    ):
        peer = claim.get("device")
        claim_at = float(claim["executed_at_epoch"])
        claim_event = int(claim["controller_event_id"])
        followups = [
            record
            for record in records
            if (
                record.get("status") == "queued"
                and record.get("device") == peer
                and record.get("action") == "discard"
                and record.get("controller_epoch") == epoch
                and isinstance(record.get("executed_at_epoch"), (int, float))
                and target_at <= float(record["executed_at_epoch"])
                <= target_at + PEER_CLAIM_SUPERSESSION_SECONDS
                and isinstance(record.get("controller_event_id"), int)
                and int(record["controller_event_id"]) > claim_event
            )
        ]
        if not followups:
            continue
        followup = min(
            followups,
            key=lambda record: float(record["executed_at_epoch"]),
        )
        return {
            "schema": "mayou.peer-claim-supersession-evidence.v1",
            "controller_epoch": epoch,
            "code": code,
            "target_device": target,
            "target_action": "chi",
            "target_queued_at_epoch": target_at,
            "peer_device": peer,
            "peer_action": "peng",
            "peer_claim_event_id": claim_event,
            "peer_claim_at_epoch": claim_at,
            "peer_discard_event_id": followup["controller_event_id"],
            "peer_discard_at_epoch": followup["executed_at_epoch"],
        }
    return None


def peer_claim_resolution_progress(
    execution: dict,
    records: list[dict],
) -> dict | None:
    """Return one new event-bound peer response while a claim resolves."""
    if (
        execution.get("stage") != "visual_confirmed"
        or execution.get("action") not in {"chi", "peng"}
        or not isinstance(execution.get("queued_at_epoch"), (int, float))
        or not isinstance(
            execution.get("visual_confirmed_at_epoch"), (int, float),
        )
    ):
        return None
    target = execution.get("target_device")
    epoch = execution.get("controller_epoch")
    queued_at = float(execution["queued_at_epoch"])
    visual_at = float(execution["visual_confirmed_at_epoch"])
    prior_progress_at = float(
        execution.get("updated_at_epoch") or visual_at
    )
    deadline = queued_at + CLAIM_RESOLUTION_MAX_SECONDS
    candidates = [
        record
        for record in records
        if (
            record.get("status") == "queued"
            and record.get("device") != target
            and record.get("action") in {"pass", "chi", "peng", "hu"}
            and record.get("controller_epoch") == epoch
            and isinstance(record.get("controller_event_id"), int)
            and isinstance(record.get("executed_at_epoch"), (int, float))
            and visual_at <= float(record["executed_at_epoch"]) <= deadline
            and float(record["executed_at_epoch"]) > prior_progress_at
        )
    ]
    if not candidates:
        return None
    latest = max(candidates, key=lambda record: float(record["executed_at_epoch"]))
    return {
        "peer_device": latest.get("device"),
        "action": latest.get("action"),
        "controller_event_id": latest.get("controller_event_id"),
        "executed_at_epoch": float(latest["executed_at_epoch"]),
        "source": "peer_execution_trace",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--target", choices=("V1-4", "V1-5", "V1-6", "V1-7"),
        default="V1-5",
    )
    parser.add_argument("--state", default="runtime/validation/live.json")
    parser.add_argument("--live-state", default="runtime/live_state.json")
    parser.add_argument("--room-manager-state", default="runtime/room_manager.json")
    parser.add_argument("--seconds", type=float, default=7200.0)
    parser.add_argument("--poll", type=float, default=0.1)
    parser.add_argument("--max-state-age", type=float, default=5.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--hold-final-score", action="store_true")
    parser.add_argument(
        "--operation-mode",
        choices=("observe", "step_confirm", "auto"),
        default="observe",
    )
    parser.add_argument("--actions", nargs="+", choices=sorted(SUPPORTED_ACTIONS))
    parser.add_argument(
        "--metrics", default="runtime/validation/follower-metrics.json",
    )
    parser.add_argument(
        "--trace", default="runtime/validation/execution-trace.ndjson",
    )
    parser.add_argument(
        "--receipts-dir",
        default="runtime/validation/execution-receipts",
    )
    parser.add_argument(
        "--execution-state",
        default="runtime/validation/execution-state.json",
    )
    parser.add_argument("--peer-trace")
    args = parser.parse_args()

    set_operation_mode(
        args.operation_mode,
        actions_frozen=args.operation_mode != "auto",
        actor="panel_follower",
        reason="panel_follower startup mode",
        preserve_action_lease=True,
    )

    state_path = ROOT / args.state
    live_state_path = ROOT / args.live_state
    room_manager_state_path = ROOT / args.room_manager_state
    metrics_path = ROOT / args.metrics
    trace_path = ROOT / args.trace
    receipts_dir = ROOT / args.receipts_dir
    execution_state_path = ROOT / args.execution_state
    peer_trace_path = ROOT / args.peer_trace if args.peer_trace else None
    (
        executed_event_commands,
        last_controller_event_id,
    ) = load_executed_event_command_state(trace_path)
    try:
        execution_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        execution_metrics = {}
    try:
        execution_state = json.loads(
            execution_state_path.read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        execution_state = {}
    started = time.time()
    last_metrics_heartbeat = 0.0
    last_sequence = None
    locked_signature = None
    locked_action = None
    locked_at = 0.0
    pending_consensus_key = None
    pending_consensus_count = 0
    while time.time() - started < args.seconds:
        now = time.time()
        if now - last_metrics_heartbeat >= 5.0:
            execution_metrics = heartbeat_execution_metrics(
                execution_metrics,
                target=args.target,
                now=now,
            )
            write_metrics(metrics_path, execution_metrics)
            last_metrics_heartbeat = now
        if not state_path.exists():
            time.sleep(args.poll)
            continue
        if time.time() - state_path.stat().st_mtime > args.max_state_age:
            time.sleep(args.poll)
            continue
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            time.sleep(args.poll)
            continue
        current_controller_event_id = controller_event_id(state)
        if (
            current_controller_event_id is not None
            and last_controller_event_id is not None
            and current_controller_event_id < last_controller_event_id
        ):
            executed_event_commands.clear()
            locked_signature = None
            locked_action = None
            locked_at = 0.0
        if current_controller_event_id is not None:
            last_controller_event_id = current_controller_event_id
        sequence = state.get("bridge", {}).get(
            "decision_sequence",
            state.get("bridge", {}).get("controller_sequence"),
        )
        if sequence == last_sequence:
            time.sleep(args.poll)
            continue
        last_sequence = sequence
        try:
            live_state = json.loads(live_state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            time.sleep(args.poll)
            continue
        action_state = effective_action_state(state, live_state, args.target)
        advanced_execution_state = advance_execution_state(
            execution_state,
            state,
            action_state,
            target=args.target,
            now=now,
            peer_execution_records=(
                read_execution_trace(peer_trace_path)
                if peer_trace_path is not None
                else None
            ),
        )
        if advanced_execution_state != execution_state:
            execution_state = advanced_execution_state
            write_metrics(execution_state_path, execution_state)
        # A fail-closed operation hold must stop new commands, but durable
        # evidence reconciliation is read-only and must keep progressing.  In
        # the previous ordering, freezing a stale queued/visual-confirmed
        # command also prevented the follower from observing that the command
        # had already advanced, forcing a manual stage-by-stage resume.
        if not operation_actions_allowed():
            pending_consensus_key = None
            pending_consensus_count = 0
            time.sleep(args.poll)
            continue
        if not room_manager_allows_gameplay(room_manager_state_path):
            pending_consensus_key = None
            pending_consensus_count = 0
            continue
        if locked_action and not action_window_is_open(
            action_state, args.target, locked_action,
        ):
            locked_signature = None
            locked_action = None
            locked_at = 0.0
        status = state.get("decision", {}).get("status")
        if status in {"observing", "not_actionable", "unavailable", "needs_review"}:
            pending_consensus_key = None
            pending_consensus_count = 0
            continue
        if status == "terminal":
            print(f"{time.strftime('%H:%M:%S')} terminal", flush=True)
            if terminal_should_exit(status, args.hold_final_score):
                return 0
            pending_consensus_key = None
            pending_consensus_count = 0
            continue
        command = command_for_decision(state, args.target)
        if command is None:
            print(f"{time.strftime('%H:%M:%S')} {status} no-action", flush=True)
            continue
        action, line = command
        if not action_is_allowed(action, args.actions):
            pending_consensus_key = None
            pending_consensus_count = 0
            continue
        if args.hold_final_score and action == "final_back":
            continue
        if not live_state_supports_action(action_state, args.target, action):
            pending_consensus_key = None
            pending_consensus_count = 0
            continue
        consensus_key = recognition_consensus_key(state)
        if consensus_key is not None:
            if consensus_key == pending_consensus_key:
                pending_consensus_count += 1
            else:
                pending_consensus_key = consensus_key
                pending_consensus_count = 1
            if pending_consensus_count < recognition_consensus_required(state):
                continue
        else:
            pending_consensus_key = None
            pending_consensus_count = 0
        signature = action_signature(state)
        locked = action_is_locked(
            signature,
            locked_signature,
            locked_at,
            time.time(),
            retry_after=(
                30.0 if action in RECOGNITION_DEPENDENT_ACTIONS else 5.0
            ),
        )
        if locked:
            execution_metrics = update_execution_metrics(
                execution_metrics,
                state,
                action=action,
                executed=False,
                now=time.time(),
            )
            write_metrics(metrics_path, execution_metrics)
            continue
        event_command = event_command_key(state, line)
        if (
            event_command is not None
            and event_command in executed_event_commands
        ):
            execution_metrics = update_execution_metrics(
                execution_metrics,
                state,
                action=action,
                executed=False,
                now=time.time(),
            )
            write_metrics(metrics_path, execution_metrics)
            continue
        if command_pending():
            continue
        if not operation_actions_allowed():
            continue
        if not args.dry_run:
            write_command(f"{args.target.lower()}-panel-{action}", [line])
        locked_signature = signature
        locked_action = action
        locked_at = time.time()
        if not args.dry_run:
            append_execution_trace(
                trace_path,
                state,
                action=action,
                command=line,
                now=locked_at,
            )
            write_execution_receipt(
                receipts_dir,
                state,
                action=action,
                command=line,
                now=locked_at,
            )
            if event_command is not None:
                executed_event_commands.add(event_command)
            execution_state = queued_execution_state(
                state,
                action=action,
                command=line,
                now=locked_at,
            )
            write_metrics(execution_state_path, execution_state)
        pending_consensus_key = None
        pending_consensus_count = 0
        execution_metrics = update_execution_metrics(
            execution_metrics,
            state,
            action=action,
            executed=True,
            now=locked_at,
        )
        write_metrics(metrics_path, execution_metrics)
        print(
            f"{time.strftime('%H:%M:%S')} {args.target} panel {action} "
            f"{state.get('decision', {}).get('code') or '-'}",
            flush=True,
        )
        time.sleep(args.poll)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
