"""One device, one action in flight. No queue polling or peer-player input."""

from __future__ import annotations

import time
import threading
from collections import Counter
from pathlib import Path

from src.state.operation_mode import (
    actions_allowed,
    read_operation_mode,
    set_operation_mode,
)
from tools.adb import panel_follower as follower
from tools.adb.controller import _command_result_accepted


PLAY_ACTIONS = frozenset(
    {
        "discard",
        "hu",
        "peng",
        "chi",
        "pass",
        "choose_chi_option",
        "choose_bi_option",
        "confirm_baojing",
    }
)
MAX_AGE = 1.5
CONFIRM_SECONDS = 8.0
PENDING = {"queued", "visual_confirmed"}


def _single_view(source, target):
    p = source.get("provenance") or {}
    return (
        p.get("mode") == "production_single_view"
        and p.get("target_device") == target
        and p.get("strategy_input_devices") == [target]
        and p.get("strategy_eligible") is True
    )


def aligned_frame(state, live, target, now):
    """Check the timestamp of the analysed frame, not the publisher heartbeat."""
    devices = live.get("devices") or {}
    d = devices.get(target) or {}
    b = state.get("bridge") or {}
    epoch = live.get("controller_epoch")
    frame = (state.get("input") or {}).get("target_frame_id")
    event = b.get("target_action_event_id")
    ledger = state.get("ledger") or {}
    revision = ledger.get("revision")
    capture = d.get("capture") or {}
    stamps = (b.get("frame_captured_at_epoch"), d.get("frame_captured_at_epoch"))
    if not (
        set(devices) == {target}
        and state.get("target_device") == target
        and _single_view(state, target)
        and _single_view(live, target)
        and epoch
        and b.get("controller_epoch") == epoch
        and type(event) is int
        and event == d.get("action_event_id")
        and type(b.get("controller_event_id")) is int
        and b["controller_event_id"] == live.get("event_id")
        and d.get("strategy_eligible") is True
        and capture.get("available") is True
        and capture.get("stale") is False
        and all(type(t) in (int, float) and 0 <= now - t <= MAX_AGE for t in stamps)
        and type(frame) is int
        and type(d.get("stream_frame_id")) is int
        and frame <= d["stream_frame_id"]
        and ledger.get("target_device") == target
        and ledger.get("source_mode") == "production_single_view"
        and type(revision) is int
        and state.get("state_revision") == f"{frame}:{revision}"
    ):
        return None
    return frame


def _discard_matches(state):
    decision = state["decision"]
    expected = decision.get("hand_codes") or []
    confirmed = state["ledger"].get("self_hand") or {}
    index = decision.get("bottom_index")
    hand = (state.get("perception") or {}).get("hand") or {}
    bottom = hand.get("bottom") or []
    positions = (hand.get("positions") or {}).get("bottom") or bottom
    if not (
        expected
        and confirmed.get("confirmed")
        and Counter(expected) == Counter(confirmed.get("codes") or [])
        and type(index) is int
        and 0 <= index < min(len(bottom), len(positions))
    ):
        return False
    tile, box = bottom[index], positions[index]
    code = decision.get("code")
    if not (
        tile.get("code") == code
        and 0 < expected.count(code) < 3
        and float(tile.get("confidence", 0)) >= 0.65
        and not tile.get("ambiguous")
        and all(isinstance(box.get(k), (int, float)) for k in ("x", "y", "w", "h"))
    ):
        return False
    point = [int(box["x"] + box["w"] / 2), int(box["y"] + box["h"] / 2)]
    return list(decision.get("point") or []) == point


def _intent(state, target):
    decision = state.get("decision") or {}
    if decision.get("action") not in PLAY_ACTIONS:
        return None
    command = follower.command_for_decision(state, target)
    if not command:
        return None
    return (
        follower.controller_epoch(state),
        follower.controller_action_event_id(state),
        (state.get("ledger") or {}).get("round_id"),
        follower.recognition_consensus_key(state),
        command,
    )


class SingleControl:
    def __init__(self, target, root: Path, send, *, clock=time.time):
        self.target, self.send, self.clock = target, send, clock
        self.directory = root / "validation"
        self.mode_path = root / "operation-mode.json"
        self.execution = {}
        self.message = "观察中，等待稳定牌局"
        self._lock = threading.Lock()
        self._approval = None
        self._previous = None
        self._last_frame = -1
        self._sent_event = -1
        self._epoch = None
        self.authorized_mode = None
        self._before = Counter()
        self._sent_frame = -1

    @property
    def pending(self):
        return self.execution.get("stage") in PENDING

    def cancel_approval(self):
        with self._lock:
            self._approval = None

    def approve(self, state):
        intent = _intent(state, self.target)
        if (
            not intent
            or self.pending
            or read_operation_mode(self.mode_path)["mode"] != "step_confirm"
        ):
            return False
        with self._lock:
            self._approval = (intent, self.clock() + 3.0)
        return True

    def _authorized(self, intent):
        mode = read_operation_mode(self.mode_path)
        self.authorized_mode = mode["mode"]
        with self._lock:
            approval, self._approval = self._approval, None
        if mode["mode"] == "step_confirm":
            return bool(
                approval and approval[0] == intent and self.clock() <= approval[1]
            )
        return actions_allowed(self.mode_path)

    def _record(self, execution):
        self.execution = execution
        follower.write_metrics(self.directory / "execution-state.json", execution)
        self.message = {
            "queued": "已发送，等待牌桌确认",
            "visual_confirmed": "画面已变化，等待账本确认",
            "ledger_committed": "账本已确认",
            "completed": "动作已确认",
            "failed": "已暂停，请检查牌桌后重开单账号面板",
        }.get(execution["stage"], execution["stage"])

    def _fail(self, reason):
        self.cancel_approval()
        self._record(
            {
                **self.execution,
                "stage": "failed",
                "failure_reason": reason,
                "updated_at_epoch": self.clock(),
            }
        )
        set_operation_mode(
            "observe",
            actor="single_control",
            reason=reason,
            path=self.mode_path,
            commands_dir=self.mode_path.parent / "commands",
        )

    def _advance(self, state, live, frame, now):
        old = self.execution
        if frame <= self._sent_frame:
            return
        if old.get("ledger_round_id") and old["ledger_round_id"] != state["ledger"].get(
            "round_id"
        ):
            self._fail("确认前牌局已切换")
            return
        updated = follower.advance_execution_state(
            old, state, live, target=self.target, now=now
        )
        if updated.get("stage") == "ledger_committed" and old["action"] == "discard":
            hand = state["ledger"].get("self_hand") or {}
            if not (
                hand.get("confirmed")
                and Counter(hand.get("codes") or [])
                == self._before - Counter([old["code"]])
            ):
                return
        if updated != old:
            self._record(updated)

    def tick(self, state, live):
        now = self.clock()
        if self.execution.get("stage") == "failed":
            return
        if self.pending and now - self.execution["queued_at_epoch"] > CONFIRM_SECONDS:
            self._fail("动作确认超时，未重试")
            return
        if self._epoch and live.get("controller_epoch") not in (None, self._epoch):
            self._fail("控制器会话已变更")
            return
        frame = aligned_frame(state, live, self.target, now)
        if frame is None:
            self._previous = None
            return
        self._epoch = live["controller_epoch"]
        if self.pending:
            self._advance(state, live, frame, now)
            if self.pending or self.execution.get("stage") == "failed":
                return

        intent = _intent(state, self.target)
        with self._lock:
            if self._approval and self._approval[0] != intent:
                self._approval = None
        if not intent:
            self._previous = None
            return
        _, event, round_id, _, (action, line) = intent
        if frame <= self._last_frame or event <= self._sent_event:
            return
        self._last_frame = frame
        previous, self._previous = self._previous, None
        ledger = state["ledger"]
        flags = live["devices"][self.target].get("actions") or {}
        if not follower.live_state_supports_action(live, self.target, action):
            return
        if flags.get("hu_button") and action != "hu":
            return
        if action in {"discard", "peng", "chi"} and not (
            round_id
            and ledger.get("phase") == "active"
            and (ledger.get("health") or {}).get("strategy_safe") is True
            and (ledger.get("invariants") or {}).get("conservation_ok", True)
        ):
            return
        if action == "discard" and not (
            flags.get("discard_guide") and _discard_matches(state)
        ):
            return
        self._previous = intent
        if follower.recognition_consensus_required(state) > 1 and intent != previous:
            return
        if not self._authorized(intent):
            self.message = "建议已就绪，等待授权"
            return
        self._sent_event = event
        self._sent_frame = frame
        self._before = Counter((state.get("decision") or {}).get("hand_codes") or [])
        kwargs = dict(action=action, command=line, now=now)
        self._record(follower.queued_execution_state(state, **kwargs))
        try:
            result = self.send(line)
        except (TimeoutError, OSError) as exc:
            result = str(exc)
        if not _command_result_accepted(result):
            self._fail(f"ADB 未确认指令，已暂停：{result}")
            return
        follower.append_execution_trace(
            self.directory / "execution-trace.ndjson", state, **kwargs
        )
        follower.write_execution_receipt(
            self.directory / "execution-receipts",
            state,
            require_observation=True,
            **kwargs,
        )
