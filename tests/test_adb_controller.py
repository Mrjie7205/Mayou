import threading
import json
from types import SimpleNamespace

import pytest

import tools.adb.controller as controller
from tools.adb.device_config import DEFAULT_DEVICES
from tools.adb.controller import (
    ActionSignatureTracker,
    DeviceActionEventTracker,
    _complete_h264_stream,
    build_live_state,
    build_stream_live_state,
    command_loop,
    current_action_visible,
    exec_line,
    protected_tap_reason,
)


@pytest.fixture(autouse=True)
def development_rig(monkeypatch):
    # Legacy multi-device diagnostics opt in. Imports have no live endpoints.
    monkeypatch.setattr(controller, "DEVICES", dict(DEFAULT_DEVICES))
    monkeypatch.setattr(controller, "STREAM_DEVICES", tuple(DEFAULT_DEVICES))


def test_unknown_device_is_rejected_before_adb_call():
    assert exec_line("tap V1-X 1156 431") == "V1-X: unknown device"


def test_gameplay_tap_guard_blocks_avatars_and_settings():
    assert protected_tap_reason(600, 70)
    assert protected_tap_reason(1200, 380)
    assert protected_tap_reason(1235, 45)
    assert protected_tap_reason(640, 350) is None
    assert protected_tap_reason(740, 665) is None


def test_gameplay_tap_guard_allows_known_popup_close_points():
    assert protected_tap_reason(1183, 105) is None
    assert protected_tap_reason(1220, 85) is None


def test_gameplay_tap_guard_allows_response_pass_point():
    assert protected_tap_reason(1145, 437)


def test_chi_action_point_is_registered_for_gated_taps(
    monkeypatch,
):
    calls = []
    monkeypatch.setattr(
        controller,
        "current_action_visible",
        lambda *_args, **_kwargs: True,
    )
    monkeypatch.setattr(
        controller,
        "adb_dev",
        lambda name, args, **_kwargs: (
            calls.append((name, args)) or (0, "", "")
        ),
    )

    result = exec_line("tapactionfast V1-4 chi_button 715 431")

    assert "rc=0" in result
    assert calls == [(
        "V1-4",
        ["shell", "input", "mouse", "tap", "715", "431"],
    )]


def test_peng_action_point_is_registered_for_gated_taps(
    monkeypatch,
):
    calls = []
    monkeypatch.setattr(
        controller,
        "current_action_visible",
        lambda *_args, **_kwargs: True,
    )
    monkeypatch.setattr(
        controller,
        "adb_dev",
        lambda name, args, **_kwargs: (
            calls.append((name, args)) or (0, "", "")
        ),
    )

    result = exec_line("tapactionfast V1-5 peng_button 860 431")

    assert "rc=0" in result
    assert calls == [(
        "V1-5",
        ["shell", "input", "mouse", "tap", "860", "431"],
    )]


def test_event_gated_response_tap_rejects_a_stale_event(
    tmp_path, monkeypatch,
):
    live_state = tmp_path / "live_state.json"
    live_state.write_text(
        json.dumps({
            "event_id": 22,
            "devices": {
                "V1-5": {"actions": {"chi_button": True}},
            },
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(controller, "LIVE_STATE", str(live_state))
    monkeypatch.setattr(
        controller,
        "adb_dev",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("stale action must not reach ADB")
        ),
    )

    result = exec_line(
        "tapactioneventfast V1-5 chi_button 21 715 431"
    )

    assert result.endswith("blocked: action event is not current")


def test_event_gated_transition_tap_rejects_a_stale_event(
    tmp_path, monkeypatch,
):
    live_state = tmp_path / "live_state.json"
    live_state.write_text(
        json.dumps({
            "event_id": 22,
            "devices": {
                "V1-5": {"actions": {"ready": True}},
            },
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(controller, "LIVE_STATE", str(live_state))
    monkeypatch.setattr(
        controller,
        "adb_dev",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("stale transition must not reach ADB")
        ),
    )

    result = exec_line(
        "tapactioneventfast V1-5 ready 21 765 610"
    )

    assert result.endswith("blocked: action event is not current")


def test_event_gated_choice_executes_only_inside_registered_popup(
    tmp_path, monkeypatch,
):
    live_state = tmp_path / "live_state.json"
    live_state.write_text(
        json.dumps({
            "event_id": 30,
            "devices": {
                "V1-5": {"actions": {"chi_choice_popup": True}},
            },
        }),
        encoding="utf-8",
    )
    calls = []
    monkeypatch.setattr(controller, "LIVE_STATE", str(live_state))
    monkeypatch.setattr(
        controller,
        "adb_dev",
        lambda name, args, **_kwargs: (
            calls.append((name, args)) or (0, "", "")
        ),
    )

    result = exec_line(
        "tapchoiceeventfast V1-5 chi_choice_popup 30 678 410"
    )
    blocked = exec_line(
        "tapchoiceeventfast V1-5 chi_choice_popup 30 1200 80"
    )

    assert "rc=0" in result
    assert blocked.endswith("blocked: unregistered choice point")
    assert calls == [(
        "V1-5",
        ["shell", "input", "mouse", "tap", "678", "410"],
    )]


def test_current_action_gate_requires_fresh_matching_state(
    tmp_path, monkeypatch,
):
    live_state = tmp_path / "live_state.json"
    live_state.write_text(
        json.dumps({
            "devices": {
                "V1-4": {"actions": {"pass_button": True}},
            },
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(controller, "LIVE_STATE", str(live_state))

    assert current_action_visible("V1-4", "pass_button")
    assert not current_action_visible("V1-5", "pass_button")


def test_current_action_gate_can_require_matching_event(
    tmp_path, monkeypatch,
):
    live_state = tmp_path / "live_state.json"
    live_state.write_text(
        json.dumps({
            "event_id": 10,
            "devices": {
                "V1-5": {"actions": {"discard_guide": True}},
            },
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(controller, "LIVE_STATE", str(live_state))

    assert current_action_visible(
        "V1-5", "discard_guide", expected_event_id=10,
    )
    assert not current_action_visible(
        "V1-5", "discard_guide", expected_event_id=11,
    )


def test_current_action_gate_prefers_the_device_action_event(
    tmp_path, monkeypatch,
):
    live_state = tmp_path / "live_state.json"
    live_state.write_text(
        json.dumps({
            "event_id": 30,
            "devices": {
                "V1-5": {
                    "action_event_id": 7,
                    "actions": {"discard_guide": True},
                },
            },
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(controller, "LIVE_STATE", str(live_state))

    assert current_action_visible(
        "V1-5", "discard_guide", expected_event_id=7,
    )
    assert not current_action_visible(
        "V1-5", "discard_guide", expected_event_id=30,
    )


def test_action_gate_rejects_wrong_point_before_adb(tmp_path, monkeypatch):
    monkeypatch.setattr(
        controller,
        "adb_dev",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("ADB should not be called")
        ),
    )

    result = exec_line("tapactionfast V1-4 pass_button 1145 470")

    assert result.endswith("blocked: unregistered action point")


def test_baojing_action_gate_registers_only_the_right_confirmation_point(
    monkeypatch,
):
    monkeypatch.setattr(
        controller,
        "current_action_visible",
        lambda *_args, **_kwargs: False,
    )
    monkeypatch.setattr(
        controller,
        "adb_dev",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("stale action must not reach ADB")
        ),
    )

    stale = exec_line(
        "tapactioneventfast V1-7 baojing_confirm 19 820 440"
    )
    wrong = exec_line(
        "tapactioneventfast V1-7 baojing_confirm 19 640 445"
    )

    assert stale.endswith("blocked: action event is not current")
    assert wrong.endswith("blocked: unregistered action point")


def test_discard_action_gate_rejects_stale_event_before_adb(
    monkeypatch,
):
    monkeypatch.setattr(
        controller,
        "current_action_visible",
        lambda *_args, **_kwargs: False,
    )
    monkeypatch.setattr(
        controller,
        "adb_dev",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("ADB should not be called")
        ),
    )

    result = exec_line(
        "swipeactionfast V1-5 discard_guide 10 "
        "289 665 289 350 450"
    )

    assert result.endswith("blocked: action event is not current")


def test_discard_action_gate_executes_registered_current_gesture(
    monkeypatch,
):
    calls = []
    monkeypatch.setattr(
        controller,
        "current_action_visible",
        lambda *_args, **_kwargs: True,
    )
    monkeypatch.setattr(
        controller,
        "adb_dev",
        lambda name, args, **_kwargs: (
            calls.append((name, args)) or (0, "", "")
        ),
    )

    result = exec_line(
        "swipeactionfast V1-5 discard_guide 10 "
        "289 665 289 350 450"
    )

    assert "rc=0" in result
    assert calls == [(
        "V1-5",
        [
            "shell", "input", "mouse", "swipe",
            "289", "665", "289", "350", "450",
        ],
    )]


def test_protected_tap_is_rejected_before_adb_call(monkeypatch):
    monkeypatch.setattr(
        controller,
        "adb_dev",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("ADB should not be called")
        ),
    )

    result = exec_line("tapfast V1-4 1235 45")

    assert result.endswith("blocked: protected profile/settings zone")


def test_live_state_marks_failed_captures_unavailable():
    state = build_live_state(123, {name: (False, "offline") for name in ("V1-4", "V1-5", "V1-6", "V1-7")})

    assert state["active_devices"] == []
    assert all(device["urgency"] == "unavailable" for device in state["devices"].values())
    assert all(device["capture_error"] == "offline" for device in state["devices"].values())


def test_stream_state_hard_separates_production_and_audit_views():
    states = {
        name: {
            "urgency": "idle",
            "active_actions": [],
            "actions": {"game_table": True},
            "frame": f"{name}.png",
            "stream_frame_id": index,
        }
        for index, name in enumerate(controller.DEVICES, start=1)
    }
    health = {
        name: {
            "backend": "persistent_h264_pyav",
            "frame_age_seconds": 0.1,
            "effective_fps_10s": 5.0,
        }
        for name in controller.DEVICES
    }

    state = build_stream_live_state(
        123, states, health, target="V1-5",
    )

    assert state["provenance"]["mode"] == "production_single_view"
    assert state["provenance"]["strategy_input_devices"] == ["V1-5"]
    assert state["devices"]["V1-5"]["strategy_eligible"] is True
    assert state["capture"]["devices"]["V1-5"]["stale"] is False
    assert state["capture"]["devices"]["V1-5"]["available"] is True
    assert state["capture"]["equal_conditions"] is True
    assert state["capture"]["all_available"] is True
    assert all(
        not device["strategy_eligible"]
        for name, device in state["devices"].items()
        if name != "V1-5"
    )


def test_stream_state_blocks_actions_when_target_frame_is_stale():
    states = {
        name: {
            "urgency": "discard",
            "active_actions": ["discard_guide"],
            "actions": {"discard_guide": True},
            "frame": f"{name}.png",
        }
        for name in controller.DEVICES
    }
    health = {
        name: {"frame_age_seconds": 0.1}
        for name in controller.DEVICES
    }
    health["V1-5"]["frame_age_seconds"] = 10.0

    state = build_stream_live_state(
        123, states, health, target="V1-5",
    )

    target = state["devices"]["V1-5"]
    assert target["urgency"] == "unavailable"
    assert target["active_actions"] == []
    assert target["actions"] == {}
    assert target["last_valid_urgency"] == "discard"
    assert target["capture"]["stale"] is True
    assert target["capture"]["available"] is False
    assert state["provenance"]["strategy_eligible"] is False


def test_stream_state_uses_fresh_remote_png_while_h264_is_stale():
    now = controller.time.time()
    states = {
        name: {
            "urgency": "idle",
            "active_actions": [],
            "actions": {"game_table": True},
            "frame": f"{name}.png",
        }
        for name in controller.DEVICES
    }
    states["V1-5"] = {
        "urgency": "navigation",
        "active_actions": ["android_home"],
        "actions": {"android_home": True},
        "frame": "V1-5.fallback.png",
        "capture_backend": "remote_png_fallback",
        "frame_captured_at_epoch": now,
    }
    health = {
        name: {"frame_age_seconds": 0.1}
        for name in controller.DEVICES
    }
    health["V1-5"]["frame_age_seconds"] = 20.0

    state = build_stream_live_state(
        123, states, health, target="V1-5",
    )

    target = state["devices"]["V1-5"]
    assert target["urgency"] == "navigation"
    assert target["actions"]["android_home"] is True
    assert target["capture"]["backend"] == "remote_png_fallback"
    assert target["capture"]["fallback_active"] is True
    assert target["capture"]["stream_frame_age_seconds"] == 20.0
    assert target["strategy_eligible"] is True
    assert state["provenance"]["strategy_eligible"] is True


def test_capture_health_snapshot_adds_png_only_devices(monkeypatch):
    now = controller.time.time()

    class Manager:
        def health(self):
            return {
                "V1-5": {
                    "backend": "persistent_h264_pyav",
                    "available": True,
                    "frame_age_seconds": 0.1,
                },
            }

    states = {
        "V1-4": {
            "capture_backend": "remote_png_fallback",
            "frame_captured_at_epoch": now - 0.4,
        },
    }
    monkeypatch.setattr(controller, "PNG_POLL_INTERVAL", 0.75)

    health = controller.capture_health_snapshot(
        Manager(), states, now_epoch=now,
    )

    assert health["V1-5"]["backend"] == "persistent_h264_pyav"
    assert health["V1-4"]["backend"] == "remote_png_poll"
    assert health["V1-4"]["available"] is True
    assert health["V1-4"]["frame_age_seconds"] == 0.4
    assert health["V1-6"]["available"] is False


def test_remote_png_fallback_is_classified_as_a_complete_frame(
    monkeypatch, tmp_path,
):
    frame = tmp_path / "V1-5.123.png"
    monkeypatch.setattr(controller, "FRAMES", str(tmp_path))
    monkeypatch.setattr(
        controller,
        "_capture_remote_png",
        lambda _name, _sequence: (
            frame.write_bytes(b"\x89PNG\r\n\x1a\nframe") is not None,
            "remote-png:13",
        ),
    )
    monkeypatch.setattr(
        controller,
        "action_snapshot",
        lambda path: {
            "urgency": "navigation",
            "active_actions": ["android_home"],
            "actions": {"android_home": True},
            "source": str(path),
        },
    )

    ok, state = controller.capture_remote_action_state("V1-5", 123)

    assert ok is True
    assert state["capture_backend"] == "remote_png_fallback"
    assert state["fallback_frame_id"] == 123
    assert state["actions"]["android_home"] is True


def test_action_signature_distinguishes_consecutive_response_tiles():
    tracker = ActionSignatureTracker(confirmation_hits=2)
    response = {
        "urgency": "response",
        "active_actions": ["chi_button", "pass_button"],
        "event_context": {
            "response_tile": "L4",
            "response_seat": "left",
        },
    }
    devices = {"V1-6": response}
    first = tracker.signature(devices)

    response["event_context"] = {
        "response_tile": "L3",
        "response_seat": "self",
    }
    candidate = tracker.signature(devices)
    confirmed = tracker.signature(devices)

    assert candidate == first
    assert confirmed != first


def test_action_signature_carries_context_across_one_missing_read():
    tracker = ActionSignatureTracker(confirmation_hits=2)
    response = {
        "urgency": "response",
        "active_actions": ["chi_button", "pass_button"],
        "event_context": {
            "response_tile": "L4",
            "response_seat": "left",
        },
    }
    first = tracker.signature({"V1-6": response})

    response["event_context"] = {}

    assert tracker.signature({"V1-6": response}) == first


def test_action_signature_ignores_case_wobble_for_same_rank_and_seat():
    tracker = ActionSignatureTracker(confirmation_hits=2)
    response = {
        "urgency": "response",
        "active_actions": ["peng_button", "pass_button"],
        "event_context": {
            "response_tile": "U7",
            "response_seat": "top",
        },
    }
    first = tracker.signature({"V1-7": response})
    response["event_context"]["response_tile"] = "L7"

    assert tracker.signature({"V1-7": response}) == first
    assert tracker.signature({"V1-7": response}) == first


def test_device_action_event_ignores_other_device_changes():
    signature_tracker = ActionSignatureTracker(confirmation_hits=1)
    event_tracker = DeviceActionEventTracker()
    devices = {
        "V1-4": {
            "urgency": "response",
            "active_actions": ["chi_button", "pass_button"],
            "event_context": {
                "response_tile": "L4",
                "response_seat": "left",
            },
        },
        "V1-5": {
            "urgency": "idle",
            "active_actions": [],
        },
    }

    event_tracker.update(
        devices, signature_tracker.signatures(devices),
    )
    first_v14 = devices["V1-4"]["action_event_id"]
    first_v15 = devices["V1-5"]["action_event_id"]
    devices["V1-5"].update({
        "urgency": "discard",
        "active_actions": ["discard_guide"],
    })
    changed = event_tracker.update(
        devices, signature_tracker.signatures(devices),
    )

    assert changed == ["V1-5"]
    assert devices["V1-4"]["action_event_id"] == first_v14
    assert devices["V1-5"]["action_event_id"] == first_v15 + 1


def test_h264_failure_uses_cooldown_before_retry(monkeypatch):
    controller._record_h264_failure("V1-4", now=100.0)

    assert controller._should_try_h264("V1-4", now=110.0) is False
    assert controller._should_try_h264("V1-4", now=131.0) is True

    controller._record_h264_success("V1-4")
    assert controller._should_try_h264("V1-4", now=100.0) is True


def test_h264_is_the_uniform_default_backend():
    assert controller.CAPTURE_BACKEND == "persistent_h264"
    assert controller.STREAM_DEVICES == tuple(controller.DEVICES)
    assert controller.STREAM_AUDIT_FPS == controller.STREAM_TARGET_FPS
    assert controller.STREAM_ANALYSIS_FPS <= controller.STREAM_TARGET_FPS
    assert controller.STREAM_REMOTE_PNG_FALLBACK is False


def test_stream_analysis_throttles_without_reducing_capture_fps():
    frame = SimpleNamespace(frame_id=12)

    assert controller.should_analyze_stream_frame(
        frame,
        last_frame_id=11,
        last_analysis_at=10.0,
        now=10.49,
        analysis_fps=2.0,
    ) is False
    assert controller.should_analyze_stream_frame(
        frame,
        last_frame_id=11,
        last_analysis_at=10.0,
        now=10.5,
        analysis_fps=2.0,
    ) is True
    assert controller.should_analyze_stream_frame(
        frame,
        last_frame_id=12,
        last_analysis_at=0.0,
        now=10.5,
        analysis_fps=2.0,
    ) is False


def test_opening_guide_collects_and_event_binds_sixteen_raw_frames(
    monkeypatch, tmp_path,
):
    frames = [
        SimpleNamespace(
            frame_id=100 + index,
            monotonic_time=50.0 + index * 0.125,
            wall_time=1000.0 + index * 0.125,
            image=object(),
        )
        for index in range(16)
    ]

    class Manager:
        def latest(self, _device):
            return frames[0]

        def after(self, _device, frame_id, *, limit=None):
            result = [item for item in frames if item.frame_id > frame_id]
            return result[:limit]

    written = []

    def write_frame(device, frame_id, _image):
        written.append((device, frame_id))
        return True, 1

    monkeypatch.setattr(controller, "FRAMES", str(tmp_path))
    state = {
        "actions": {"discard_guide": True},
        "stream_frame_id": 100,
    }
    memory = {}

    assert controller.update_opening_guide_burst(
        Manager(),
        "V1-5",
        state,
        memory,
        frame_writer=write_frame,
    ) is True
    burst = state["opening_guide_burst"]
    assert burst["complete"] is True
    assert len(burst["frames"]) == 16
    assert [frame_id for _device, frame_id in written] == list(
        range(100, 116),
    )

    live = {
        "devices": {
            "V1-5": {
                "action_event_id": 7,
                "opening_guide_burst": burst,
            },
        },
    }
    assert controller.bind_opening_guide_burst_identity(
        live, "V1-5", memory,
    ) is True
    assert burst["controller_action_event_id"] == 7

    live["devices"]["V1-5"]["action_event_id"] = 8
    assert controller.bind_opening_guide_burst_identity(
        live, "V1-5", memory,
    ) is False
    assert memory == {}
    assert "opening_guide_burst" not in live["devices"]["V1-5"]


def test_stale_h264_restart_waits_for_grace_and_is_rate_limited(
    monkeypatch,
):
    calls = []

    class Manager:
        def restart(self, name):
            calls.append(name)
            return True

    monkeypatch.setattr(controller, "STREAM_STARTUP_GRACE_SECONDS", 8.0)
    monkeypatch.setattr(controller, "STREAM_RESTART_INTERVAL", 5.0)
    attempts = {}

    assert controller.restart_stale_streams(
        Manager(),
        ["V1-4", "V1-5"],
        attempts,
        now=107.0,
        started_at=100.0,
    ) == []
    assert controller.restart_stale_streams(
        Manager(),
        ["V1-4", "V1-5"],
        attempts,
        now=108.0,
        started_at=100.0,
    ) == ["V1-4", "V1-5"]
    assert controller.restart_stale_streams(
        Manager(),
        ["V1-4"],
        attempts,
        now=110.0,
        started_at=100.0,
    ) == []
    assert calls == ["V1-4", "V1-5"]


def test_only_cleanly_finished_h264_stream_is_decoded():
    assert _complete_h264_stream(0, b"complete") is True
    assert _complete_h264_stream(-9, b"partial-but-decodable") is False
    assert _complete_h264_stream(0, b"") is False


def test_capture_uses_only_uniform_exec_out_png(monkeypatch):
    monkeypatch.setattr(
        controller,
        "_capture_exec_out_png",
        lambda name, sequence: (
            True,
            f"uniform-exec-out-png:{name}:{sequence}",
        ),
    )
    monkeypatch.setattr(
        controller.subprocess,
        "Popen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("uniform capture must not start screenrecord")
        ),
    )

    assert controller.capture("V1-4", 123) == (
        True,
        "uniform-exec-out-png:V1-4:123",
    )


def test_uniform_exec_out_png_uses_one_short_lived_command(
    monkeypatch, tmp_path,
):
    calls = []
    payload = b"\x89PNG\r\n\x1a\nframe"

    def fake_adb(_name, args, **kwargs):
        calls.append((args, kwargs))
        return 0, payload, ""

    monkeypatch.setattr(controller, "FRAMES", str(tmp_path))
    monkeypatch.setattr(controller, "adb_dev", fake_adb)

    ok, info = controller._capture_exec_out_png("V1-4", 123)

    assert ok is True
    assert info == "uniform-exec-out-png:13"
    assert (tmp_path / "V1-4.123.png").read_bytes() == payload
    assert calls == [(
        ["exec-out", "screencap", "-p"],
        {"timeout": controller.CAPTURE_TIMEOUT, "binary": True},
    )]


def test_uniform_live_state_reports_equal_capture_conditions(
    monkeypatch, tmp_path,
):
    monkeypatch.setattr(controller, "FRAMES", str(tmp_path))
    monkeypatch.setattr(
        controller,
        "action_snapshot",
        lambda frame: {
            "frame": frame,
            "urgency": "idle",
            "active_actions": [],
            "actions": {},
        },
    )
    sequence = 123
    for name in controller.DEVICES:
        (tmp_path / f"{name}.{sequence}.png").write_bytes(
            b"\x89PNG\r\n\x1a\nframe"
        )
    results = {
        name: (True, "uniform-exec-out-png:13")
        for name in controller.DEVICES
    }

    state = build_live_state(
        sequence,
        results,
        capture_durations_ms={
            name: 120.0 for name in controller.DEVICES
        },
    )

    assert state["capture"]["backend"] == "uniform_exec_out_png"
    assert state["capture"]["equal_conditions"] is True
    assert state["capture"]["all_available"] is True
    assert {
        item["backend"]
        for item in state["capture"]["devices"].values()
    } == {"uniform_exec_out_png"}


def test_remote_png_fallback_uses_device_file_and_publishes_frame(
    monkeypatch, tmp_path,
):
    calls = []

    def fake_adb(_name, args, **_kwargs):
        calls.append(args)
        if args[0] == "pull":
            with open(args[2], "wb") as stream:
                stream.write(b"\x89PNG\r\n\x1a\nframe")
        return 0, "", ""

    monkeypatch.setattr(controller, "FRAMES", str(tmp_path))
    monkeypatch.setattr(controller, "adb_dev", fake_adb)

    ok, info = controller._capture_remote_png("V1-4", 123)

    assert ok is True
    assert info == "remote-png:13"
    assert (tmp_path / "V1-4.123.png").read_bytes().startswith(b"\x89PNG")
    assert calls[0][:3] == ["shell", "screencap", "-p"]
    assert calls[1][0] == "pull"
    assert calls[-1][:3] == ["shell", "rm", "-f"]


def test_command_loop_processes_without_waiting_for_capture(monkeypatch, tmp_path):
    stop_event = threading.Event()
    calls = []

    def process_once():
        calls.append(True)
        stop_event.set()

    monkeypatch.setattr(controller, "CMDS", str(tmp_path))
    monkeypatch.setattr(controller, "process_commands", process_once)

    command_loop(stop_event)

    assert calls == [True]


def test_transient_command_read_lock_keeps_the_action_queued(
    monkeypatch, tmp_path,
):
    commands = tmp_path / "commands"
    done = commands / "done"
    commands.mkdir()
    done.mkdir()
    command = commands / "0001-action.cmd"
    command.write_text("tapfast V1-4 640 350\n", encoding="utf-8")
    real_open = open
    attempts = {"read": 0}

    def locked_once(path, mode="r", *args, **kwargs):
        if str(path) == str(command) and "r" in mode:
            attempts["read"] += 1
            if attempts["read"] == 1:
                raise PermissionError("transient sharing violation")
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(controller, "CMDS", str(commands))
    monkeypatch.setattr(controller, "DONE", str(done))
    monkeypatch.setattr("builtins.open", locked_once)
    monkeypatch.setattr(
        controller, "exec_line", lambda line: f"executed:{line}",
    )

    controller.process_commands()

    assert command.exists()
    assert not list(done.iterdir())

    controller.process_commands()

    assert not command.exists()
    assert (done / command.name).exists()
    assert (done / f"{command.name}.out").read_text(
        encoding="utf-8",
    ) == "executed:tapfast V1-4 640 350"
    receipt = json.loads(
        (tmp_path / "command-receipts.json").read_text(encoding="utf-8")
    )["receipts"][command.name]
    assert receipt["status"] == "rejected"
    assert receipt["records"] == [{
        "command": "tapfast V1-4 640 350",
        "output": "executed:tapfast V1-4 640 350",
        "accepted": False,
    }]


def test_controller_receipt_distinguishes_dispatched_and_blocked_actions(
    monkeypatch, tmp_path,
):
    commands = tmp_path / "commands"
    done = commands / "done"
    commands.mkdir()
    done.mkdir()
    accepted = commands / "0001-accepted.cmd"
    blocked = commands / "0002-blocked.cmd"
    accepted.write_text("accepted\n", encoding="utf-8")
    blocked.write_text("blocked\n", encoding="utf-8")
    monkeypatch.setattr(controller, "CMDS", str(commands))
    monkeypatch.setattr(controller, "DONE", str(done))
    monkeypatch.setattr(
        controller,
        "exec_line",
        lambda line: (
            "V1-6 swipeactionfast discard_guide event=91 rc=0"
            if line == "accepted"
            else "V1-6 swipeactionfast discard_guide blocked: stale event"
        ),
    )

    controller.process_commands()

    receipts = json.loads(
        (tmp_path / "command-receipts.json").read_text(encoding="utf-8")
    )["receipts"]
    accepted_receipt = receipts[accepted.name]
    blocked_receipt = receipts[blocked.name]
    assert accepted_receipt["status"] == "accepted"
    assert accepted_receipt["records"][0]["accepted"] is True
    assert blocked_receipt["status"] == "rejected"
    assert blocked_receipt["records"][0]["accepted"] is False


def test_controller_receipt_store_is_bounded(monkeypatch, tmp_path):
    commands = tmp_path / "commands"
    done = commands / "done"
    commands.mkdir()
    done.mkdir()
    monkeypatch.setattr(controller, "CMDS", str(commands))
    monkeypatch.setattr(controller, "DONE", str(done))
    monkeypatch.setattr(controller, "COMMAND_RECEIPT_CAPACITY", 8)
    monkeypatch.setattr(
        controller,
        "exec_line",
        lambda _line: "V1-6 tapactioneventfast pass event=1 rc=0",
    )

    for index in range(20):
        command = commands / f"{index:04d}.cmd"
        command.write_text("pass\n", encoding="utf-8")
        controller.process_commands()

    payload = json.loads(
        (tmp_path / "command-receipts.json").read_text(encoding="utf-8")
    )
    assert payload["capacity"] == 8
    assert list(payload["receipts"]) == [f"{index:04d}.cmd" for index in range(12, 20)]
    assert not list(done.glob("*.receipt.json"))
