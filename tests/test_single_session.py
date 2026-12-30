"""End-to-end single-device checks. Input is fixture images, never a phone."""

import json
import subprocess
import time
from pathlib import Path

import pytest
from src.state.operation_mode import set_operation_mode
from tools.adb import controller

TARGET = "V1-6"


@pytest.fixture
def configured(tmp_path, monkeypatch):
    for attr in (
        "DEVICES",
        "SINGLE_MODE",
        "STREAM_TARGET",
        "STREAM_DEVICES",
        "STREAM_TARGET_FPS",
        "RUNTIME",
        "FRAMES",
        "STATUS",
        "LIVE_STATE",
        "STREAM_REMOTE_PNG_FALLBACK",
    ):
        monkeypatch.setattr(controller, attr, getattr(controller, attr))
    controller.configure_single(TARGET, "62900", tmp_path)
    return tmp_path


def test_observer_only_configures_one_stream_and_blocks_legacy_transport(
    configured, monkeypatch
):
    monkeypatch.setattr(
        controller, "run", lambda *_a, **_k: pytest.fail("unexpected adb")
    )
    assert controller.STREAM_DEVICES == (TARGET,)
    assert controller.DEVICES == {TARGET: "127.0.0.1:62900"}
    for cmd in (
        "tapfast V1-6 600 610",
        "tapactioneventfast all hu_button 1 1005 431",
        "tapactioneventfast V1-5 hu_button 1 1005 431",
    ):
        assert "blocked" in controller.exec_line(cmd)


def test_panel_closes_without_starting_device(configured):
    from PySide6.QtWidgets import QApplication
    from tools.run_single import SingleWindow
    from tools.adb.single_session import SingleSession

    _app = QApplication.instance() or QApplication([])
    session = SingleSession(TARGET, "127.0.0.1:62900", root=configured)
    panel = SingleWindow(session)
    assert panel._live_state_path == configured / "validation" / "live.json"
    assert panel._paused and not panel.step.isEnabled()
    panel._mode_combo.setCurrentIndex(panel._mode_combo.findData("step_confirm"))
    panel._refresh_control()
    assert panel.step.isEnabled()
    panel.close()
    assert session.stopped.is_set()


def test_real_bridge_sends_one_mock_gesture_from_one_view(configured, monkeypatch):
    from tools.adb.single_session import SingleSession, bridge_command
    from src.recognize.perception import action_snapshot
    from types import SimpleNamespace
    import cv2

    root = configured
    fixture = next(
        Path("tests/cv_fixtures").rglob("room834977-v1-5-opening.png")
    ).resolve()
    image = cv2.imread(str(fixture))
    action = action_snapshot(str(fixture))
    assert action["urgency"] == "discard"
    session = SingleSession(TARGET, "127.0.0.1:62900", root=root)
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        return 0, "", ""

    monkeypatch.setattr(controller, "run", fake_run)
    frame = SimpleNamespace(image=image, wall_time=time.time())
    monkeypatch.setattr(
        controller, "_ACTIVE_STREAM_MANAGER", SimpleNamespace(latest=lambda _: frame)
    )
    set_operation_mode(
        "auto",
        actions_frozen=False,
        path=root / "operation-mode.json",
        commands_dir=root / "commands",
    )
    output = root / "validation" / "live.json"
    history = []
    process = subprocess.Popen(
        bridge_command(root, TARGET),
        stdout=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        for i in range(1, 8):
            now = time.time()
            frame.wall_time = now
            device = {
                **action,
                "frame": str(fixture),
                "stream_frame_id": i,
                "action_event_id": 1,
                "frame_captured_at_epoch": now,
            }
            live = controller.build_stream_live_state(
                int(now * 1000),
                {TARGET: device},
                {
                    TARGET: dict(
                        frame_age_seconds=0.01,
                        available=True,
                        backend="persistent_h264_pyav",
                    )
                },
                target=TARGET,
            )
            live["event_id"] = 1
            controller.write_live_state(live)
            deadline = time.monotonic() + 12
            while time.monotonic() < deadline:
                assert process.poll() is None
                if output.exists():
                    state = json.loads(output.read_text(encoding="utf8"))
                    if state.get("input", {}).get("target_frame_id") == i:
                        break
                time.sleep(0.03)
            else:
                pytest.fail("no bridge output")
            assert state["provenance"]["strategy_input_devices"] == [TARGET]
            history.append(
                (
                    state["decision"].get("reason"),
                    state["ledger"]["health"],
                    state["decision"].get("code"),
                )
            )
            session.control.tick(state, live)
            if calls:
                break
        assert len(calls) == 1, history
        assert calls[0][:6] == [
            "-s",
            "127.0.0.1:62900",
            "shell",
            "input",
            "mouse",
            "swipe",
        ]
        assert calls[0][-5:] == ["411", "665", "411", "350", "450"]
        assert session.control.execution["code"] == "L5"
    finally:
        process.terminate()
        process.wait(timeout=8)
        session.stop()


def test_last_frame_lost_the_hu_button(configured, monkeypatch):
    from types import SimpleNamespace
    from tools.adb.single_session import SingleSession
    import numpy as np

    session = SingleSession(TARGET, "127.0.0.1:62900", root=configured)
    set_operation_mode(
        "auto",
        actions_frozen=False,
        path=session.control.mode_path,
        commands_dir=configured / "commands",
    )
    session.control.authorized_mode = "auto"
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame = SimpleNamespace(image=image, wall_time=time.time())
    monkeypatch.setattr(
        controller, "_ACTIVE_STREAM_MANAGER", SimpleNamespace(latest=lambda _: frame)
    )
    monkeypatch.setattr(
        controller, "exec_line", lambda line: pytest.fail("button already gone")
    )
    assert "blocked" in session._dispatch(
        "tapactioneventfast V1-6 hu_button 5 1005 431"
    )


@pytest.mark.parametrize("target", [TARGET, "V1-9"])
def test_whole_session_on_fake_stream(configured, monkeypatch, target):
    import cv2
    from types import SimpleNamespace
    from tools.adb.single_session import SingleSession
    from src.state.operation_mode import read_operation_mode

    image = cv2.imread(
        str(next(Path("tests/cv_fixtures").rglob("room834977-v1-5-opening.png")))
    )
    calls = []

    def run(args, **_kwargs):
        calls.append(args)
        assert args[:2] in (["connect", "127.0.0.1:62900"], ["-s", "127.0.0.1:62900"])
        return 0, "device" if args[-1] == "get-state" else "", ""

    class Replay:
        available = True
        stopped = False

        def __init__(self, devices, **_kwargs):
            assert devices == {target: "127.0.0.1:62900"}
            self.workers = devices

        def start(self):
            pass

        def stop(self):
            Replay.stopped = True

        def health(self):
            return {
                target: dict(
                    frame_age_seconds=0.02,
                    available=True,
                    backend="persistent_h264_pyav",
                )
            }

        def after(self, *args, **kwargs):
            return []

        def latest(self, name):
            assert name == target
            return SimpleNamespace(
                device=target,
                frame_id=int(time.time() * 10),
                image=image,
                wall_time=time.time(),
                monotonic_time=time.monotonic(),
                quality=SimpleNamespace(to_dict=lambda: {"accepted": True}),
            )

    monkeypatch.setattr(controller, "run", run)
    monkeypatch.setattr(controller, "acquire_controller_mutex", lambda: True)
    monkeypatch.setattr(controller, "StreamCaptureManager", Replay)
    session = SingleSession(target, "127.0.0.1:62900", root=configured)

    def touch():
        return [a for a in calls if "input" in a]

    session.start()
    try:
        end = time.monotonic() + 18
        while (
            time.monotonic() < end
            and not session.error
            and not session.stopped.is_set()
        ):
            if "建议已就绪" in session.control.message:
                assert not touch()
                break
            time.sleep(0.04)
        else:
            pytest.fail(session.error or session.control.message)
        set_operation_mode(
            "auto",
            actions_frozen=False,
            path=session.control.mode_path,
            commands_dir=configured / "commands",
        )
        while time.monotonic() < end and not touch() and not session.error:
            time.sleep(0.04)
        assert len(touch()) == 1, session.error
        set_operation_mode(
            "auto",
            actions_frozen=True,
            path=session.control.mode_path,
            commands_dir=configured / "commands",
        )
        time.sleep(0.35)
        assert len(touch()) == 1
    finally:
        session.stop()
    assert Replay.stopped
    assert not session._worker.is_alive()
    assert read_operation_mode(session.control.mode_path)["mode"] == "observe"
    assert not (configured / "commands").exists()
