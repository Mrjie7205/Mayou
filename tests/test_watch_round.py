"""Offline guards for the portable field-test launcher. Never starts ADB."""

import json

import numpy as np
import pytest


def test_round_entry_needs_matching_layout():
    from tools.adb.watch_round import entry_point

    lobby = np.full((720, 1280, 3), 158, np.uint8)
    end = np.full_like(lobby, 35)
    assert entry_point(lobby, [], lobby, None) == (415, 224)
    assert entry_point(lobby, ["game_table"], lobby, end) is None
    assert entry_point(lobby[:640], [], lobby, end) is None
    assert entry_point(end, [], lobby, end) is None
    assert entry_point(end, ["round_settlement"], lobby, None) is None
    assert entry_point(end, ["round_settlement"], lobby, end) == (834, 661)
    obstructed = end.copy()
    obstructed[642:685, 766:909] = 210
    assert entry_point(obstructed, ["round_settlement"], lobby, end) is None


def test_previous_result_and_session_must_be_valid(tmp_path):
    from tools.adb.watch_round import check_round

    check_round(tmp_path, 1)
    for n in (0, 2, 4):
        with pytest.raises(ValueError):
            check_round(tmp_path, n)
    prior = tmp_path / "01"
    prior.mkdir()
    (prior / "settled.json").write_text('{"round":1}')
    for bal in (1999, 2000):
        (prior / "result.json").write_text(
            json.dumps({"round": 1, "balance_after": bal})
        )
        if bal < 2000:
            with pytest.raises(ValueError):
                check_round(tmp_path, 2)
        else:
            check_round(tmp_path, 2)
    with pytest.raises(ValueError):
        check_round(tmp_path, 1)


def test_previous_settlement_is_not_the_new_result(tmp_path, monkeypatch):
    import time
    from types import SimpleNamespace
    from tools.adb import watch_round as wr

    end = np.full((720, 1280, 3), 35, np.uint8)
    lobby = np.full_like(end, 158)
    (tmp_path / "PLAY").touch()
    (tmp_path / "shots").mkdir()
    target = "V1-9"
    serial = "127.0.0.1:60901"
    frames = iter(
        ["round_settlement", "round_settlement", "game_table", "round_settlement"]
    )
    history = []

    def latest(_):
        action = next(frames)
        history.append(action)
        device = {
            "actions": {action: True},
            "capture": {"available": True},
            "strategy_eligible": True,
        }
        (tmp_path / "live_state.json").write_text(
            json.dumps({"devices": {target: device}})
        )
        return SimpleNamespace(frame_id=len(history), image=end, wall_time=time.time())

    (tmp_path / "validation").mkdir()
    (tmp_path / "validation/live.json").write_text('{"bridge":{"ready":true}}')
    calls = []
    monkeypatch.setattr(
        wr.controller, "_ACTIVE_STREAM_MANAGER", SimpleNamespace(latest=latest)
    )
    monkeypatch.setattr(wr.controller, "DEVICES", {target: serial})
    monkeypatch.setattr(wr.subprocess, "run", lambda args, **kw: calls.append(args))
    monkeypatch.setattr(wr, "set_operation_mode", lambda *args, **kw: None)
    session = SimpleNamespace(
        root=tmp_path,
        target=target,
        serial=serial,
        error="",
        control=SimpleNamespace(
            execution={}, mode_path=tmp_path / "mode.json", message=""
        ),
        stopped=SimpleNamespace(wait=lambda _: len(history) >= 4),
        start=lambda: None,
        _freeze=lambda _: None,
        stop=lambda: None,
    )
    wr.watch(session, 2, lobby, end)
    assert len(calls) == 1
    assert calls[0][-3:] == ["tap", "834", "661"]
    assert len(history) == 4
    assert json.loads((tmp_path / "settled.json").read_text())["frame"] == 4
