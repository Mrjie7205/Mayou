import subprocess

from tools.adb.clean_lobby import LobbyCleaner, lobby_is_clean, update_clean_streaks


def state(**actions):
    return {"actions": actions}


def test_clean_lobby_requires_lobby_without_blockers():
    assert lobby_is_clean(state(lobby=True))
    assert not lobby_is_clean(state(lobby=False))
    assert not lobby_is_clean(state(lobby=True, welfare_popup=True))
    assert not lobby_is_clean(state(lobby=True, promotion_popup=True))


def test_clean_streak_resets_on_any_blocked_frame():
    streaks = {"V1-4": 1, "V1-5": 2}

    updated = update_clean_streaks(streaks, {
        "V1-4": {"clean": True},
        "V1-5": {"clean": False},
    })

    assert updated == {"V1-4": 2, "V1-5": 0}


def test_capture_timeout_is_a_device_failure_not_a_batch_crash(
    monkeypatch, tmp_path,
):
    cleaner = LobbyCleaner(
        {"V1-4": "127.0.0.1:61000"},
        wait_seconds=0,
        attempts=1,
        output_dir=tmp_path,
    )
    monkeypatch.setattr(
        cleaner,
        "adb",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            subprocess.TimeoutExpired("adb", 30)
        ),
    )

    result = cleaner.capture_device("V1-4", 1)

    assert result["clean"] is False
    assert result["frame"] is None
    assert "screencap failed" in result["error"]


def test_cleaner_runs_every_configured_attempt(monkeypatch, tmp_path):
    cleaner = LobbyCleaner(
        {"V1-4": "127.0.0.1:61000"},
        wait_seconds=0,
        attempts=5,
        required_clean=2,
        settle_wait_seconds=0,
        output_dir=tmp_path,
    )
    restarts = []
    monkeypatch.setattr(cleaner, "connect", lambda _serial: (True, "device"))
    monkeypatch.setattr(
        cleaner,
        "restart_device",
        lambda device: restarts.append(device) or {"ok": True, "error": ""},
    )
    monkeypatch.setattr(
        cleaner,
        "capture_device",
        lambda _device, _attempt: {
            "clean": True,
            "frame": "frame.png",
            "error": None,
        },
    )

    result = cleaner.run()

    assert result["success"] is True
    assert [item["phase"] for item in result["attempts"]] == [
        "restart",
        "restart",
        "restart",
        "restart",
        "restart",
        "settle",
    ]
    assert restarts == ["V1-4"] * 5


def test_cleaner_rejects_lobby_that_auto_returns_to_room(
    monkeypatch, tmp_path,
):
    cleaner = LobbyCleaner(
        {"V1-4": "127.0.0.1:61000"},
        wait_seconds=0,
        attempts=2,
        required_clean=2,
        settle_checks=1,
        settle_wait_seconds=0,
        output_dir=tmp_path,
    )
    captures = iter((True, True, False))
    monkeypatch.setattr(cleaner, "connect", lambda _serial: (True, "device"))
    monkeypatch.setattr(
        cleaner,
        "restart_device",
        lambda _device: {"ok": True, "error": ""},
    )
    monkeypatch.setattr(
        cleaner,
        "capture_device",
        lambda _device, _attempt: {
            "clean": next(captures),
            "frame": "frame.png",
            "error": None,
        },
    )

    result = cleaner.run()

    assert result["success"] is False
    assert [item["phase"] for item in result["attempts"]] == [
        "restart",
        "restart",
        "settle",
    ]
    assert result["attempts"][-1]["clean_streaks"] == {"V1-4": 0}


def test_cleaner_settles_without_more_restarts_after_slow_launch(
    monkeypatch, tmp_path,
):
    cleaner = LobbyCleaner(
        {"V1-7": "127.0.0.1:61000"},
        wait_seconds=0,
        attempts=1,
        required_clean=1,
        settle_checks=2,
        settle_wait_seconds=0,
        output_dir=tmp_path,
    )
    restarts = []
    captures = iter((False, True))
    monkeypatch.setattr(cleaner, "connect", lambda _serial: (True, "device"))
    monkeypatch.setattr(
        cleaner,
        "restart_device",
        lambda device: restarts.append(device) or {"ok": True, "error": ""},
    )
    monkeypatch.setattr(
        cleaner,
        "capture_device",
        lambda _device, _attempt: {
            "clean": next(captures),
            "frame": "frame.png",
            "error": None,
        },
    )

    result = cleaner.run()

    assert result["success"] is True
    assert [item["phase"] for item in result["attempts"]] == [
        "restart",
        "settle",
    ]
    assert restarts == ["V1-7"]
