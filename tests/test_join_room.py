import json
from types import SimpleNamespace

import pytest

from tools.adb.join_room import (
    ClientRoomJoiner,
    client_is_in_room,
    load_resume_state,
    load_room_handoff,
    room_code_is_valid,
    room_keypad_commands,
)


def test_room_code_requires_exactly_six_digits():
    assert room_code_is_valid("591896")
    assert not room_code_is_valid("59189")
    assert not room_code_is_valid("5918960")
    assert not room_code_is_valid("591A96")


def test_room_number_maps_to_calibrated_keypad_points():
    assert room_keypad_commands("591896") == [
        (554, 449),
        (725, 555),
        (383, 343),
        (554, 555),
        (725, 555),
        (725, 449),
    ]


@pytest.mark.parametrize("action", [
    "pregame_room",
    "dealing",
    "round_reveal_confirm",
    "game_table",
])
def test_client_in_room_accepts_waiting_or_started_game(action):
    assert client_is_in_room({"actions": {action: True}})


@pytest.mark.parametrize("action", [
    "android_home",
    "lobby",
    "room_not_found_popup",
    "room_number_input",
])
def test_client_in_room_rejects_known_wrong_pages(action):
    assert not client_is_in_room({
        "actions": {action: True, "game_table": True},
    })


def test_client_in_room_distinguishes_android_settings_from_game_drawer():
    assert not client_is_in_room({"actions": {"system_settings": True}})
    assert client_is_in_room({
        "actions": {"system_settings": True, "game_table": True},
    })


def test_handoff_requires_unchanged_ai_evidence(tmp_path):
    source = tmp_path / "room.png"
    source.write_bytes(b"room evidence")
    import hashlib

    handoff = tmp_path / "handoff.json"
    handoff.write_text(json.dumps({
        "schema": "mayou.room-handoff.v1",
        "action": "join_clients",
        "room_code": "591896",
        "clients": ["V1-5", "V1-6", "V1-7"],
        "source_frame": str(source),
        "source_frame_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }), encoding="utf-8")

    assert load_room_handoff(handoff)["room_code"] == "591896"

    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="missing or changed"):
        load_room_handoff(handoff)


def test_resume_state_requires_matching_verified_digit_boundary(tmp_path):
    state = tmp_path / "state.json"
    payload = {
        "schema": "mayou.client-room-join.v1",
        "stage": "entering_room_code",
        "clients": ["V1-5", "V1-6", "V1-7"],
        "room_code": "591896",
        "completed_digits": 2,
    }
    state.write_text(json.dumps(payload), encoding="utf-8")

    assert load_resume_state(
        state,
        clients=["V1-5", "V1-6", "V1-7"],
        room_code="591896",
    )["completed_digits"] == 2

    payload["completed_digits"] = 6
    state.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="not safely resumable"):
        load_resume_state(
            state,
            clients=["V1-5", "V1-6", "V1-7"],
            room_code="591896",
        )


def test_resume_run_enters_only_next_verified_digit(monkeypatch, tmp_path):
    resume_state = {
        "schema": "mayou.client-room-join.v1",
        "stage": "entering_room_code",
        "clients": ["V1-5"],
        "room_code": "591896",
        "completed_digits": 2,
        "commands": [],
        "observations": [],
    }
    joiner = ClientRoomJoiner(
        clients=["V1-5"],
        devices={"V1-5": "serial-5"},
        room_code="591896",
        wait_seconds=0,
        output_dir=tmp_path / "output",
        state_path=tmp_path / "state.json",
        resume_state=resume_state,
        max_digits_per_run=1,
    )
    monkeypatch.setattr(
        joiner,
        "connect_all",
        lambda: {"V1-5": {"ok": True}},
    )
    monkeypatch.setattr(
        joiner,
        "capture_all",
        lambda _label: {
            "V1-5": {
                "frame": "frame.png",
                "active_actions": ["room_number_input"],
                "state": {"actions": {"room_number_input": True}},
                "error": None,
            },
        },
    )
    taps = []
    monkeypatch.setattr(
        joiner,
        "tap_batch",
        lambda point, label: taps.append((point, label)),
    )

    result = joiner.run()

    assert result["stage"] == "entering_room_code"
    assert result["completed_digits"] == 3
    assert taps == [((383, 343), "enter_digit_3_1")]


def test_partial_batch_failure_is_preserved_in_command_log(
    monkeypatch, tmp_path,
):
    joiner = ClientRoomJoiner(
        clients=["V1-6", "V1-7"],
        devices={"V1-6": "serial-6", "V1-7": "serial-7"},
        room_code="591896",
        wait_seconds=0,
        output_dir=tmp_path,
    )

    def fake_adb(serial, *_args, **_kwargs):
        failed = serial == "serial-7"
        return SimpleNamespace(
            returncode=1 if failed else 0,
            stdout=b"",
            stderr=b"tap failed" if failed else b"",
        )

    monkeypatch.setattr(joiner, "adb", fake_adb)

    with pytest.raises(RuntimeError, match="V1-7"):
        joiner.tap_batch((1190, 670), "open_room_input")

    assert [(item["device"], item["ok"]) for item in joiner.commands] == [
        ("V1-6", True),
        ("V1-7", False),
    ]


def test_selected_retry_only_taps_delayed_client(monkeypatch, tmp_path):
    joiner = ClientRoomJoiner(
        clients=["V1-5", "V1-6", "V1-7"],
        devices={
            "V1-5": "serial-5",
            "V1-6": "serial-6",
            "V1-7": "serial-7",
        },
        room_code="184021",
        wait_seconds=0,
        output_dir=tmp_path,
    )
    tapped = []

    def fake_tap(device, point, label):
        tapped.append((device, point, label))
        return {"device": device, "ok": True, "error": None}

    monkeypatch.setattr(joiner, "_tap_one", fake_tap)

    joiner.tap_selected((383, 343), "retry_digit_6_1", ["V1-6"])

    assert tapped == [("V1-6", (383, 343), "retry_digit_6_1")]
