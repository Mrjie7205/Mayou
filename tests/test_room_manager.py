import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import pytest

from tools.adb.room_manager import (
    CREATE_TRANSITION_GRACE,
    EXIT_TO_LOBBY_CONFIRM_POINT,
    FINAL_ALL_DEVICE_WAIT,
    LOGIN_WECHAT_POINT,
    RoomManager,
    SHARE_OVERLAY_DISMISS_POINT,
    client_is_in_room,
    has_exit_to_lobby_dialog,
    has_share_overlay,
    guarded_step,
    room_keypad_commands,
    rounds_selected,
    rounds_24_selected,
)


def test_guarded_step_stays_observe_only_without_action_lease(monkeypatch):
    manager = RoomManager(
        host="V1-4", rounds=8, dry_run=True, start_now=True,
    )
    advanced = []
    monkeypatch.setattr(
        "tools.adb.room_manager.actions_allowed", lambda: False,
    )
    monkeypatch.setattr(manager, "step", lambda payload: advanced.append(payload))

    assert guarded_step(manager, {"devices": {}}) is False
    assert advanced == []
    assert manager.last_action == "actions frozen; observing"


def test_guarded_step_advances_with_valid_action_lease(monkeypatch):
    manager = RoomManager(
        host="V1-4", rounds=8, dry_run=True, start_now=True,
    )
    payload = {"devices": {}}
    advanced = []
    monkeypatch.setattr(
        "tools.adb.room_manager.actions_allowed", lambda: True,
    )
    monkeypatch.setattr(manager, "step", lambda current: advanced.append(current))

    assert guarded_step(manager, payload) is True
    assert advanced == [payload]


def test_room_number_maps_to_calibrated_keypad_points():
    assert room_keypad_commands("292512") == [
        (554, 343), (725, 555), (554, 343),
        (554, 449), (383, 343), (554, 343),
    ]


def test_round_24_selection_reads_green_radio_control():
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert not rounds_24_selected(image)

    image[305:340, 355:400] = (20, 190, 40)
    assert rounds_24_selected(image)


def test_round_8_selection_reads_top_left_green_radio_control():
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    image[217:262, 350:405] = (20, 190, 40)

    assert rounds_selected(image, 8)
    assert not rounds_selected(image, 24)


def test_dark_exit_dialog_with_two_light_buttons_is_detected():
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    image[195:400, 315:970] = 30
    image[420:510, 330:955] = 210

    assert has_exit_to_lobby_dialog(image)


def test_bright_lobby_cards_do_not_look_like_legacy_exit_dialog():
    image = np.full((720, 1280, 3), 190, dtype=np.uint8)
    image[195:400, 315:970] = 30
    image[420:510, 330:955] = 210

    assert not has_exit_to_lobby_dialog(image)


def test_ad_exit_dialog_with_yellow_and_green_buttons_is_detected():
    image = np.full((720, 1280, 3), 35, dtype=np.uint8)
    image[515:590, 395:590] = (70, 165, 195)
    image[515:590, 685:885] = (85, 190, 75)

    assert has_exit_to_lobby_dialog(image)


def test_room635419_joining_exit_dialog_is_detected():
    fixture = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260812-joining-exit-dialog-room635419"
        / "room635419-v1-5-exit-confirm.png"
    )
    image = cv2.imread(str(fixture), cv2.IMREAD_COLOR)

    assert image is not None
    assert has_exit_to_lobby_dialog(image)


def test_wufu_baojing_modal_remains_an_in_room_state_during_join_recovery():
    state = {
        "actions": {
            "game_table": False,
            "baojing_confirm": True,
        },
    }

    assert client_is_in_room(state)


def test_cleanup_prioritizes_guarded_exit_confirm_over_generic_labels(
    monkeypatch,
):
    manager = RoomManager(
        host="V1-4", rounds=8, dry_run=True, start_now=False,
    )
    image = np.full((720, 1280, 3), 35, dtype=np.uint8)
    image[515:590, 395:590] = (70, 165, 195)
    image[515:590, 685:885] = (85, 190, 75)
    monkeypatch.setattr(
        manager,
        "frame_image",
        lambda _device, _state: image,
    )
    tapped = []
    monkeypatch.setattr(
        manager,
        "tap",
        lambda device, point, label: (
            tapped.append((device, point, label)) or True
        ),
    )

    assert manager.cleanup_action(
        "V1-5",
        {
            "actions": {
                "permission_guidance": True,
                "promotion_popup": True,
                "update_prompt": True,
            },
        },
        allow_unknown_recovery=False,
    )
    assert tapped == [
        (
            "V1-5",
            EXIT_TO_LOBBY_CONFIRM_POINT,
            "confirm-return-lobby",
        ),
    ]
    assert EXIT_TO_LOBBY_CONFIRM_POINT == (495, 550)


def test_cleanup_login_page_uses_wechat_login_instead_of_restart(
    monkeypatch,
):
    manager = RoomManager(
        host="V1-4", rounds=8, dry_run=True, start_now=False,
    )
    monkeypatch.setattr(manager, "frame_image", lambda *_args: None)
    tapped = []
    monkeypatch.setattr(
        manager,
        "tap",
        lambda device, point, label: (
            tapped.append((device, point, label)) or True
        ),
    )

    assert manager.cleanup_action(
        "V1-6",
        {"actions": {"login_page": True}},
        allow_unknown_recovery=False,
    )
    assert tapped == [("V1-6", LOGIN_WECHAT_POINT, "login-wechat")]
    assert LOGIN_WECHAT_POINT == (390, 535)


def test_cleanup_never_clicks_marketing_popups_and_restarts_instead(
    monkeypatch,
):
    for popup in ("promotion_popup", "welfare_popup"):
        manager = RoomManager(
            host="V1-4", rounds=8, dry_run=True, start_now=False,
        )
        monkeypatch.setattr(
            manager,
            "frame_image",
            lambda _device, _state: None,
        )
        monkeypatch.setattr(
            manager,
            "tap",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("marketing popups must never be clicked")
            ),
        )
        restarted = []
        monkeypatch.setattr(
            manager,
            "restart_device",
            lambda device, label, **kwargs: (
                restarted.append((device, label, kwargs)) or True
            ),
        )

        assert manager.cleanup_action(
            "V1-6",
            {"actions": {popup: True}},
            allow_unknown_recovery=False,
        )
        assert restarted == [
            (
                "V1-6",
                "restart-marketing-popup",
                {"cooldown": 8.0},
            ),
        ]


def test_context_copy_retries_transient_permission_error(
    monkeypatch,
    tmp_path,
):
    source = tmp_path / "live_state.json"
    destination = tmp_path / "archived-live-state.json"
    source.write_text('{"ok": true}\n', encoding="utf-8")
    attempts = []

    def flaky_copy(current_source, current_destination):
        attempts.append((current_source, current_destination))
        if len(attempts) < 3:
            raise PermissionError("publisher still owns the file")
        current_destination.write_bytes(current_source.read_bytes())

    monkeypatch.setattr("tools.adb.room_manager.shutil.copy2", flaky_copy)
    monkeypatch.setattr("tools.adb.room_manager.time.sleep", lambda _delay: None)

    RoomManager._copy_context_file(source, destination)

    assert len(attempts) == 3
    assert destination.read_bytes() == source.read_bytes()


def test_context_copy_stops_after_bounded_permission_retries(
    monkeypatch,
    tmp_path,
):
    source = tmp_path / "live_state.json"
    destination = tmp_path / "archived-live-state.json"
    source.write_text("{}\n", encoding="utf-8")
    attempts = []

    def locked_copy(_source, _destination):
        attempts.append(1)
        raise PermissionError("publisher still owns the file")

    monkeypatch.setattr("tools.adb.room_manager.shutil.copy2", locked_copy)
    monkeypatch.setattr("tools.adb.room_manager.time.sleep", lambda _delay: None)

    with pytest.raises(PermissionError):
        RoomManager._copy_context_file(source, destination)

    assert len(attempts) == 20


def test_cleanup_does_not_exit_game_table_without_restart_guard(monkeypatch):
    manager = RoomManager(
        host="V1-4", rounds=8, dry_run=True, start_now=False,
    )
    monkeypatch.setattr(manager, "frame_image", lambda _device, _state: None)
    backed = []
    monkeypatch.setattr(
        manager,
        "key_back",
        lambda device, label: backed.append((device, label)) or True,
    )

    assert not manager.cleanup_action(
        "V1-4",
        {"actions": {"game_table": True}},
        allow_unknown_recovery=False,
    )
    assert backed == []


def test_restart_cleanup_requests_guarded_game_table_exit_only_once(
    monkeypatch,
):
    manager = RoomManager(
        host="V1-4", rounds=8, dry_run=True, start_now=False,
    )
    monkeypatch.setattr(manager, "frame_image", lambda _device, _state: None)
    monkeypatch.setattr("tools.adb.room_manager.time.time", lambda: 123.0)
    backed = []
    monkeypatch.setattr(
        manager,
        "key_back",
        lambda device, label: backed.append((device, label)) or True,
    )
    state = {"actions": {"game_table": True}}

    assert manager.cleanup_action(
        "V1-4",
        state,
        allow_unknown_recovery=False,
        allow_game_table_exit=True,
    )
    assert not manager.cleanup_action(
        "V1-4",
        state,
        allow_unknown_recovery=False,
        allow_game_table_exit=True,
    )
    assert backed == [("V1-4", "request-exit-room")]
    assert manager.restart_exit_requested_at == {"V1-4": 123.0}


def test_adb_timeout_isolated_without_stopping_room_manager(monkeypatch):
    manager = RoomManager(
        host="V1-4", rounds=8, dry_run=False, start_now=False,
    )

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr("tools.adb.room_manager.subprocess.run", timeout)

    assert manager.adb(
        "V1-7", "shell", "input", "mouse", "tap", "640", "525",
    ) is False


def test_three_target_share_overlay_is_detected():
    image = np.full((720, 1280, 3), 30, dtype=np.uint8)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv[465:605, 225:360] = (60, 200, 190)
    hsv[465:605, 570:710] = (12, 210, 210)
    hsv[465:605, 920:1060] = (25, 180, 220)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    assert has_share_overlay(image)


def test_join_stage_closes_host_share_overlay(monkeypatch):
    manager = RoomManager(
        host="V1-4", rounds=8, dry_run=True, start_now=False,
    )
    manager.stage = "joining"
    manager.room_code = "327734"
    image = np.full((720, 1280, 3), 30, dtype=np.uint8)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv[465:605, 225:360] = (60, 200, 190)
    hsv[465:605, 570:710] = (12, 210, 210)
    hsv[465:605, 920:1060] = (25, 180, 220)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    monkeypatch.setattr(
        manager,
        "frame_image",
        lambda device, _state, **_kwargs: (
            image if device == "V1-4" else None
        ),
    )
    tapped = []
    monkeypatch.setattr(
        manager,
        "tap",
        lambda device, point, label: (
            tapped.append((device, point, label)) or True
        ),
    )
    states = {
        "V1-4": {"actions": {}},
        "V1-5": {"actions": {"game_table": True}},
        "V1-6": {"actions": {"game_table": True}},
        "V1-7": {"actions": {"game_table": True}},
    }

    manager.join_actions(states)

    assert tapped == [
        (
            "V1-4",
            SHARE_OVERLAY_DISMISS_POINT,
            "close-share-overlay",
        ),
    ]
    assert manager.stage == "joining"


def test_join_stage_keeps_recovering_clients_from_unknown_pages(monkeypatch):
    manager = RoomManager(
        host="V1-4", rounds=24, dry_run=True, start_now=False,
    )
    manager.room_code = "327734"
    manager.device_restarted_at = {
        device: 1.0 for device in ("V1-5", "V1-6", "V1-7")
    }
    recovered = []
    monkeypatch.setattr(
        manager,
        "restart_device",
        lambda device, _label: recovered.append(device),
    )
    states = {
        "V1-4": {"actions": {"game_table": True}},
        "V1-5": {"actions": {}},
        "V1-6": {"actions": {}},
        "V1-7": {"actions": {}},
    }

    manager.join_actions(states)

    assert recovered == ["V1-5", "V1-6", "V1-7"]


def test_create_stage_observes_navigation_transition_before_restart(
    monkeypatch,
):
    manager = RoomManager(
        host="V1-4", rounds=8, dry_run=True, start_now=False,
    )
    manager.stage = "creating"
    manager.last_actions["V1-4"] = ("open-friend-room", 100.0)
    restarted = []
    monkeypatch.setattr(
        manager,
        "restart_all_games",
        lambda: restarted.append(True),
    )
    monkeypatch.setattr(
        "tools.adb.room_manager.time.time",
        lambda: 100.0 + CREATE_TRANSITION_GRACE - 0.1,
    )

    manager.create_action({"V1-4": {"actions": {}}})
    assert restarted == []

    monkeypatch.setattr(
        "tools.adb.room_manager.time.time",
        lambda: 100.0 + CREATE_TRANSITION_GRACE,
    )
    manager.create_action({"V1-4": {"actions": {}}})
    assert restarted == [True]


def test_join_stage_gives_restarted_clients_time_to_load(monkeypatch):
    manager = RoomManager(
        host="V1-4", rounds=24, dry_run=True, start_now=False,
    )
    manager.room_code = "327734"
    manager.device_restarted_at = {
        device: 100.0 for device in ("V1-5", "V1-6", "V1-7")
    }
    recovered = []
    monkeypatch.setattr("tools.adb.room_manager.time.time", lambda: 110.0)
    monkeypatch.setattr(
        manager,
        "restart_device",
        lambda device, _label: recovered.append(device),
    )
    states = {
        "V1-4": {"actions": {"game_table": True}},
        "V1-5": {"actions": {}},
        "V1-6": {"actions": {}},
        "V1-7": {"actions": {}},
    }

    manager.join_actions(states)

    assert recovered == []


def test_join_stage_clears_known_popup_without_restarting_client(
    monkeypatch,
):
    manager = RoomManager(
        host="V1-4", rounds=8, dry_run=True, start_now=False,
    )
    manager.stage = "joining"
    manager.room_code = "327734"
    manager.device_restarted_at = {
        device: 100.0 for device in ("V1-5", "V1-6", "V1-7")
    }
    monkeypatch.setattr("tools.adb.room_manager.time.time", lambda: 110.0)
    cleared = []
    monkeypatch.setattr(
        manager,
        "cleanup_action",
        lambda device, _state, **_kwargs: cleared.append(device) or True,
    )
    restarted = []
    monkeypatch.setattr(
        manager,
        "restart_device",
        lambda device, _label: restarted.append(device) or True,
    )
    states = {
        "V1-4": {"actions": {"game_table": True}},
        "V1-5": {"actions": {"game_table": True}},
        "V1-6": {"actions": {"game_table": True}},
        "V1-7": {"actions": {"welfare_popup": True}},
    }

    manager.join_actions(states)

    assert cleared == ["V1-7"]
    assert restarted == []


def test_join_stage_routes_prompt_labels_through_guarded_exit_cleanup(
    monkeypatch,
):
    image = np.full((720, 1280, 3), 35, dtype=np.uint8)
    image[515:590, 395:590] = (70, 165, 195)
    image[515:590, 685:885] = (85, 190, 75)

    for label in ("update_prompt", "login_page"):
        manager = RoomManager(
            host="V1-4", rounds=8, dry_run=True, start_now=False,
        )
        manager.stage = "joining"
        manager.room_code = "327734"
        monkeypatch.setattr(
            manager,
            "frame_image",
            lambda device, _state, **_kwargs: (
                image if device == "V1-7" else None
            ),
        )
        tapped = []
        restarted = []
        monkeypatch.setattr(
            manager,
            "tap",
            lambda device, point, action: (
                tapped.append((device, point, action)) or True
            ),
        )
        monkeypatch.setattr(
            manager,
            "restart_device",
            lambda device, action: (
                restarted.append((device, action)) or True
            ),
        )
        states = {
            "V1-4": {"actions": {"game_table": True}},
            "V1-5": {"actions": {"game_table": True}},
            "V1-6": {"actions": {"game_table": True}},
            "V1-7": {"actions": {label: True}},
        }

        manager.join_actions(states)

        assert tapped == [
            (
                "V1-7",
                EXIT_TO_LOBBY_CONFIRM_POINT,
                "confirm-return-lobby",
            ),
        ]
        assert restarted == []


def test_join_stage_handles_unlabeled_room635419_exit_dialog_before_restart(
    monkeypatch,
):
    fixture = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260812-joining-exit-dialog-room635419"
        / "room635419-v1-5-exit-confirm.png"
    )
    image = cv2.imread(str(fixture), cv2.IMREAD_COLOR)
    assert image is not None
    manager = RoomManager(
        host="V1-4", rounds=8, dry_run=True, start_now=False,
    )
    manager.stage = "joining"
    manager.room_code = "635419"
    monkeypatch.setattr(
        manager,
        "frame_image",
        lambda device, _state, **_kwargs: (
            image if device == "V1-5" else None
        ),
    )
    tapped = []
    restarted = []
    monkeypatch.setattr(
        manager,
        "tap",
        lambda device, point, action: (
            tapped.append((device, point, action)) or True
        ),
    )
    monkeypatch.setattr(
        manager,
        "restart_device",
        lambda device, action: (
            restarted.append((device, action)) or True
        ),
    )
    states = {
        "V1-4": {"actions": {"pregame_room": True}},
        "V1-5": {"actions": {}},
        "V1-6": {"actions": {"pregame_room": True}},
        "V1-7": {"actions": {"pregame_room": True}},
    }

    manager.join_actions(states)

    assert tapped == [
        (
            "V1-5",
            EXIT_TO_LOBBY_CONFIRM_POINT,
            "confirm-return-lobby",
        ),
    ]
    assert restarted == []
    assert manager.stage == "joining"


def test_join_stage_holds_joined_game_table_despite_settings_false_positive(
    monkeypatch,
):
    manager = RoomManager(
        host="V1-4", rounds=8, dry_run=True, start_now=False,
    )
    manager.room_code = "327734"
    manager.join_submitted_at = {
        device: 90.0 for device in ("V1-5", "V1-6", "V1-7")
    }
    monkeypatch.setattr("tools.adb.room_manager.time.time", lambda: 110.0)
    cleared = []
    restarted = []
    monkeypatch.setattr(
        manager,
        "cleanup_action",
        lambda device, _state, **_kwargs: cleared.append(device) or True,
    )
    monkeypatch.setattr(
        manager,
        "restart_device",
        lambda device, _label: restarted.append(device) or True,
    )
    states = {
        "V1-4": {"actions": {"game_table": True}},
        "V1-5": {
            "actions": {"game_table": True, "system_settings": True},
        },
        "V1-6": {"actions": {"pregame_room": True}},
        "V1-7": {"actions": {"dealing": True}},
    }

    manager.join_actions(states)

    assert manager.stage == "monitoring"
    assert cleared == []
    assert restarted == []
    assert client_is_in_room(states["V1-5"])


def test_join_stage_observes_transient_blocker_during_submit_grace(
    monkeypatch,
):
    manager = RoomManager(
        host="V1-4", rounds=8, dry_run=True, start_now=False,
    )
    manager.stage = "joining"
    manager.room_code = "327734"
    manager.join_submitted_at = {"V1-5": 100.0}
    manager.device_restarted_at = {
        device: 1.0 for device in ("V1-5", "V1-6", "V1-7")
    }
    monkeypatch.setattr("tools.adb.room_manager.time.time", lambda: 105.0)
    cleared = []
    monkeypatch.setattr(
        manager,
        "cleanup_action",
        lambda device, _state, **_kwargs: cleared.append(device) or True,
    )
    states = {
        "V1-4": {"actions": {"game_table": True}},
        "V1-5": {"actions": {"system_settings": True}},
        "V1-6": {"actions": {"game_table": True}},
        "V1-7": {"actions": {"game_table": True}},
    }

    manager.join_actions(states)

    assert manager.stage == "joining"
    assert cleared == []


def test_restart_device_has_a_cooldown(monkeypatch):
    manager = RoomManager(
        host="V1-4", rounds=24, dry_run=True, start_now=False,
    )
    monkeypatch.setattr("tools.adb.room_manager.time.time", lambda: 100.0)

    assert manager.restart_device("V1-5") is True
    assert manager.restart_device("V1-5") is False


def test_restarting_keeps_clean_lobbies_and_clears_only_blocked_device(
    monkeypatch,
):
    manager = RoomManager(
        host="V1-4", rounds=8, dry_run=True, start_now=True,
    )
    manager.stage = "restarting"
    manager.restart_requested_at = 100.0
    manager.device_restarted_at = {
        device: 100.0 for device in ("V1-4", "V1-5", "V1-6", "V1-7")
    }
    monkeypatch.setattr("tools.adb.room_manager.time.time", lambda: 110.0)
    monkeypatch.setattr(manager, "save_final_frames", lambda _states: None)
    cleared = []
    monkeypatch.setattr(
        manager,
        "cleanup_action",
        lambda device, _state, **_kwargs: cleared.append(device) or True,
    )
    restarted = []
    monkeypatch.setattr(
        manager,
        "restart_device",
        lambda device, _label, **_kwargs: restarted.append(device) or True,
    )
    payload = {
        "devices": {
            "V1-4": {"actions": {"lobby": True}},
            "V1-5": {"actions": {"lobby": True}},
            "V1-6": {"actions": {"lobby": True}},
            "V1-7": {"actions": {"welfare_popup": True}},
        },
    }

    manager.step(payload)

    assert cleared == ["V1-7"]
    assert restarted == []
    assert manager.stage == "restarting"


def test_restarting_requires_stable_lobby_consensus(monkeypatch):
    manager = RoomManager(
        host="V1-4", rounds=8, dry_run=True, start_now=True,
    )
    manager.stage = "restarting"
    monkeypatch.setattr(manager, "save_final_frames", lambda _states: None)
    payload = {
        "devices": {
            device: {"actions": {"lobby": True}}
            for device in ("V1-4", "V1-5", "V1-6", "V1-7")
        },
    }

    manager.step(payload)
    assert manager.stage == "restarting"
    assert manager.lobby_consensus_frames == 1

    manager.step(payload)
    assert manager.stage == "creating"
    assert manager.lobby_consensus_frames == 0


def test_monitoring_requires_repeated_multidevice_final_consensus(monkeypatch):
    manager = RoomManager(
        host="V1-4", rounds=24, dry_run=True, start_now=False,
    )
    manager.room_code = "327734"
    monkeypatch.setattr(manager, "save_final_frames", lambda _states: None)

    def payload(final_devices):
        return {
            "devices": {
                device: {
                    "actions": {"final_score": device in final_devices},
                }
                for device in ("V1-4", "V1-5", "V1-6", "V1-7")
            },
        }

    manager.step(payload({"V1-4"}))
    manager.step(payload({"V1-4"}))
    assert manager.stage == "monitoring"
    assert manager.final_consensus_frames == 0

    manager.step(payload({"V1-4", "V1-5"}))
    manager.step(payload({"V1-4", "V1-5"}))
    assert manager.stage == "monitoring"

    manager.step(payload({"V1-4", "V1-5", "V1-6", "V1-7"}))
    assert manager.stage == "monitoring"
    manager.step(payload({"V1-4", "V1-5", "V1-6", "V1-7"}))
    assert manager.stage == "cleanup"


def test_monitoring_allows_delayed_quorum_only_with_strategy_target(
    monkeypatch,
):
    manager = RoomManager(
        host="V1-4", rounds=24, dry_run=True, start_now=False,
    )
    manager.room_code = "327734"
    monkeypatch.setattr(manager, "save_final_frames", lambda _states: None)
    now = [100.0]
    monkeypatch.setattr(
        "tools.adb.room_manager.time.time",
        lambda: now[0],
    )

    def payload(final_devices):
        return {
            "devices": {
                device: {
                    "actions": {"final_score": device in final_devices},
                }
                for device in ("V1-4", "V1-5", "V1-6", "V1-7")
            },
        }

    manager.step(payload({"V1-4", "V1-6", "V1-7"}))
    now[0] += FINAL_ALL_DEVICE_WAIT + 1
    manager.step(payload({"V1-4", "V1-6", "V1-7"}))
    assert manager.final_consensus_frames == 0

    manager.step(payload({"V1-4", "V1-5", "V1-6"}))
    assert manager.final_consensus_frames == 1
    manager.step(payload({"V1-4", "V1-5", "V1-6"}))
    assert manager.stage == "cleanup"


def test_formal_monitoring_never_accepts_degraded_final_quorum(
    tmp_path,
    monkeypatch,
):
    manager = RoomManager(
        host="V1-4",
        rounds=8,
        dry_run=True,
        start_now=False,
        formal_evidence=True,
        run_dir=tmp_path,
    )
    manager.room_code = "327734"
    monkeypatch.setattr(manager, "save_final_frames", lambda _states: None)
    now = [100.0]
    monkeypatch.setattr(
        "tools.adb.room_manager.time.time",
        lambda: now[0],
    )
    payload = {
        "devices": {
            device: {"actions": {"final_score": device != "V1-7"}}
            for device in ("V1-4", "V1-5", "V1-6", "V1-7")
        },
    }

    manager.step(payload)
    now[0] += 120.0
    manager.step(payload)
    manager.step(payload)

    assert manager.stage == "monitoring"
    assert manager.final_consensus_frames == 0


def test_formal_room_start_requires_and_archives_four_frames(tmp_path):
    manager = RoomManager(
        host="V1-4",
        rounds=8,
        dry_run=True,
        start_now=False,
        formal_evidence=True,
        run_dir=tmp_path,
    )
    manager.room_code = "327734"
    manager.stage = "joining"
    frames = {}
    for device in ("V1-4", "V1-5", "V1-6", "V1-7"):
        frame = tmp_path / f"{device}.png"
        if device != "V1-7":
            frame.write_bytes(device.encode("ascii"))
        frames[device] = frame

    def payload():
        return {
            "devices": {
                device: {
                    "actions": {"game_table": True},
                    "frame": str(frame),
                }
                for device, frame in frames.items()
            },
        }

    manager.step(payload())
    assert manager.stage == "joining"

    frames["V1-7"].write_bytes(b"V1-7")
    manager.step(payload())

    target = tmp_path / "room-evidence" / "327734-start"
    assert manager.stage == "monitoring"
    assert sorted(path.name for path in (target / "screens").glob("*.png")) == [
        "V1-4.png",
        "V1-5.png",
        "V1-6.png",
        "V1-7.png",
    ]
    manifest = json.loads(
        (target / "verification-manifest.json").read_text(encoding="utf-8"),
    )
    assert manifest["four_views_archived"] is True
    assert manifest["counted"] is True
    assert manifest["verified_devices"] == ["V1-4", "V1-5", "V1-6", "V1-7"]


def test_final_frames_are_archived_once_per_device_with_manifest(
    tmp_path,
    monkeypatch,
):
    manager = RoomManager(
        host="V1-4", rounds=24, dry_run=True, start_now=False,
    )
    manager.room_code = "327734"
    monkeypatch.setattr("tools.adb.room_manager.RUNS", tmp_path)
    source = tmp_path / "source.png"
    source.write_bytes(b"final-frame")
    states = {
        device: {
            "actions": {"final_score": device in {"V1-5", "V1-6"}},
            "frame": str(source),
        }
        for device in ("V1-4", "V1-5", "V1-6", "V1-7")
    }

    manager.save_final_frames(states)
    manager.save_final_frames(states)

    target = Path(manager.final_archive_dir)
    assert (target / "V1-5.png").read_bytes() == b"final-frame"
    assert (target / "V1-6.png").read_bytes() == b"final-frame"
    assert sorted(path.name for path in target.glob("*.png")) == [
        "V1-5.png",
        "V1-6.png",
    ]
    manifest = json.loads(
        (target / "manifest.json").read_text(encoding="utf-8"),
    )
    assert sorted(manifest["devices"]) == ["V1-5", "V1-6"]
    assert manifest["strategy_account"] == "MAX"
    assert manifest["account_mapping"]["V1-4"] == "Maxie"


def test_room_manager_uses_cloud_phone_mouse_taps(monkeypatch):
    manager = RoomManager(
        host="V1-4", rounds=24, dry_run=False, start_now=False,
    )
    calls = []
    monkeypatch.setattr(
        manager,
        "adb",
        lambda device, *args, **_kwargs: calls.append((device, args)) or True,
    )

    assert manager.tap("V1-4", (955, 635), "create-room") is True
    assert calls == [(
        "V1-4",
        ("shell", "input", "mouse", "tap", "955", "635"),
    )]


def test_max_room_count_stops_on_final_score(monkeypatch):
    manager = RoomManager(
        host="V1-4", rounds=24, dry_run=True, start_now=False, max_rooms=1,
    )
    manager.room_code = "695835"
    monkeypatch.setattr(manager, "save_final_frames", lambda _states: None)
    payload = {
        "devices": {
            device: {
                "actions": {"final_score": True},
            }
            for device in ("V1-4", "V1-5", "V1-6", "V1-7")
        },
    }

    manager.step(payload)
    manager.step(payload)

    assert manager.stage == "complete"
    assert manager.completed_rooms == 1


def test_existing_room_monitor_skips_joining_actions(monkeypatch):
    manager = RoomManager(
        host="V1-4", rounds=24, dry_run=True, start_now=False, max_rooms=1,
    )
    monkeypatch.setattr("tools.adb.room_manager.time.time", lambda: 123.0)

    manager.monitor_existing_room("720557")

    assert manager.stage == "monitoring"
    assert manager.room_code == "720557"
    assert manager.room_started_at == 123.0
    assert manager.last_action == "room 720557 monitoring resumed"


def test_uncounted_existing_room_finishes_without_incrementing(monkeypatch):
    manager = RoomManager(
        host="V1-4", rounds=8, dry_run=True, start_now=False, max_rooms=10,
    )
    manager.completed_rooms = 0
    manager.monitor_existing_room("386352", count_room=False)
    monkeypatch.setattr(manager, "save_final_frames", lambda _states: None)
    payload = {
        "devices": {
            device: {"actions": {"final_score": True}}
            for device in ("V1-4", "V1-5", "V1-6", "V1-7")
        },
    }

    manager.step(payload)
    manager.step(payload)

    assert manager.stage == "cleanup"
    assert manager.completed_rooms == 0
    assert manager.count_current_room is False
    assert manager.last_finished_room_counted is False
    assert manager.last_action == (
        "uncounted room 386352 finished; completed remains 0/10"
    )

    manager.stage = "restarting"
    lobby_payload = {
        "devices": {
            device: {"actions": {"lobby": True}}
            for device in ("V1-4", "V1-5", "V1-6", "V1-7")
        },
    }
    manager.step(lobby_payload)
    manager.step(lobby_payload)

    assert manager.stage == "creating"
    assert manager.room_code is None
    assert manager.count_current_room is True


def test_uncounted_formal_final_is_archived_as_incident(tmp_path):
    manager = RoomManager(
        host="V1-4",
        rounds=8,
        dry_run=True,
        start_now=False,
        formal_evidence=True,
        run_dir=tmp_path,
    )
    manager.monitor_existing_room("386352", count_room=False)
    source = tmp_path / "source.png"
    source.write_bytes(b"final-frame")
    states = {
        device: {
            "actions": {"final_score": True},
            "frame": str(source),
        }
        for device in ("V1-4", "V1-5", "V1-6", "V1-7")
    }

    manager.save_final_frames(states)

    target = tmp_path / "incidents" / "uncounted-room-386352-final"
    assert Path(manager.final_archive_dir) == target
    assert sorted(path.name for path in (target / "final-screens").glob("*.png")) == [
        "V1-4.png",
        "V1-5.png",
        "V1-6.png",
        "V1-7.png",
    ]
    manifest = json.loads(
        (target / "manifest.json").read_text(encoding="utf-8"),
    )
    assert manifest["counted"] is False
    assert manifest["four_views_archived"] is True


def test_monitoring_treats_missing_final_score_as_false(monkeypatch):
    manager = RoomManager(
        host="V1-4", rounds=24, dry_run=True, start_now=False,
    )
    manager.monitor_existing_room("720557")
    monkeypatch.setattr(manager, "save_final_frames", lambda _states: None)
    payload = {
        "devices": {
            device: {"actions": {"final_score": None}}
            for device in ("V1-4", "V1-5", "V1-6", "V1-7")
        },
    }

    manager.step(payload)

    assert manager.stage == "monitoring"
    assert manager.final_consensus_frames == 0
