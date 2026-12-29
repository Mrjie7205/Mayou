import json
from pathlib import Path

from tools.adb.panel_follower import (
    advance_execution_state,
    action_window_is_open,
    action_signature,
    action_is_locked,
    action_is_allowed,
    append_execution_trace,
    command_for_decision,
    effective_action_state,
    event_command_key,
    heartbeat_execution_metrics,
    live_state_supports_action,
    load_executed_event_commands,
    recognition_consensus_key,
    recognition_consensus_required,
    room_manager_allows_gameplay,
    terminal_should_exit,
    queued_execution_state,
    update_execution_metrics,
    write_execution_receipt,
)


def _state(action, **decision):
    return {
        "target_device": "V1-4",
        "decision": {
            "status": "recommendation",
            "action": action,
            **decision,
        },
        "perception": {"actions": {}},
    }


def test_discard_uses_vertical_drag_for_far_left_room213985_tile():
    state = _state(
        "discard",
        point=[249, 665],
        code="L1",
        strategy_ready=True,
        hand_quality={"strategy_ready": True},
    )
    state["bridge"] = {"controller_event_id": 40}
    action, line = command_for_decision(
        state,
        "V1-4",
    )

    assert action == "discard"
    assert line == (
        "swipeactionfast V1-4 discard_guide 40 "
        "249 665 249 350 450"
    )


def test_room213985_real_fixture_replays_corrected_discard_gesture():
    fixture_dir = Path(
        "tests/cv_fixtures/"
        "20260805-room213985-v1-5-discard-not-applied"
    )
    metadata = json.loads(
        (fixture_dir / "metadata.json").read_text(encoding="utf-8")
    )
    fixture = metadata["fixtures"]["room213985-v1-5-discard-stuck.png"]
    state = _state(
        "discard",
        point=[249, 665],
        code="L1",
        strategy_ready=True,
        hand_quality={"strategy_ready": True},
    )
    state["bridge"] = {
        "controller_event_id": 1200,
        "target_action_event_id": 445,
    }
    state["target_device"] = "V1-5"

    assert (fixture_dir / "room213985-v1-5-discard-stuck.png").is_file()
    assert fixture["attempted_command"] != fixture["expected_command"]
    assert command_for_decision(state, "V1-5") == (
        "discard",
        fixture["expected_command"],
    )


def test_command_prefers_the_target_device_action_event():
    state = _state(
        "discard",
        point=[400, 665],
        code="L1",
        strategy_ready=True,
        hand_quality={"strategy_ready": True},
    )
    state["bridge"] = {
        "controller_event_id": 40,
        "target_action_event_id": 9,
    }

    assert command_for_decision(state, "V1-4") == (
        "discard",
        "swipeactionfast V1-4 discard_guide 9 "
        "400 665 400 350 450",
    )


def test_actionable_commands_bind_to_the_current_controller_event():
    discard = _state(
        "discard",
        point=[400, 665],
        code="L1",
        strategy_ready=True,
        hand_quality={"strategy_ready": True},
    )
    discard["bridge"] = {"controller_event_id": 41}
    response = _state("pass")
    response["bridge"] = {"controller_event_id": 42}
    choice = _state("choose_chi_option", point=[678, 410])
    choice["bridge"] = {"controller_event_id": 43}
    ready = _state("ready")
    ready["bridge"] = {"controller_event_id": 44}
    confirm = _state("confirm")
    confirm["bridge"] = {"controller_event_id": 45}

    assert command_for_decision(discard, "V1-4") == (
        "discard",
        "swipeactionfast V1-4 discard_guide 41 "
        "400 665 400 350 450",
    )
    assert command_for_decision(response, "V1-4") == (
        "pass",
        "tapactioneventfast V1-4 pass_button 42 1145 437",
    )
    assert command_for_decision(choice, "V1-4") == (
        "choose_chi_option",
        "tapchoiceeventfast V1-4 chi_choice_popup 43 678 410",
    )
    assert command_for_decision(ready, "V1-4") == (
        "ready",
        "tapactioneventfast V1-4 ready 44 765 610",
    )
    assert command_for_decision(confirm, "V1-4") == (
        "confirm",
        "tapactioneventfast V1-4 confirm_button 45 1185 675",
    )


def test_event_command_key_is_semantic_and_event_bound():
    state = _state("ready")
    state["bridge"] = {"controller_event_id": 44}
    command = "tapactioneventfast V1-4 ready 44 765 610"

    assert event_command_key(state, command) == ("legacy", 44, "ready")

    changed = _state("ready")
    changed["bridge"] = {"controller_event_id": 45}
    assert event_command_key(changed, command) == ("legacy", 45, "ready")
    assert event_command_key(_state("ready"), command) is None


def test_changed_response_command_is_same_semantic_event_key():
    state = _state("chi")
    state["bridge"] = {"controller_event_id": 46}

    chi = "tapactioneventfast V1-4 chi_button 46 715 431"
    passed = "tapactioneventfast V1-4 pass_button 46 1145 437"

    assert event_command_key(state, chi) == ("legacy", 46, "response")
    assert event_command_key(state, passed) == ("legacy", 46, "response")


def test_executed_event_commands_survive_restart_and_ignore_bad_rows(tmp_path):
    path = tmp_path / "trace.ndjson"
    path.write_text(
        "\n".join([
            json.dumps({
                "controller_event_id": 44,
                "command": "tapactioneventfast V1-4 ready 44 765 610",
            }),
            "{not-json",
            json.dumps({
                "controller_event_id": 44,
                "command": "tapactioneventfast V1-4 ready 44 765 610",
            }),
            json.dumps({"controller_event_id": "44", "command": "ignored"}),
        ]),
        encoding="utf-8",
    )

    assert load_executed_event_commands(path) == {
        ("legacy", 44, "ready"),
    }
    assert load_executed_event_commands(tmp_path / "missing.ndjson") == set()


def test_executed_event_commands_drop_prior_controller_epoch(tmp_path):
    path = tmp_path / "trace.ndjson"
    path.write_text(
        "\n".join([
            json.dumps({
                "controller_event_id": 33,
                "command": (
                    "tapactioneventfast V1-5 pass_button 33 1145 437"
                ),
            }),
            json.dumps({
                "controller_event_id": 391,
                "controller_action_event_id": 141,
                "command": (
                    "tapactioneventfast V1-5 ready 141 765 610"
                ),
            }),
            json.dumps({
                "controller_event_id": 8,
                "controller_action_event_id": 2,
                "command": (
                    "tapactioneventfast V1-5 chi_button 2 715 431"
                ),
            }),
        ]),
        encoding="utf-8",
    )

    assert load_executed_event_commands(path) == {
        ("legacy", 2, "response"),
    }


def test_event_command_key_separates_controller_epochs():
    first = _state("pass")
    first["bridge"] = {
        "controller_epoch": "controller-a",
        "target_action_event_id": 33,
    }
    second = _state("pass")
    second["bridge"] = {
        "controller_epoch": "controller-b",
        "target_action_event_id": 33,
    }
    command = "tapactioneventfast V1-5 pass_button 33 1145 437"

    assert event_command_key(first, command) != event_command_key(
        second, command,
    )


def test_discard_without_strategy_gate_never_creates_a_command():
    assert command_for_decision(
        _state("discard", point=[400, 665], code="L1"), "V1-4",
    ) is None


def test_discard_with_degraded_hand_quality_never_creates_a_command():
    assert command_for_decision(
        _state(
            "discard",
            point=[400, 665],
            code="L1",
            strategy_ready=True,
            hand_quality={"strategy_ready": False},
        ),
        "V1-4",
    ) is None


def test_recognition_consensus_requires_identical_hand_and_decision():
    first = _state(
        "discard",
        code="L1",
        point=[400, 665],
        strategy_ready=True,
        hand_codes=["L1", "L2", "U3"],
        decision_mode="strict",
    )
    same = _state(
        "discard",
        code="L1",
        point=[402, 665],
        strategy_ready=True,
        hand_codes=["U3", "L2", "L1"],
        decision_mode="strict",
    )
    changed = _state(
        "discard",
        code="L2",
        point=[450, 665],
        strategy_ready=True,
        hand_codes=["L1", "L2", "U3"],
        decision_mode="strict",
    )

    assert recognition_consensus_key(first) == recognition_consensus_key(same)
    assert recognition_consensus_key(first) != recognition_consensus_key(changed)
    assert recognition_consensus_key(_state("ready")) is None


def test_discard_consensus_accepts_two_agreeing_independent_proof_modes():
    strict = _state(
        "discard",
        code="L1",
        point=[249, 665],
        strategy_ready=True,
        hand_codes=["L1", "L2", "U3"],
        decision_mode="strict_full_ev",
    )
    strict["bridge"] = {"target_action_event_id": 377}
    ledger_recovered = json.loads(json.dumps(strict))
    ledger_recovered["decision"]["decision_mode"] = (
        "initial_ledger_visual_recovered_full_ev"
    )

    assert (
        recognition_consensus_key(strict)
        == recognition_consensus_key(ledger_recovered)
    )


def test_discard_consensus_still_rejects_a_changed_trusted_hand():
    first = _state(
        "discard",
        code="L1",
        point=[249, 665],
        strategy_ready=True,
        hand_codes=["L1", "L2", "U3"],
        decision_mode="strict_full_ev",
    )
    changed = json.loads(json.dumps(first))
    changed["decision"]["hand_codes"] = ["L1", "L2", "U4"]

    assert recognition_consensus_key(first) != recognition_consensus_key(changed)


def test_guarded_pass_consensus_is_event_bound_not_hand_bound():
    first = _state(
        "pass",
        code="U2",
        decision_mode="guarded_pass_only_recovery",
        pass_only_recovery_eligible=True,
    )
    first["bridge"] = {"target_action_event_id": 188}
    first["perception"] = {"hand": {"tiles": [{"code": "L1"}]}}
    same_event = json.loads(json.dumps(first))
    same_event["perception"]["hand"]["tiles"] = [{"code": "U9"}]
    next_event = json.loads(json.dumps(first))
    next_event["bridge"]["target_action_event_id"] = 189

    assert (
        recognition_consensus_key(first)
        == recognition_consensus_key(same_event)
    )
    assert recognition_consensus_key(first) != recognition_consensus_key(next_event)
    assert recognition_consensus_required(first) == 2


def test_stable_remote_png_does_not_repeat_an_already_proven_consensus():
    state = _state("pass")
    state["bridge"] = {"target_frame_source": "stable_remote_png"}

    assert recognition_consensus_required(state) == 1
    assert recognition_consensus_required(_state("pass")) == 2


def test_event_bound_claim_choice_does_not_wait_for_a_second_bridge_decision():
    choice = _state("choose_chi_option", point=[678, 410])
    choice["bridge"] = {
        "target_frame_source": "persistent_h264_pyav",
        "target_action_event_id": 43,
    }

    assert recognition_consensus_required(choice) == 1


def test_action_allowlist_can_hold_discard_for_manual_review():
    assert action_is_allowed("pass", ["pass"])
    assert not action_is_allowed("discard", ["pass"])
    assert action_is_allowed("discard", None)


def test_hold_final_score_keeps_follower_alive_for_next_room():
    assert terminal_should_exit("terminal", False)
    assert not terminal_should_exit("terminal", True)
    assert not terminal_should_exit("recommendation", False)


def test_pass_uses_action_gated_protected_point():
    state = _state("pass")
    state["bridge"] = {"controller_event_id": 51}
    assert command_for_decision(state, "V1-4") == (
        "pass",
        "tapactioneventfast V1-4 pass_button 51 1145 437",
    )


def test_claim_buttons_use_action_gated_points():
    chi = _state("chi")
    chi["bridge"] = {"controller_event_id": 52}
    peng = _state("peng")
    peng["bridge"] = {"controller_event_id": 53}
    hu = _state("hu")
    hu["bridge"] = {"controller_event_id": 54}
    assert command_for_decision(chi, "V1-4") == (
        "chi",
        "tapactioneventfast V1-4 chi_button 52 715 431",
    )
    assert command_for_decision(peng, "V1-4") == (
        "peng",
        "tapactioneventfast V1-4 peng_button 53 860 431",
    )
    assert command_for_decision(hu, "V1-4") == (
        "hu",
        "tapactioneventfast V1-4 hu_button 54 1005 431",
    )


def test_chi_choice_uses_the_strategy_selected_option_point():
    state = _state("choose_chi_option", point=[678, 410])
    state["bridge"] = {"controller_event_id": 55}
    assert command_for_decision(
        state, "V1-4",
    ) == (
        "choose_chi_option",
        "tapchoiceeventfast V1-4 chi_choice_popup 55 678 410",
    )

    live = {
        "devices": {
            "V1-4": {
                "urgency": "claim_choice",
                "active_actions": ["chi_choice_popup"],
                "actions": {"chi_choice_popup": True},
            },
        },
    }
    assert live_state_supports_action(live, "V1-4", "choose_chi_option")
    assert action_window_is_open(live, "V1-4", "choose_chi_option")


def test_bi_choice_uses_the_upper_strategy_selected_option_point():
    state = _state("choose_bi_option", point=[590, 150])
    state["bridge"] = {"controller_event_id": 56}
    assert command_for_decision(
        state, "V1-4",
    ) == (
        "choose_bi_option",
        "tapchoiceeventfast V1-4 bi_choice_popup 56 590 150",
    )

    live = {
        "devices": {
            "V1-4": {
                "urgency": "bi_choice",
                "active_actions": ["bi_choice_popup"],
                "actions": {"bi_choice_popup": True},
            },
        },
    }
    assert live_state_supports_action(live, "V1-4", "choose_bi_option")
    assert action_window_is_open(live, "V1-4", "choose_bi_option")


def test_needs_review_never_creates_a_command():
    state = _state("peng")
    state["decision"]["status"] = "needs_review"

    assert command_for_decision(state, "V1-4") is None


def test_recognition_actions_without_controller_event_never_create_commands():
    assert command_for_decision(
        _state(
            "discard",
            point=[400, 665],
            code="L1",
            strategy_ready=True,
            hand_quality={"strategy_ready": True},
        ),
        "V1-4",
    ) is None
    assert command_for_decision(_state("pass"), "V1-4") is None
    assert command_for_decision(
        _state("choose_chi_option", point=[678, 410]),
        "V1-4",
    ) is None


def test_round_reveal_uses_lower_confirmation_button():
    state = _state("confirm")
    state["perception"]["actions"]["round_reveal_confirm"] = True

    assert command_for_decision(state, "V1-4")[1] == "tapfast V1-4 640 616"

    state["bridge"] = {"controller_event_id": 17}
    assert command_for_decision(state, "V1-4")[1] == (
        "tapactioneventfast V1-4 round_reveal_confirm 17 640 616"
    )


def test_center_notice_uses_center_confirmation_button():
    state = _state("confirm")
    state["perception"]["actions"]["center_popup_confirm"] = True

    assert command_for_decision(state, "V1-4")[1] == "tapfast V1-4 640 445"

    state["bridge"] = {"controller_event_id": 18}
    assert command_for_decision(state, "V1-4")[1] == (
        "tapactioneventfast V1-4 center_popup_confirm 18 640 445"
    )


def test_wufu_baojing_uses_event_bound_right_confirmation_button():
    state = _state("confirm_baojing")
    state["target_device"] = "V1-7"
    state["bridge"] = {"controller_event_id": 19}

    assert command_for_decision(state, "V1-7") == (
        "confirm_baojing",
        "tapactioneventfast V1-7 baojing_confirm 19 820 440",
    )
    live = {
        "devices": {
            "V1-7": {
                "urgency": "blocking_popup",
                "active_actions": ["baojing_confirm"],
                "actions": {"baojing_confirm": True, "game_table": False},
            },
        },
    }
    assert live_state_supports_action(live, "V1-7", "confirm_baojing")


def test_system_settings_recommends_android_back():
    assert command_for_decision(_state("back"), "V1-4") == (
        "back", "key V1-4 4",
    )


def test_pregame_room_never_allows_settings_back():
    live = {
        "devices": {
            "V1-4": {
                "urgency": "blocking_popup",
                "active_actions": ["system_settings", "pregame_room"],
                "actions": {
                    "system_settings": True,
                    "pregame_room": True,
                },
            },
        },
    }

    assert not live_state_supports_action(live, "V1-4", "back")


def test_permission_dialog_uses_android_back_without_tapping_authorize():
    assert command_for_decision(_state("deny_permission"), "V1-4") == (
        "deny_permission", "key V1-4 4",
    )


def test_startup_popups_use_calibrated_close_points():
    assert command_for_decision(
        _state("confirm_permission_guidance"), "V1-4",
    ) == ("confirm_permission_guidance", "tapfast V1-4 640 525")
    assert command_for_decision(
        _state("close_announcement"), "V1-4",
    ) == ("close_announcement", "tapfast V1-4 958 108")
    assert command_for_decision(
        _state("close_promotion"), "V1-4",
    ) == ("close_promotion", "tapfast V1-4 1220 85")
    assert command_for_decision(
        _state("confirm_room_error"), "V1-4",
    ) == ("confirm_room_error", "tapfast V1-4 640 525")
    assert command_for_decision(
        _state("launch_game"), "V1-4",
    ) == ("launch_game", "tapfast V1-4 270 530")


def test_final_score_uses_top_left_back_button():
    assert command_for_decision(_state("final_back"), "V1-4") == (
        "final_back", "tapfast V1-4 73 50",
    )

    live = {
        "devices": {
            "V1-4": {
                "urgency": "settlement",
                "active_actions": ["final_score"],
            }
        }
    }
    assert live_state_supports_action(live, "V1-4", "final_back")


def test_action_signature_locks_same_semantic_action_across_controller_events():
    first = _state("pass")
    first["bridge"] = {"controller_event_id": 12}
    second = _state("pass")
    second["bridge"] = {"controller_event_id": 13}

    assert action_signature(first) == action_signature(second)


def test_discard_lock_ignores_recommendation_changes_inside_one_turn():
    first = _state("discard", code="L9", point=[400, 665])
    second = _state("discard", code="U8", point=[480, 665])

    assert action_signature(first) == action_signature(second)


def test_response_lock_covers_claim_then_pass_in_the_same_action_bar():
    assert action_signature(_state("chi")) == action_signature(_state("pass"))


def test_discard_window_stays_locked_through_selection_confirmation():
    confirming = {
        "devices": {
            "V1-4": {
                "urgency": "discard_confirm",
                "active_actions": ["submit_selected"],
                "actions": {"discard_guide": True},
            },
        },
    }
    idle = {
        "devices": {
            "V1-4": {
                "urgency": "idle",
                "active_actions": [],
                "actions": {},
            },
        },
    }

    assert action_window_is_open(confirming, "V1-4", "discard")
    assert not action_window_is_open(idle, "V1-4", "discard")


def test_execution_metrics_separate_clicks_from_suppressed_recommendations():
    state = _state("discard", code="L6")
    state["bridge"] = {"controller_sequence": 10_000}
    state["latency_ms"] = {"total": 420.0}

    metrics = update_execution_metrics(
        {}, state, action="discard", executed=True, now=10.7,
    )
    metrics = update_execution_metrics(
        metrics, state, action="discard", executed=False, now=10.8,
    )

    assert metrics["executed"] == 1
    assert metrics["executed_by_action"] == {"discard": 1}
    assert metrics["last_end_to_end_ms"] == 700.0
    assert metrics["suppressed_duplicate_recommendations"] == 1


def test_metrics_heartbeat_refreshes_without_incrementing_actions():
    metrics = {
        "executed": 12,
        "executed_by_action": {"discard": 4},
    }

    refreshed = heartbeat_execution_metrics(
        metrics,
        target="V1-5",
        now=100.0,
    )

    assert refreshed["executed"] == 12
    assert refreshed["executed_by_action"] == {"discard": 4}
    assert refreshed["target_device"] == "V1-5"
    assert refreshed["updated_at_epoch"] == 100.0


def test_execution_trace_records_the_real_queued_decision(tmp_path):
    state = _state(
        "discard",
        code="L6",
        reason="best expected value",
        hand_codes=["L6", "U7"],
    )
    state.update({
        "state_revision": "123:9",
        "bridge": {
            "controller_sequence": 10_000,
            "decision_sequence": "10:20",
            "controller_event_id": 7,
        },
        "ledger": {
            "revision": 9,
            "health": {"strategy_safe": True},
        },
        "continuity": {"round_epoch": 3},
        "latency_ms": {"total": 420.0},
    })
    path = tmp_path / "trace.ndjson"

    append_execution_trace(
        path,
        state,
        action="discard",
        command="swipefast V1-4 400 665 640 350 450",
        now=10.7,
    )

    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["action"] == "discard"
    assert record["code"] == "L6"
    assert record["decision_sequence"] == "10:20"
    assert record["ledger_verified"] is True
    assert record["ledger_round_id"] is None
    assert record["hand_codes"] == ["L6", "U7"]
    assert record["end_to_end_ms"] == 700.0


def test_discard_execution_receipt_binds_round_event_and_code(tmp_path):
    state = _state(
        "discard",
        code="U4",
        hand_codes=["L2", "U4"],
    )
    state.update({
        "bridge": {
            "controller_sequence": 10_000,
            "controller_event_id": 12,
            "target_action_event_id": 7,
        },
        "ledger": {
            "round_id": "round-7",
            "revision": 4,
            "health": {"strategy_safe": True},
            "public_counts": {"U4": 2},
        },
    })

    path = write_execution_receipt(
        tmp_path,
        state,
        action="discard",
        command="swipe",
        now=10.7,
    )

    assert path == tmp_path / "round-7-12-U4.json"
    receipt = json.loads(path.read_text(encoding="utf-8"))
    assert receipt["schema"] == "mayou.execution-receipt.v2"
    assert receipt["ledger_round_id"] == "round-7"
    assert receipt["controller_event_id"] == 12
    assert receipt["controller_action_event_id"] == 7
    assert receipt["code"] == "U4"
    assert receipt["public_count_before"] == 2


def test_execution_lifecycle_reaches_visual_and_ledger_confirmation():
    queued_state = _state("discard", code="U4")
    queued_state.update({
        "state_revision": "10:2",
        "bridge": {
            "controller_epoch": "controller-a",
            "controller_event_id": 12,
            "target_action_event_id": 7,
        },
        "ledger": {
            "round_id": "round-7",
            "revision": 2,
            "events": [],
        },
    })
    execution = queued_execution_state(
        queued_state,
        action="discard",
        command="swipeactionfast V1-4 discard_guide 7 1 2 3 4 450",
        now=10.0,
    )
    closed_window = {
        "devices": {
            "V1-4": {
                "urgency": "idle",
                "active_actions": [],
                "actions": {},
            },
        },
    }

    visual = advance_execution_state(
        execution,
        queued_state,
        closed_window,
        target="V1-4",
        now=10.5,
    )
    assert visual["stage"] == "visual_confirmed"

    committed_state = json.loads(json.dumps(queued_state))
    committed_state["ledger"]["revision"] = 3
    committed_state["ledger"]["events"] = [{
        "index": 8,
        "type": "self_discard_applied",
        "controller_event_id": 12,
        "code": "U4",
    }]
    committed = advance_execution_state(
        visual,
        committed_state,
        closed_window,
        target="V1-4",
        now=10.8,
    )

    assert committed["stage"] == "ledger_committed"
    assert committed["ledger_event_index"] == 8
    assert committed["ledger_revision"] == 3


def test_discard_ledger_receipt_cannot_confirm_an_open_action_window():
    queued_state = _state("discard", code="L1")
    queued_state.update({
        "bridge": {
            "controller_epoch": "controller-a",
            "controller_event_id": 1200,
            "target_action_event_id": 445,
        },
        "ledger": {
            "round_id": "room213985-round-1",
            "revision": 3,
            "events": [{
                "index": 2,
                "type": "self_discard_applied",
                "controller_event_id": 1200,
                "code": "L1",
                "evidence": "execution_receipt",
            }],
        },
    })
    execution = queued_execution_state(
        queued_state,
        action="discard",
        command=(
            "swipeactionfast V1-5 discard_guide 445 "
            "249 665 249 350 450"
        ),
        now=10.0,
    )
    still_open = {
        "devices": {
            "V1-5": {
                "urgency": "turn",
                "active_actions": ["discard_guide"],
                "actions": {"discard_guide": True},
            },
        },
    }

    unchanged = advance_execution_state(
        execution,
        queued_state,
        still_open,
        target="V1-5",
        now=20.0,
    )

    assert unchanged["stage"] == "queued"
    assert "ledger_committed_at_epoch" not in unchanged


def test_claim_execution_completes_as_superseded_without_success():
    queued_state = _state("chi", code="U5")
    queued_state.update({
        "state_revision": "10:2",
        "bridge": {
            "controller_epoch": "controller-a",
            "controller_event_id": 12,
            "target_action_event_id": 7,
        },
        "ledger": {
            "round_id": "round-7",
            "revision": 2,
            "events": [],
        },
    })
    execution = queued_execution_state(
        queued_state,
        action="chi",
        command="tapactioneventfast V1-4 chi_button 7 715 431",
        now=10.0,
    )
    execution["stage"] = "visual_confirmed"
    superseded_state = json.loads(json.dumps(queued_state))
    superseded_state["ledger"]["revision"] = 3
    superseded_state["ledger"]["events"] = [{
        "index": 8,
        "type": "self_claim_superseded",
        "controller_event_id": 12,
        "controller_action_event_id": 7,
        "action": "chi",
        "code": "U5",
        "outcome": "superseded",
    }]
    closed_window = {
        "devices": {
            "V1-4": {
                "urgency": "idle",
                "active_actions": [],
                "actions": {},
            },
        },
    }

    completed = advance_execution_state(
        execution,
        superseded_state,
        closed_window,
        target="V1-4",
        now=10.8,
    )

    assert completed["stage"] == "completed"
    assert completed["completion_basis"] == "ledger_claim_superseded"
    assert completed["outcome"] == "superseded"
    assert completed["claim_applied"] is False
    assert completed["ledger_event_index"] == 8


def test_claim_execution_matches_stable_action_event_across_frame_events():
    queued_state = _state("peng", code="U8")
    queued_state.update({
        "state_revision": "10:2",
        "bridge": {
            "controller_epoch": "controller-a",
            "controller_event_id": 3881,
            "target_action_event_id": 1398,
        },
        "ledger": {
            "round_id": "round-7",
            "revision": 42,
            "events": [],
        },
    })
    execution = queued_execution_state(
        queued_state,
        action="peng",
        command="tapactioneventfast V1-4 peng_button 1398 860 431",
        now=10.0,
    )
    execution["stage"] = "visual_confirmed"
    committed_state = json.loads(json.dumps(queued_state))
    committed_state["ledger"]["revision"] = 65
    committed_state["ledger"]["events"] = [{
        "index": 6,
        "type": "self_claim_applied",
        "controller_event_id": 3880,
        "controller_action_event_id": 1398,
        "confirmation_controller_event_id": 3883,
        "action": "peng",
        "code": "U8",
    }]

    committed = advance_execution_state(
        execution,
        committed_state,
        {"devices": {"V1-4": {"actions": {"discard_guide": True}}}},
        target="V1-4",
        now=10.8,
    )

    assert committed["stage"] == "ledger_committed"
    assert committed["outcome"] == "applied"
    assert committed["ledger_event_index"] == 6
    assert committed["ledger_revision"] == 65


def test_claim_execution_rejects_conflicting_action_event_in_same_round():
    queued_state = _state("peng", code="U8")
    queued_state.update({
        "state_revision": "10:2",
        "bridge": {
            "controller_epoch": "controller-a",
            "controller_event_id": 3881,
            "target_action_event_id": 1398,
        },
        "ledger": {
            "round_id": "round-7",
            "revision": 42,
            "events": [],
        },
    })
    execution = queued_execution_state(
        queued_state,
        action="peng",
        command="tapactioneventfast V1-4 peng_button 1398 860 431",
        now=10.0,
    )
    execution["stage"] = "visual_confirmed"
    conflicting_state = json.loads(json.dumps(queued_state))
    conflicting_state["ledger"]["events"] = [{
        "index": 6,
        "type": "self_claim_applied",
        "controller_event_id": 3881,
        "controller_action_event_id": 1402,
        "action": "peng",
        "code": "U8",
    }]

    unchanged = advance_execution_state(
        execution,
        conflicting_state,
        {"devices": {"V1-4": {"actions": {"discard_guide": True}}}},
        target="V1-4",
        now=10.8,
    )

    assert unchanged["stage"] == "visual_confirmed"
    assert "ledger_event_index" not in unchanged


def test_claim_window_closure_alone_remains_visual_confirmed():
    queued_state = _state("chi", code="U5")
    queued_state.update({
        "state_revision": "10:2",
        "bridge": {
            "controller_epoch": "controller-a",
            "controller_event_id": 12,
            "target_action_event_id": 7,
        },
        "ledger": {
            "round_id": "round-7",
            "revision": 2,
            "events": [],
        },
    })
    execution = queued_execution_state(
        queued_state,
        action="chi",
        command="tapactioneventfast V1-4 chi_button 7 715 431",
        now=10.0,
    )
    closed_window = {
        "devices": {
            "V1-4": {
                "urgency": "idle",
                "active_actions": [],
                "actions": {},
            },
        },
    }

    result = advance_execution_state(
        execution,
        queued_state,
        closed_window,
        target="V1-4",
        now=10.5,
    )

    assert result["stage"] == "visual_confirmed"
    assert "outcome" not in result


def test_chi_execution_completes_as_superseded_from_peer_peng_and_discard():
    queued_state = _state("chi", code="L8")
    queued_state.update({
        "state_revision": "1785929539577:492",
        "bridge": {
            "controller_epoch": "controller-a",
            "controller_event_id": 86,
            "target_action_event_id": 26,
        },
        "ledger": {
            "round_id": "round-7",
            "revision": 492,
            "events": [],
        },
    })
    execution = queued_execution_state(
        queued_state,
        action="chi",
        command="tapactioneventfast V1-5 chi_button 26 715 431",
        now=25.0,
    )
    execution["target_device"] = "V1-5"
    execution["stage"] = "visual_confirmed"
    records = [
        {
            "status": "queued",
            "device": "V1-7",
            "action": "peng",
            "code": "L8",
            "controller_epoch": "controller-a",
            "controller_event_id": 30,
            "executed_at_epoch": 20.0,
        },
        {
            "status": "queued",
            "device": "V1-7",
            "action": "discard",
            "code": "U1",
            "controller_epoch": "controller-a",
            "controller_event_id": 32,
            "executed_at_epoch": 28.0,
        },
    ]

    completed = advance_execution_state(
        execution,
        queued_state,
        {"devices": {"V1-5": {"actions": {}}}},
        target="V1-5",
        now=29.0,
        peer_execution_records=records,
    )

    assert completed["stage"] == "completed"
    assert completed["outcome"] == "superseded"
    assert completed["claim_applied"] is False
    assert completed["completion_basis"] == (
        "peer_higher_priority_claim_followed_by_discard"
    )
    evidence = completed["peer_supersession_evidence"]
    assert evidence["peer_device"] == "V1-7"
    assert evidence["peer_claim_event_id"] == 30
    assert evidence["peer_discard_event_id"] == 32


def test_peer_peng_without_followup_discard_cannot_complete_target_chi():
    queued_state = _state("chi", code="L8")
    queued_state.update({
        "bridge": {"controller_epoch": "controller-a"},
        "ledger": {"events": []},
    })
    execution = {
        "target_device": "V1-5",
        "stage": "visual_confirmed",
        "action": "chi",
        "code": "L8",
        "controller_epoch": "controller-a",
        "queued_at_epoch": 25.0,
    }

    unchanged = advance_execution_state(
        execution,
        queued_state,
        {"devices": {"V1-5": {"actions": {}}}},
        target="V1-5",
        now=29.0,
        peer_execution_records=[{
            "status": "queued",
            "device": "V1-7",
            "action": "peng",
            "code": "L8",
            "controller_epoch": "controller-a",
            "controller_event_id": 30,
            "executed_at_epoch": 20.0,
        }],
    )

    assert unchanged["stage"] == "visual_confirmed"


def test_room213985_peer_pass_counts_once_as_claim_resolution_progress():
    fixture_dir = Path(
        "tests/cv_fixtures/"
        "20260806-claim-resolution-peer-progress-room213985"
    )
    metadata = json.loads(
        (fixture_dir / "metadata.json").read_text(encoding="utf-8")
    )
    target = metadata["fixtures"][
        "room213985-v1-5-chi-visual-confirmed.png"
    ]
    peer = metadata["fixtures"]["room213985-v1-6-peer-response.png"]
    execution = {
        "target_device": "V1-5",
        "stage": "visual_confirmed",
        "action": target["execution_action"],
        "code": target["execution_code"],
        "controller_epoch": "controller-a",
        "controller_action_event_id": target["controller_action_event_id"],
        "queued_at_epoch": 1785946482.689601,
        "visual_confirmed_at_epoch": target["visual_confirmed_at_epoch"],
        "updated_at_epoch": target["visual_confirmed_at_epoch"],
    }
    records = [{
        "status": "queued",
        "device": peer["device"],
        "action": peer["peer_action"],
        "controller_epoch": "controller-a",
        "controller_event_id": peer["peer_controller_event_id"],
        "executed_at_epoch": peer["peer_executed_at_epoch"],
    }]

    progressed = advance_execution_state(
        execution,
        {"bridge": {"controller_epoch": "controller-a"}, "ledger": {}},
        {"devices": {"V1-5": {"actions": {}}}},
        target="V1-5",
        now=1785946531.0,
        peer_execution_records=records,
    )
    repeated = advance_execution_state(
        progressed,
        {"bridge": {"controller_epoch": "controller-a"}, "ledger": {}},
        {"devices": {"V1-5": {"actions": {}}}},
        target="V1-5",
        now=1785946567.0,
        peer_execution_records=records,
    )

    assert progressed["stage"] == "visual_confirmed"
    assert progressed["updated_at_epoch"] == peer["peer_executed_at_epoch"]
    assert progressed["claim_resolution_progress"] == {
        "peer_device": "V1-6",
        "action": "pass",
        "controller_event_id": 453,
        "executed_at_epoch": peer["peer_executed_at_epoch"],
        "source": "peer_execution_trace",
    }
    assert repeated == progressed


def test_execution_lifecycle_completes_action_without_ledger_commit():
    queued_state = _state("pass")
    queued_state.update({
        "state_revision": "10:2",
        "bridge": {
            "controller_epoch": "controller-a",
            "controller_event_id": 12,
            "target_action_event_id": 7,
        },
        "ledger": {
            "round_id": "round-7",
            "revision": 2,
            "events": [],
        },
    })
    execution = queued_execution_state(
        queued_state,
        action="pass",
        command="tapactioneventfast V1-4 pass_button 7 1145 437",
        now=10.0,
    )
    closed_window = {
        "devices": {
            "V1-4": {
                "urgency": "idle",
                "active_actions": [],
                "actions": {},
            },
        },
    }

    completed = advance_execution_state(
        execution,
        queued_state,
        closed_window,
        target="V1-4",
        now=10.5,
    )

    assert completed["stage"] == "completed"
    assert completed["completion_basis"] == "visual_confirmation"
    assert completed["visual_confirmed_at_epoch"] == 10.5
    assert completed["completed_at_epoch"] == 10.5


def test_pass_execution_completes_when_next_response_event_is_already_open():
    queued_state = _state("pass")
    queued_state.update({
        "state_revision": "10:2",
        "bridge": {
            "controller_epoch": "controller-a",
            "controller_event_id": 12,
            "target_action_event_id": 7,
        },
        "ledger": {
            "round_id": "round-7",
            "revision": 2,
            "events": [],
        },
    })
    execution = queued_execution_state(
        queued_state,
        action="pass",
        command="tapactioneventfast V1-4 pass_button 7 1145 437",
        now=10.0,
    )
    next_response = json.loads(json.dumps(queued_state))
    next_response["bridge"]["controller_event_id"] = 13
    next_response["bridge"]["target_action_event_id"] = 8
    open_window = {
        "devices": {
            "V1-4": {
                "urgency": "response",
                "active_actions": ["chi_button", "pass_button"],
                "actions": {"action_bar": True, "pass_button": True},
            },
        },
    }

    completed = advance_execution_state(
        execution,
        next_response,
        open_window,
        target="V1-4",
        now=10.5,
    )

    assert completed["stage"] == "completed"
    assert completed["completion_basis"] == "action_event_advanced"
    assert completed["visual_confirmed_at_epoch"] == 10.5
    assert completed["completed_at_epoch"] == 10.5


def test_pass_execution_stays_queued_while_same_response_event_is_open():
    queued_state = _state("pass")
    queued_state["bridge"] = {
        "controller_epoch": "controller-a",
        "controller_event_id": 12,
        "target_action_event_id": 7,
    }
    execution = queued_execution_state(
        queued_state,
        action="pass",
        command="tapactioneventfast V1-4 pass_button 7 1145 437",
        now=10.0,
    )
    same_window = {
        "devices": {
            "V1-4": {
                "urgency": "response",
                "active_actions": ["pass_button"],
                "actions": {"action_bar": True, "pass_button": True},
            },
        },
    }

    unchanged = advance_execution_state(
        execution,
        queued_state,
        same_window,
        target="V1-4",
        now=10.5,
    )

    assert unchanged["stage"] == "queued"
    assert "completion_basis" not in unchanged


def test_opening_guide_preledger_discard_completes_from_visual_proof():
    proof = {
        "selected_tile_must_be_current_visible_bottom": True,
        "unknown_identity_metric_resolved": False,
        "current_unknown_position_keys": ["top:931:1"],
    }
    queued_state = _state(
        "discard",
        code="U4",
        decision_mode="opening_guide_partial_visible_baseline",
        opening_guide_partial_proof=proof,
    )
    queued_state.update({
        "target_device": "V1-5",
        "state_revision": "1786302803122:20",
        "bridge": {
            "controller_epoch": "controller-a",
            "controller_event_id": 1226,
            "target_action_event_id": 425,
        },
        "ledger": {
            "round_id": "prior-round-4",
            "revision": 20,
            "events": [],
        },
    })
    execution = queued_execution_state(
        queued_state,
        action="discard",
        command="swipeactionfast V1-5 discard_guide 425 529 665 529 350 450",
        now=10.0,
    )

    assert execution["requires_ledger_commit"] is False
    assert execution["ledger_round_id"] is None
    assert execution["prior_ledger_round_id"] == "prior-round-4"
    assert execution["decision_mode"] == (
        "opening_guide_partial_visible_baseline"
    )
    assert execution["opening_guide_partial_proof"] == proof

    closed_window = {
        "devices": {
            "V1-5": {
                "urgency": "observing",
                "active_actions": [],
                "actions": {},
            },
        },
    }
    visual = advance_execution_state(
        execution,
        queued_state,
        closed_window,
        target="V1-5",
        now=10.5,
    )
    completed = advance_execution_state(
        visual,
        queued_state,
        closed_window,
        target="V1-5",
        now=11.0,
    )

    assert visual["stage"] == "visual_confirmed"
    assert completed["stage"] == "completed"
    assert completed["completion_basis"] == (
        "opening_guide_preledger_visual_confirmation"
    )
    assert completed["completed_at_epoch"] == 11.0


def test_opening_guide_preledger_exception_requires_exact_proof():
    invalid_proofs = [
        None,
        {
            "selected_tile_must_be_current_visible_bottom": True,
            "unknown_identity_metric_resolved": True,
        },
        {
            "selected_tile_must_be_current_visible_bottom": False,
            "unknown_identity_metric_resolved": False,
        },
    ]
    for proof in invalid_proofs:
        state = _state(
            "discard",
            code="U4",
            decision_mode="opening_guide_partial_visible_baseline",
            opening_guide_partial_proof=proof,
        )
        state.update({
            "bridge": {"controller_epoch": "controller-a"},
            "ledger": {"round_id": None, "revision": 20},
        })
        execution = queued_execution_state(
            state,
            action="discard",
            command="swipeactionfast V1-4 discard_guide 425 529 665 529 350 450",
            now=10.0,
        )
        assert execution["requires_ledger_commit"] is True

    ordinary = _state("discard", code="U4")
    ordinary.update({
        "bridge": {"controller_epoch": "controller-a"},
        "ledger": {"round_id": "round-1", "revision": 3},
    })
    execution = queued_execution_state(
        ordinary,
        action="discard",
        command="swipeactionfast V1-4 discard_guide 7 529 665 529 350 450",
        now=10.0,
    )
    assert execution["requires_ledger_commit"] is True


def test_chi_execution_completes_when_guarded_choice_window_opens():
    queued_state = _state("chi", code="U4")
    queued_state.update({
        "state_revision": "10:2",
        "bridge": {
            "controller_epoch": "controller-a",
            "controller_event_id": 12,
            "target_action_event_id": 7,
        },
        "ledger": {
            "round_id": "round-7",
            "revision": 2,
            "events": [],
        },
    })
    execution = queued_execution_state(
        queued_state,
        action="chi",
        command="tapactioneventfast V1-4 chi_button 7 715 431",
        now=10.0,
    )
    choice_state = _state(
        "choose_chi_option",
        code="U4",
        point=[678, 410],
    )
    choice_state["bridge"] = {
        "controller_epoch": "controller-a",
        "controller_event_id": 13,
        "target_action_event_id": 8,
    }
    choice_window = {
        "devices": {
            "V1-4": {
                "urgency": "claim_choice",
                "active_actions": ["chi_choice_popup"],
                "actions": {"chi_choice_popup": True},
            },
        },
    }

    completed = advance_execution_state(
        execution,
        choice_state,
        choice_window,
        target="V1-4",
        now=10.5,
    )

    assert completed["stage"] == "completed"
    assert completed["completion_basis"] == "followup_action_window"
    assert completed["visual_confirmed_at_epoch"] == 10.5
    assert completed["completed_at_epoch"] == 10.5


def test_semantic_action_waits_for_supervision_before_retry():
    assert action_is_locked("pass", "pass", 10.0, 39.9)
    assert not action_is_locked("pass", "pass", 10.0, 40.0)


def test_live_state_requires_action_to_still_be_visible():
    live = {
        "devices": {
            "V1-4": {
                "urgency": "response",
                "active_actions": ["peng_button", "pass_button"],
                "actions": {
                    "peng_button": True,
                    "pass_button": True,
                    "chi_button": False,
                },
            }
        }
    }

    assert live_state_supports_action(live, "V1-4", "pass")
    assert live_state_supports_action(live, "V1-4", "peng")
    assert not live_state_supports_action(live, "V1-4", "chi")


def test_stable_remote_png_replaces_smeared_live_action_window():
    live = {
        "devices": {
            "V1-4": {
                "urgency": "transition",
                "active_actions": ["dealing"],
                "actions": {"dealing": True},
            },
        },
    }
    state = _state("pass")
    state["bridge"] = {
        "target_frame_source": "stable_remote_png",
        "target_urgency": "response",
        "target_active_actions": ["chi_button", "pass_button"],
    }
    state["perception"]["actions"] = {
        "action_bar": True,
        "chi_button": True,
        "pass_button": True,
    }

    effective = effective_action_state(state, live, "V1-4")

    assert live_state_supports_action(effective, "V1-4", "pass")
    assert live_state_supports_action(effective, "V1-4", "chi")
    assert effective["devices"]["V1-4"]["urgency"] == "response"


def test_settlement_confirm_uses_raw_action_flags():
    live = {
        "devices": {
            "V1-4": {
                "urgency": "settlement",
                "active_actions": ["round_settlement"],
                "actions": {
                    "round_settlement": True,
                    "confirm_button": True,
                },
            }
        }
    }

    assert live_state_supports_action(live, "V1-4", "confirm")


def test_player_info_close_uses_popup_point_and_guard():
    assert command_for_decision(_state("close_player_info"), "V1-4") == (
        "close_player_info", "tapfast V1-4 1183 105",
    )
    live = {
        "devices": {
            "V1-4": {
                "urgency": "blocking_popup",
                "active_actions": ["player_info_popup"],
                "actions": {"player_info_popup": True},
            }
        }
    }

    assert live_state_supports_action(live, "V1-4", "close_player_info")


def test_panel_pauses_while_room_manager_owns_navigation(tmp_path):
    state = tmp_path / "room-manager.json"
    state.write_text('{"stage":"creating"}', encoding="utf-8")
    assert not room_manager_allows_gameplay(state)

    state.write_text('{"stage":"monitoring"}', encoding="utf-8")
    assert room_manager_allows_gameplay(state)
