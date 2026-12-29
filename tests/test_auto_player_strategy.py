from copy import deepcopy
from dataclasses import replace
import io
import json
from pathlib import Path

import numpy as np

from tools.adb import auto_player
from tools.adb.auto_player import (
    Detection,
    evaluate_bi_choice_options,
    evaluate_chi_claim,
    evaluate_chi_choice_options,
    evaluate_peng_claim,
    evaluate_response_interest,
    rank_discard_codes,
    response_hand_quality,
    choose_strategy_discard_state,
    strategy_hand_quality,
    visual_state_signature,
)


def _write_transport_receipt(
    commands: Path,
    command_file: Path,
    command: str,
    *,
    completed_at: float,
) -> None:
    path = commands.parent / "command-receipts.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        payload = {"receipts": {}}
    payload.setdefault("receipts", {})[command_file.name] = {
        "status": "accepted",
        "completed_at_epoch": completed_at,
        "records": [{"command": command, "accepted": True}],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_latest_frame_skips_a_transiently_locked_candidate(
    monkeypatch,
    tmp_path,
):
    fallback = tmp_path / "V1-4.1.png"
    locked = tmp_path / "V1-4.2.png"
    fallback.write_bytes(b"fallback")
    locked.write_bytes(b"locked")
    original_stat = Path.stat

    def flaky_stat(path, *args, **kwargs):
        if path == locked:
            raise PermissionError("transient sharing violation")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(auto_player, "FRAMES", tmp_path)
    monkeypatch.setattr(Path, "stat", flaky_stat)

    assert auto_player.latest_frame("V1-4", max_age=60.0) == fallback


def test_command_sequence_is_constant_time_and_monotonic(monkeypatch):
    ticks = iter((1000, 1000, 999))
    monkeypatch.setattr(auto_player.time, "time_ns", lambda: next(ticks))
    monkeypatch.setattr(auto_player, "_LAST_COMMAND_SEQUENCE", 0)

    assert [auto_player.next_seq() for _ in range(3)] == [1000, 1001, 1002]


def test_write_command_uses_timestamp_sequence_without_history_scan(
    monkeypatch,
    tmp_path,
):
    commands = tmp_path / "commands"
    done = commands / "done"
    done.mkdir(parents=True)
    (done / "999999999999999999999-old.cmd").write_text(
        "tapfast V1-4 1 1\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(auto_player, "COMMANDS", commands)
    monkeypatch.setattr(auto_player, "_LAST_COMMAND_SEQUENCE", 0)
    monkeypatch.setattr(auto_player.time, "time_ns", lambda: 123456789)

    path = auto_player.write_command("bounded", ["tapfast V1-4 1 1"])

    assert path.name == "123456789-bounded.cmd"
    assert path.read_text(encoding="utf-8") == "tapfast V1-4 1 1\n"


def test_chi_choice_prefers_more_remaining_improving_draws():
    hand = "L4 L7 L8 U9 L10 U1 U4 U5 L6 U7 U8 U9 U10".split()
    options = [
        {
            "index": 0,
            "point": [597, 410],
            "tiles": [
                {"code": "U5", "confidence": 0.84},
                {"code": "L6", "confidence": 0.86},
                {"code": "L7", "confidence": 0.91},
            ],
        },
        {
            "index": 1,
            "point": [678, 410],
            "tiles": [
                {"code": "U5", "confidence": 0.82},
                {"code": "L4", "confidence": 0.82},
                {"code": "L6", "confidence": 0.86},
            ],
        },
    ]

    decision = evaluate_chi_choice_options(hand, options)

    assert decision["offered_tile"] == "L5"
    assert decision["selected_index"] == 1
    assert decision["point"] == [678, 410]
    assert decision["selection_policy"] == (
        "minimum_claim_shanten_then_post_discard_shanten_safety_and_live_draws"
    )
    assert [option["rank"] for option in decision["ranked_options"]] == [1, 2]
    assert [option["selected"] for option in decision["ranked_options"]] == [
        True, False,
    ]
    assert decision["ranked_options"][0]["improving_kind_count"] == len(
        decision["ranked_options"][0]["improving_codes"]
    )
    assert (
        decision["remaining_improving_draws"]
        > decision["ranked_options"][1]["remaining_improving_draws"]
    )


def test_chi_choice_incident_prefers_original_response_support_pair():
    hand = "U9 L1 L2 U5 U7 U8 U9 L10".split()
    options = [
        {
            "index": 0,
            "point": [597, 410],
            "tiles": [
                {"code": "U6", "confidence": 1.0},
                {"code": "U7", "confidence": 0.7485},
                {"code": "U8", "confidence": 0.7217},
            ],
        },
        {
            "index": 1,
            "point": [678, 410],
            "tiles": [
                {"code": "U6", "confidence": 1.0},
                {"code": "U5", "confidence": 0.7952},
                {"code": "U7", "confidence": 0.748},
            ],
        },
    ]

    decision = evaluate_chi_choice_options(
        hand,
        options,
        meld_types=["chi", "chi"],
    )

    assert decision["selected_index"] == 1
    assert decision["point"] == [678, 410]
    assert decision["offered_tile"] == "U6"
    assert decision["support_tiles"] == ["U5", "U7"]
    assert decision["shanten_before"] == 3
    assert decision["shanten_after"] == 2
    assert decision["post_claim_discard"] == "L1"
    assert decision["remaining_improving_draws"] == 17


def test_choice_offered_tile_uses_event_bound_claim_when_popup_obscures_it():
    visual = {
        "visible": False,
        "code": None,
        "confidence": 0.0,
    }
    claim = {
        "claim_action": "chi",
        "claim_code": "U6",
        "claim_event_id": 253,
        "choice_event_id": 254,
    }

    resolved, bound = auto_player.resolve_choice_offered_tile(visual, claim)

    assert bound is True
    assert resolved["code"] == "U6"
    assert resolved["confidence"] == 1.0
    assert resolved["identity_source"] == "event_bound_claim_context"

    visible, rebound = auto_player.resolve_choice_offered_tile(
        {"visible": True, "code": "L4", "confidence": 0.82},
        claim,
    )
    assert rebound is False
    assert visible["code"] == "L4"


def test_chi_choice_tie_matches_the_response_support_pair():
    hand = "L3 U7 U8 U1 L3 U5 U6 U7 U8 U9 U10".split()
    options = [
        {
            "index": 0,
            "point": [597, 410],
            "tiles": [
                {"code": "U9", "confidence": 0.86},
                {"code": "U8", "confidence": 0.72},
                {"code": "U10", "confidence": 0.70},
            ],
        },
        {
            "index": 1,
            "point": [678, 410],
            "tiles": [
                {"code": "U9", "confidence": 0.86},
                {"code": "U7", "confidence": 0.75},
                {"code": "U8", "confidence": 0.74},
            ],
        },
    ]

    response = evaluate_chi_claim(hand, "U9")
    choice = evaluate_chi_choice_options(hand, options)

    assert response["support_tiles"] == ["U7", "U8"]
    assert response["selection_policy"] == (
        "minimum_claim_shanten_then_post_discard_shanten_safety_and_live_draws"
    )
    assert response["option_evaluations"][0]["rank"] == 1
    assert response["option_evaluations"][0]["selected"] is True
    assert choice["support_tiles"] == ["U7", "U8"]
    assert choice["selected_index"] == 1
    assert choice["point"] == [678, 410]


def test_bi_choice_accounts_for_the_first_chi_group():
    hand = "L3 U7 U8 U1 L3 U5 U6 U7 U8 U9 U10".split()
    options = [
        {
            "index": 0,
            "point": [590, 150],
            "tiles": [
                {"code": "U9", "confidence": 0.86},
                {"code": "U8", "confidence": 0.73},
                {"code": "U10", "confidence": 0.69},
            ],
        },
        {
            "index": 1,
            "point": [693, 150],
            "tiles": [
                {"code": "U9", "confidence": 0.86},
                {"code": "U7", "confidence": 0.72},
                {"code": "U8", "confidence": 0.72},
            ],
        },
    ]

    decision = evaluate_chi_choice_options(
        hand,
        options,
        prior_claim_codes=["U9", "U7", "U8"],
    )

    assert decision["support_tiles"] == ["U8", "U10"]
    assert decision["selected_index"] == 0
    assert decision["point"] == [590, 150]
    assert decision["prior_claim"]["support_tiles"] == ["U7", "U8"]
    assert (
        decision["remaining_improving_draws"]
        > decision["ranked_options"][1]["remaining_improving_draws"]
    )


def test_bi_choice_uniquely_completes_incident_options_before_ranking():
    hand = "U3 L4 U5 U1 U2 U3 U4 U5 L7 L8".split()
    options = [
        {
            "index": 0,
            "point": [590, 150],
            "bbox": {"x": 566, "y": 75, "w": 49, "h": 145},
            "tiles": [
                {"code": "U4", "confidence": 0.7876},
                {"code": "?", "confidence": 0.6946},
                {"code": "U5", "confidence": 0.7163},
            ],
        },
        {
            "index": 1,
            "point": [693, 150],
            "bbox": {"x": 669, "y": 75, "w": 49, "h": 145},
            "tiles": [
                {"code": "U4", "confidence": 0.7876},
                {"code": "U2", "confidence": 0.6089},
                {"code": "?", "confidence": 0.7104},
            ],
        },
    ]

    decision = evaluate_bi_choice_options(
        hand,
        options,
        meld_types=["chi"],
        prior_claim_codes=["U4", "L4", "L4"],
        popup_visible=True,
    )

    assert decision["status"] == "recommendation"
    assert decision["selected_index"] == 0
    assert decision["point"] == [590, 150]
    assert decision["legal_inferred_option_indices"] == [0, 1]
    assert decision["support_tiles"] == ["U3", "U5"]


def test_bi_choice_fallback_requires_popup_claim_and_upper_geometry():
    options = [
        {
            "index": 0,
            "point": [590, 150],
            "bbox": {"x": 566, "y": 75, "w": 49, "h": 145},
            "tiles": [],
        },
        {
            "index": 1,
            "point": [693, 150],
            "bbox": {"x": 669, "y": 75, "w": 49, "h": 145},
            "tiles": [],
        },
    ]
    kwargs = {
        "hand_codes": ["L1", "L2"],
        "options": options,
        "prior_claim_codes": ["U4", "L4", "L4"],
    }

    decision = evaluate_bi_choice_options(
        **kwargs,
        popup_visible=True,
    )
    hidden = evaluate_bi_choice_options(
        **kwargs,
        popup_visible=False,
    )
    unbound = evaluate_bi_choice_options(
        ["L1", "L2"],
        options,
        prior_claim_codes=[],
        popup_visible=True,
    )

    assert decision["selection_policy"] == (
        "mandatory_client_validated_bi_fallback"
    )
    assert decision["point"] == [590, 150]
    assert hidden["point"] is None
    assert unbound["point"] is None


def test_visual_offered_tile_case_is_immutable_during_chi_evaluation():
    codes = "L4 L7 L8 U9 L10 U1 U4 U5 L6 U7 U8 U9 U10".split()
    hand = {
        "top": [(code, 0.9) for code in codes[:5]],
        "bottom": [(code, 0.9) for code in codes[5:]],
        "detected_count": 13,
        "top_occluded": True,
    }

    decision = auto_player.choose_chi_response_state(
        hand, {"columns": []}, "U5",
    )

    assert decision["offered_tile"] == "U5"
    assert "offered_case_corrected" not in decision
    assert decision["take"] is False


def test_device_strategy_profiles_are_explicit_and_rollback_safe():
    profiles = auto_player.parse_device_strategy_profiles([
        "V1-6=baseline_safe_v2",
        "V1-7=baseline_value_v2",
    ])

    assert profiles == {
        "V1-4": "baseline_v1",
        "V1-6": "baseline_safe_v2",
        "V1-7": "baseline_value_v2",
    }


def test_execution_invariant_blocks_worse_shanten_fallback():
    decision = auto_player._enforce_discard_execution_invariant({
        "point": (500, 650),
        "code": "U5",
        "status": "recommendation",
        "strategy_ready": True,
        "ranked_options": [
            {"rank": 1, "selected": True, "code": "L1", "shanten_after": 0},
            {"rank": 2, "selected": False, "code": "U5", "shanten_after": 2},
        ],
    })

    assert decision["point"] is None
    assert decision["code"] is None
    assert decision["profile_selected_code"] == "L1"
    assert decision["rejected_execution_code"] == "U5"
    assert decision["override_reason"] == (
        "blocked_worse_shanten_execution_candidate"
    )


def test_profile_selected_duplicate_bottom_is_remapped_before_invariant():
    hand = {
        "top": [("L3", 0.78)],
        "bottom": [("U2", 0.95), ("L3", 0.60)],
        "positions": {
            "bottom": [
                {
                    "x": 494, "y": 619, "w": 82, "h": 93,
                    "position_key": "bottom:494",
                    "recognition": {
                        "best_code": "U2", "margin": 0.50,
                        "ambiguous": False,
                    },
                },
                {
                    "x": 576, "y": 619, "w": 81, "h": 93,
                    "position_key": "bottom:576",
                    "recognition": {
                        "best_code": "L3", "margin": 0.27,
                        "runner_up_code": "L2",
                        "runner_up_confidence": 0.32,
                        "ambiguous": False,
                    },
                },
            ],
        },
    }
    original = {
        "point": (535, 665),
        "code": "U2",
        "status": "recommendation",
        "strategy_ready": True,
        "hand_quality": {
            "strategy_ready": True,
            "duplicate_supported_low_confidence_count": 1,
        },
        "ranked_options": [
            {"rank": 1, "selected": True, "code": "L3", "shanten_after": 0},
            {"rank": 2, "selected": False, "code": "U2", "shanten_after": 2},
        ],
    }

    remapped = auto_player._remap_profile_selected_duplicate_bottom(
        hand,
        original,
    )
    decision = auto_player._enforce_discard_execution_invariant(remapped)

    assert decision["code"] == "L3"
    assert decision["point"] == (616, 665)
    assert decision["profile_selected_code"] == "L3"
    assert decision["executed_code"] == "L3"
    assert decision["selected_shanten"] == decision["executed_shanten"] == 0
    assert decision["decision_mode"] == (
        "strict_duplicate_supported_selected_remap"
    )


def test_historical_l8_response_is_not_case_corrected_to_u8():
    codes = [
        "L1", "L10", "L2", "L3", "L3", "L4", "L5",
        "L6", "L8", "L8", "U10", "U2", "U6", "U7",
    ]
    hand = {
        "top": [(code, 0.9) for code in codes[:7]],
        "bottom": [(code, 0.9) for code in codes[7:]],
        "detected_count": 14,
        "top_occluded": False,
    }

    decision = auto_player.choose_chi_response_state(
        hand,
        {"columns": []},
        "L8",
        visible_public_counts={},
        pao_danger_codes=set(),
        visible_discard_counts={"U1": 1, "U4": 1},
    )

    assert decision["offered_tile"] == "L8"
    assert "offered_case_corrected" not in decision
    assert decision["take"] is False


def test_visual_offered_tile_case_is_immutable_during_peng_evaluation():
    codes = "L5 L5 L1 L2 L3 L4 L6 L7 L8 L9 U1 U2 U3 U4".split()
    hand = {
        "top": [(code, 0.9) for code in codes[:5]],
        "bottom": [(code, 0.9) for code in codes[5:]],
        "detected_count": 14,
        "top_occluded": False,
    }

    decision = auto_player.choose_peng_response_state(
        hand, {"columns": []}, "U5",
    )

    assert decision["tile"] is None
    assert "offered_case_corrected" not in decision
    assert decision["take"] is False


def test_unreadable_multiple_chi_options_wait_for_a_clear_frame():
    options = [
        {"index": 0, "point": [597, 410], "tiles": []},
        {"index": 1, "point": [678, 410], "tiles": []},
    ]

    decision = evaluate_chi_choice_options(["L1", "L2"], options)

    assert decision["status"] == "needs_review"
    assert decision["point"] is None


def test_chi_choice_uses_popup_case_when_stacked_hand_case_is_uncertain():
    hand = "L1 L3 U5 L7 U8 L1 U2 U3 U4 U3 L7 U8".split()
    options = [
        {
            "index": 0,
            "point": [597, 410],
            "tiles": [
                {"code": "L6", "confidence": 0.87},
                {"code": "L7", "confidence": 0.90},
                {"code": "L8", "confidence": 0.91},
            ],
        },
        {
            "index": 1,
            "point": [678, 410],
            "tiles": [
                {"code": "L6", "confidence": 0.87},
                {"code": "L5", "confidence": 0.85},
                {"code": "L7", "confidence": 0.90},
            ],
        },
    ]

    decision = evaluate_chi_choice_options(hand, options)

    assert decision["status"] == "recommendation"
    assert len(decision["ranked_options"]) == 2
    assert any(
        option["resolved_hand_support_tiles"] != option["support_tiles"]
        for option in decision["ranked_options"]
    )


def test_room187731_real_chi_choice_keeps_event_bound_selection(monkeypatch):
    fixture = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260806-room187731-v1-4-chi-choice-freeze-race"
        / "room187731-v1-4-chi-choice-u8-event727.png"
    )
    monkeypatch.setattr(
        auto_player,
        "current_visible_event_snapshot",
        lambda *_args, **_kwargs: ("fixture-room187731", 727, {}),
    )
    recent_claim = {
        "controller_epoch": "fixture-room187731",
        "claim_event_id": 726,
        "executed_at_epoch": auto_player.time.time(),
        "claim_action": "chi",
        "claim_code": "U8",
        "claim_support_tiles": ["U7", "U9"],
        "planned_post_claim_discard": "L1",
        "choice_event_id": 727,
        "event_gap": 1,
    }

    detection = auto_player.detect(
        "V1-4",
        fixture,
        recent_claim_choice=recent_claim,
    )

    assert detection.has_chi_choice is True
    assert detection.action_event_id == 727
    assert detection.chi_choice_decision["status"] == "recommendation"
    assert detection.chi_choice_decision["offered_tile"] == "U8"
    assert detection.chi_choice_decision["support_tiles"] == ["U7", "U9"]
    assert detection.chi_choice_decision["selected_index"] == 0
    assert detection.chi_choice_decision["point"] == [597, 410]
    assert detection.chi_choice_decision["post_claim_discard"] == "L1"


def test_fast_discard_prefers_live_draws_before_small_structure_tie():
    hand = "U2 L2 U6 L6 U8 L10 L1 U2 L4 U6 U7 U8 U9 U10".split()
    bottom = "L1 U2 L4 U6 U7 U8 U9 U10".split()

    ranked = rank_discard_codes(hand, bottom)

    assert ranked[0]["code"] == "L1"
    assert ranked[0]["remaining_structural_draws"] > ranked[1][
        "remaining_structural_draws"
    ]
    assert ranked[0]["shanten_after"] <= ranked[-1]["shanten_after"]


def test_fast_discard_handles_three_closed_tiles_after_four_melds():
    ranked = rank_discard_codes(
        ["U7", "L3", "U7"],
        ["L3", "U7"],
        meld_types=["kan_or_wei", "group_unknown", "peng", "peng"],
    )

    assert ranked[0]["code"] == "L3"
    assert ranked[0]["shanten_after"] == 0


def test_strategy_hand_requires_complete_fifteen_tile_state():
    hand = {
        "top": [("L1", 0.75)] * 5,
        "bottom": [("U1", 0.90)] * 7,
        "detected_count": 12,
    }
    self_layout = {"columns": [{"visible_slots": 3}]}

    quality = strategy_hand_quality(hand, self_layout)

    assert quality["strategy_ready"] is True
    assert quality["visible_total"] == 15


def test_strategy_hand_blocks_unknown_low_confidence_or_occluded_state():
    hand = {
        "top": [("L1", 0.75), ("?", 0.0)],
        "bottom": [("U1", 0.90)] * 11,
        "detected_count": 13,
    }
    self_layout = {"columns": []}

    quality = strategy_hand_quality(hand, self_layout)

    assert quality["strategy_ready"] is False
    assert quality["visible_total"] == 13
    assert len(quality["reasons"]) == 3


def test_strategy_hand_accepts_low_confidence_duplicate_with_clear_peer():
    hand = {
        "top": [("L3", 0.99), ("L3", 0.50), ("U4", 0.90)],
        "bottom": [("U1", 0.90)] * 9,
        "detected_count": 12,
    }
    self_layout = {"columns": [{"visible_slots": 3}]}

    quality = strategy_hand_quality(hand, self_layout)

    assert quality["strategy_ready"] is True
    assert quality["duplicate_supported_low_confidence_count"] == 1


def test_strategy_hand_counts_overlapped_meld_column_as_complete_group():
    hand = {
        "top": [("L1", 0.80)] * 3,
        "bottom": [("U1", 0.90)] * 6,
        "detected_count": 9,
    }
    self_layout = {
        "columns": [
            {"visible_slots": 3, "type_hint": "kan_or_wei"},
            {"visible_slots": 2, "type_hint": "group_unknown"},
        ]
    }

    quality = strategy_hand_quality(hand, self_layout)

    assert quality["strategy_ready"] is True
    assert quality["meld_tile_count"] == 6
    assert quality["visible_total"] == 15




def test_response_hand_accepts_complete_thirteen_tile_state():
    hand = {
        "top": [("L1", 0.75)] * 5,
        "bottom": [("U1", 0.90)] * 8,
        "detected_count": 13,
    }

    quality = response_hand_quality(hand, {"columns": []})

    assert quality["strategy_ready"] is True
    assert quality["visible_total"] == 13


def test_response_hand_blocks_action_bar_occlusion():
    hand = {
        "top": [("L1", 0.42)] * 3,
        "bottom": [("U1", 0.90)] * 8,
        "detected_count": 11,
    }

    quality = response_hand_quality(
        hand, {"columns": [{"visible_slots": 3}]},
    )

    assert quality["strategy_ready"] is False
    assert quality["visible_total"] == 14


def test_response_hand_blocks_lower_bound_count_even_at_valid_total():
    hand = {
        "top": [("L1", 0.90)] * 5,
        "bottom": [("U1", 0.90)] * 8,
        "detected_count": 13,
        "count_is_lower_bound": True,
    }

    quality = response_hand_quality(hand, {"columns": []})

    assert quality["strategy_ready"] is False
    assert quality["count_is_lower_bound"] is True
    assert "lower bound" in quality["reasons"][0]


def test_response_hand_accepts_confident_fourteen_tile_lower_bound():
    hand = {
        "top": [("L1", 0.90)] * 5,
        "bottom": [("U1", 0.90)] * 9,
        "detected_count": 14,
        "count_is_lower_bound": True,
    }

    quality = response_hand_quality(hand, {"columns": []})

    assert quality["strategy_ready"] is True
    assert quality["visible_total"] == 14
    assert quality["count_is_lower_bound"] is True


def test_response_hand_accepts_occluded_duplicate_with_clear_peer():
    hand = {
        "top": [("L3", 0.99), ("L3", 0.98), ("L3", 0.50)],
        "bottom": [("U1", 0.90)] * 10,
        "detected_count": 13,
    }

    quality = response_hand_quality(hand, {"columns": []})

    assert quality["strategy_ready"] is True
    assert quality["duplicate_supported_low_confidence_count"] == 1


def test_fast_discard_avoids_known_pao_tile_at_equal_shanten():
    hand = "L1 L2 L3 L4 L5 L6 L8 U1 U2 U3 U4 U5 U8 U10".split()
    bottom = "L8 U8 U10".split()
    baseline = rank_discard_codes(hand, bottom)
    danger = rank_discard_codes(hand, bottom, pao_danger_codes={baseline[0]["code"]})

    same_shanten = [
        option for option in danger
        if option["shanten_after"] == danger[0]["shanten_after"]
    ]
    if len(same_shanten) > 1:
        assert danger[0]["pao_danger"] is False


def test_fast_discard_prefers_more_exposed_tile_at_equal_shanten():
    hand = "L1 L2 L3 L4 L5 L6 L8 U1 U2 U3 U4 U5 U8 U10".split()
    bottom = "L8 U8 U10".split()
    baseline = rank_discard_codes(hand, bottom)
    tied = [
        option for option in baseline
        if option["shanten_after"] == baseline[0]["shanten_after"]
    ]
    if len(tied) > 1:
        preferred = tied[-1]["code"]
        ranked = rank_discard_codes(
            hand, bottom, visible_discard_counts={preferred: 3},
        )
        same_shanten = [
            option for option in ranked
            if option["shanten_after"] == ranked[0]["shanten_after"]
            and not option["pao_danger"]
        ]
        assert same_shanten[0]["code"] == preferred


def test_fast_discard_prefers_more_live_structural_draws_at_equal_shanten():
    hand = "L1 L2 L3 L4 L5 L6 L8 U1 U2 U3 U4 U5 U8 U10".split()
    bottom = "L8 U8 U10".split()
    baseline = rank_discard_codes(hand, bottom)
    tied = [
        option for option in baseline
        if option["shanten_after"] == baseline[0]["shanten_after"]
        and not option["pao_danger"]
    ]
    assert tied
    starved = tied[0]
    visible = {code: 4 for code in starved["structural_draw_codes"]}

    ranked = rank_discard_codes(
        hand, bottom, visible_public_counts=visible,
    )
    same_shanten = [
        option for option in ranked
        if option["shanten_after"] == ranked[0]["shanten_after"]
        and not option["pao_danger"]
    ]

    assert same_shanten[0]["remaining_structural_draws"] >= same_shanten[-1][
        "remaining_structural_draws"
    ]


def test_public_meld_tiles_reduce_live_draw_count():
    hand = "L1 L2 L3 L4 L5 L6 L8 U1 U2 U3 U4 U5 U8 U10".split()
    bottom = "L8 U8 U10".split()
    baseline = rank_discard_codes(hand, bottom)
    structural_draws = baseline[0]["structural_draw_codes"]
    assert structural_draws

    blocked = rank_discard_codes(
        hand,
        bottom,
        visible_public_counts={structural_draws[0]: 4},
    )

    assert blocked[0]["remaining_structural_draws"] <= max(
        option["remaining_structural_draws"] for option in baseline
    )


def test_complete_known_hand_can_use_degraded_confidence_fallback():
    codes = "L1 L2 L3 L4 L5 L6 L8 U1 U2 U3 U4 U5 U8 U10 U10".split()
    top_codes = codes[:7]
    bottom_codes = codes[7:]
    hand = {
        "top": [
            (code, 0.40 if index == 0 else 0.90)
            for index, code in enumerate(top_codes)
        ],
        "bottom": [(code, 0.90) for code in bottom_codes],
        "codes": codes,
        "detected_count": 15,
        "positions": {
            "top": [],
            "bottom": [
                {"x": 250 + index * 80, "y": 620, "w": 80, "h": 90}
                for index in range(len(bottom_codes))
            ],
        },
    }
    empty_layout = {"columns": [], "column_count": 0}
    pile_layouts = {
        seat: dict(empty_layout) for seat in ("self", "left", "top", "right")
    }
    discard_piles = {
        seat: {"tiles": [], "detected_count": 0, "recognized_count": 0}
        for seat in ("self", "left", "top", "right")
    }

    decision = choose_strategy_discard_state(
        hand, pile_layouts, discard_piles,
    )

    assert decision["strategy_ready"] is True
    assert decision["decision_mode"] == "degraded_complete_hand"
    assert decision["point"] is not None


def test_pointer_visible_red_glyphs_can_use_strict_strategy():
    fixture = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260728-recognition"
        / "v1-6-pointer-unknown-baseline.png"
    )
    img = auto_player.cv2.imread(str(fixture))

    decision = auto_player.choose_strategy_discard(img)

    assert decision["status"] == "recommendation"
    assert decision["decision_mode"] == "strict"
    assert decision["strategy_ready"] is True
    assert decision["unknown_count"] == 0
    assert decision["hand_codes"].count("L10") == 2
    assert decision["confidence"] >= 0.75
    assert 200 <= decision["point"][0] <= 950
    assert 610 <= decision["point"][1] <= 710


def test_baseline_partial_fallback_rejects_unknown_bottom_tile():
    hand = {
        "top": [("L1", 0.90)] * 3,
        "bottom": [("U1", 0.90)] * 7 + [("?", 0.90)],
        "positions": {
            "top": [],
            "bottom": [
                {"x": 250 + index * 80, "y": 619, "w": 80, "h": 93}
                for index in range(8)
            ],
        },
    }
    decision = {
        "status": "needs_review",
        "point": None,
        "hand_quality": {
            "visible_total": 15,
            "unknown_count": 1,
            "reasons": ["1 hand tile(s) are unknown"],
        },
    }

    assert auto_player.baseline_partial_discard_fallback(
        hand, decision,
    ) is decision


def _two_meld_partial_observation_state(*, weak_bottom_confidence=0.73):
    top = [("U2", 0.96), ("?", 0.64), ("L9", 0.62)]
    bottom = [
        ("U2", 0.77),
        ("U5", 0.78),
        ("U6", 0.94),
        ("U7", weak_bottom_confidence),
        ("U8", 0.82),
    ]
    hand = {
        "top": top,
        "bottom": bottom,
        "codes": [code for code, _confidence in top + bottom],
        "detected_count": 8,
        "positions": {
            "top": [],
            "bottom": [
                {"x": 371 + index * 82, "y": 619, "w": 82, "h": 93}
                for index in range(len(bottom))
            ],
        },
    }
    pile_layouts = {
        seat: {"columns": [], "column_count": 0}
        for seat in ("self", "left", "top", "right")
    }
    pile_layouts["self"] = {
        "column_count": 2,
        "columns": [
            {"visible_slots": 4, "type_hint": "pao", "slots": []},
            {"visible_slots": 3, "type_hint": "chi", "slots": []},
        ],
    }
    discard_piles = {
        seat: {"tiles": [], "detected_count": 0, "recognized_count": 0}
        for seat in ("self", "left", "top", "right")
    }
    strict = choose_strategy_discard_state(
        hand,
        pile_layouts,
        discard_piles,
    )
    return hand, strict


def test_baseline_partial_fallback_accepts_four_safe_two_meld_candidates():
    hand, strict = _two_meld_partial_observation_state()

    decision = auto_player.baseline_partial_discard_fallback(hand, strict)

    assert strict["status"] == "needs_review"
    assert strict["hand_quality"]["reasons"] == [
        "1 hand tile(s) are unknown",
        "minimum tile confidence 0.62 is below 0.65",
    ]
    assert decision["status"] == "baseline_fallback"
    assert decision["decision_mode"] == "baseline_partial_observation"
    assert decision["point"] is not None
    assert decision["confidence"] >= 0.75
    assert decision["code"] != "U7"
    assert "L9" not in decision["trusted_codes"]


def test_baseline_partial_fallback_rejects_strategy_unsafe_bottom_tile():
    hand, strict = _two_meld_partial_observation_state(
        weak_bottom_confidence=0.64,
    )

    assert auto_player.baseline_partial_discard_fallback(
        hand,
        strict,
    ) is strict


def test_baseline_partial_fallback_accepts_safe_four_meld_short_hand():
    top = [("?", 0.64)]
    bottom = [("U5", 0.81), ("U7", 0.73)]
    hand = {
        "top": top,
        "bottom": bottom,
        "codes": [code for code, _confidence in top + bottom],
        "detected_count": 3,
        "positions": {
            "top": [
                {"x": 580, "y": 540, "w": 72, "h": 78, "level": 1},
            ],
            "bottom": [
                {"x": 493, "y": 619, "w": 82, "h": 93},
                {"x": 575, "y": 619, "w": 82, "h": 93},
            ],
        },
    }
    pile_layouts = {
        seat: {"columns": [], "column_count": 0}
        for seat in ("self", "left", "top", "right")
    }
    pile_layouts["self"] = {
        "column_count": 4,
        "columns": [
            {"visible_slots": 3, "type_hint": "kan_or_wei", "slots": []},
            {"visible_slots": 3, "type_hint": "chi", "slots": []},
            {"visible_slots": 3, "type_hint": "chi", "slots": []},
            {"visible_slots": 3, "type_hint": "kan_or_wei", "slots": []},
        ],
    }
    discard_piles = {
        seat: {"tiles": [], "detected_count": 0, "recognized_count": 0}
        for seat in ("self", "left", "top", "right")
    }
    strict = choose_strategy_discard_state(
        hand,
        pile_layouts,
        discard_piles,
    )

    decision = auto_player.baseline_partial_discard_fallback(hand, strict)

    assert strict["status"] == "needs_review"
    assert strict["hand_quality"]["reasons"] == [
        "1 hand tile(s) are unknown",
        "minimum tile confidence 0.64 is below 0.65",
    ]
    assert decision["status"] == "baseline_fallback"
    assert decision["decision_mode"] == "baseline_partial_observation"
    assert decision["code"] == "U5"
    assert decision["point"] == (534, 665)
    assert decision["confidence"] == 0.81
    assert "?" not in decision["trusted_codes"]


def _baseline_opening_pointer_state():
    top_codes = ["L2", "L2", "U4", "L4", "L7"]
    bottom_codes = [
        "L1", "U2", "L3", "U4", "?",
        "U6", "L7", "L8", "U9", "?",
    ]
    top_specs = [
        (251, 540, 1),
        (251, 461, 2),
        (413, 540, 1),
        (493, 540, 1),
        (654, 540, 1),
    ]
    bottom_starts = [167, 247, 328, 409, 489, 569, 650, 731, 811, 891]
    top_positions = []
    bottom_positions = []
    observations = []
    top = []
    bottom = []
    for code, (x, y, level) in zip(top_codes, top_specs, strict=True):
        key = f"top:{x + 36}:{level}"
        top.append((code, 0.90))
        top_positions.append({
            "x": x,
            "y": y,
            "w": 72,
            "h": 78,
            "level": level,
            "position_key": key,
        })
        observations.append({
            "row": "top",
            "position_key": key,
            "code": code,
            "confidence": 0.90,
            "ambiguous": False,
        })
    for code, x in zip(bottom_codes, bottom_starts, strict=True):
        key = f"bottom:{x}"
        confidence = 0.0 if code == "?" else 0.90
        bottom.append((code, confidence))
        bottom_positions.append({
            "x": x,
            "y": 619,
            "w": 80 if x != 891 else 81,
            "h": 93,
            "position_key": key,
        })
        observations.append({
            "row": "bottom",
            "position_key": key,
            "code": code,
            "confidence": confidence,
            "ambiguous": code == "?",
        })
    hand = {
        "top": top,
        "bottom": bottom,
        "codes": [code for code, _confidence in top + bottom],
        "detected_count": 15,
        "positions": {
            "top": top_positions,
            "bottom": bottom_positions,
        },
        "observations": observations,
    }
    pile_layouts = {
        seat: {"columns": [], "column_count": 0}
        for seat in ("self", "left", "top", "right")
    }
    discard_piles = {
        seat: {
            "tiles": [],
            "detected_count": 0,
            "recognized_count": 0,
        }
        for seat in ("self", "left", "top", "right")
    }
    decision = choose_strategy_discard_state(
        hand,
        pile_layouts,
        discard_piles,
    )
    img = auto_player.np.zeros((720, 1280, 3), dtype=auto_player.np.uint8)
    img[619:712, 891:972] = (100, 150, 220)
    return img, hand, pile_layouts, discard_piles, decision


def test_baseline_opening_pointer_requires_temporal_proof_and_safe_tile():
    img, hand, layouts, discards, decision = (
        _baseline_opening_pointer_state()
    )
    memory = {}
    for _ in range(11):
        observed = auto_player.baseline_opening_guide_pointer_fallback(
            img,
            hand,
            layouts,
            discards,
            decision,
            memory=memory,
            identity=("controller-a", 77),
        )
        assert observed["point"] is None

    recovered = auto_player.baseline_opening_guide_pointer_fallback(
        img,
        hand,
        layouts,
        discards,
        decision,
        memory=memory,
        identity=("controller-a", 77),
    )

    assert recovered["decision_mode"] == "baseline_opening_guide_pointer"
    assert recovered["point"] not in {(529, 665), (931, 665)}
    assert recovered["confidence"] >= 0.75
    assert recovered["opening_guide_proof"]["frames"] == 12
    assert recovered["opening_guide_proof"]["unresolved_position_keys"] == [
        "bottom:489",
        "bottom:891",
    ]
    assert len(recovered["trusted_codes"]) == 13


def test_baseline_opening_pointer_rebases_after_slot_geometry_moves():
    img, hand, layouts, discards, decision = (
        _baseline_opening_pointer_state()
    )
    shifted = deepcopy(hand)
    key_map = {}
    for row in ("top", "bottom"):
        for position in shifted["positions"][row]:
            old_key = position["position_key"]
            parts = old_key.split(":")
            parts[1] = str(int(parts[1]) + 1)
            new_key = ":".join(parts)
            key_map[old_key] = new_key
            position["x"] += 1
            position["position_key"] = new_key
    for observation in shifted["observations"]:
        observation["position_key"] = key_map[
            observation["position_key"]
        ]

    memory = {}
    observed = auto_player.baseline_opening_guide_pointer_fallback(
        img,
        hand,
        layouts,
        discards,
        decision,
        memory=memory,
        identity=("controller-a", 77),
    )
    assert observed["point"] is None
    original_keys = memory["position_keys"]

    for index in range(12):
        observed = auto_player.baseline_opening_guide_pointer_fallback(
            img,
            shifted,
            layouts,
            discards,
            decision,
            memory=memory,
            identity=("controller-a", 77),
        )
        if index < 11:
            assert observed["point"] is None
    assert memory["position_keys"] != original_keys
    assert memory["frames"] == 12
    assert observed["decision_mode"] == "baseline_opening_guide_pointer"
    assert observed["point"] not in {(530, 665), (932, 665)}


def test_room724508_six_nine_opening_pointer_selects_visible_bottom():
    frame = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260812-opening-guide-six-nine-room724508"
        / "room724508-v1-5-opening-guide-event50.png"
    )
    img = auto_player.cv2.imread(str(frame))
    assert img is not None
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(img, templates)
    layouts = auto_player.detect_meld_pile_layouts(img, templates)
    discards = auto_player.detect_discard_piles(img, templates)
    decision = choose_strategy_discard_state(hand, layouts, discards)

    assert hand["detected_count"] == 15
    assert len(hand["positions"]["top"]) == 6
    assert len(hand["positions"]["bottom"]) == 9
    assert decision["status"] == "needs_review"
    memory = {}
    for _ in range(12):
        observed = auto_player.baseline_opening_guide_pointer_fallback(
            img,
            hand,
            layouts,
            discards,
            decision,
            memory=memory,
            identity=("room724508", 50),
        )

    assert observed["decision_mode"] == "baseline_opening_guide_pointer"
    assert observed["opening_guide_proof"]["type"] == (
        "detached_rightmost_pointer"
    )
    assert observed["opening_guide_proof"][
        "selected_position_key"
    ].startswith("bottom:")
    assert observed["opening_guide_proof"][
        "selected_position_key"
    ] not in observed["opening_guide_proof"][
        "unresolved_position_keys"
    ]
    assert observed["confidence"] >= 0.75


def test_room114015_opening_pointer_double_stack_nines_recover_safely():
    frame = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260805-opening-guide-double-stack-nine"
        / "room114015-v1-4-opening-guide-double-stack-nine-event109.png"
    )
    img = auto_player.cv2.imread(str(frame))
    assert img is not None
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(img, templates)
    layouts = auto_player.detect_meld_pile_layouts(img, templates)
    discards = auto_player.detect_discard_piles(img, templates)
    decision = choose_strategy_discard_state(hand, layouts, discards)

    assert [code for code, _confidence in hand["top"]] == [
        "L3", "L6", "L8", "L9", "L9",
    ]
    assert [code for code, _confidence in hand["bottom"]] == [
        "L1", "L2", "L3", "L4", "L5",
        "U6", "U7", "L8", "U9", "?",
    ]
    assert decision["status"] == "needs_review"
    assert decision["hand_quality"]["unknown_count"] == 1

    memory = {}
    for index in range(11):
        observed = auto_player.baseline_opening_guide_pointer_fallback(
            img,
            hand,
            layouts,
            discards,
            decision,
            memory=memory,
            identity=("4756-1785928125370533000", 109),
            frame_token=f"room114015-event109-{index}",
        )
        assert observed["point"] is None

    recovered = auto_player.baseline_opening_guide_pointer_fallback(
        img,
        hand,
        layouts,
        discards,
        decision,
        memory=memory,
        identity=("4756-1785928125370533000", 109),
        frame_token="room114015-event109-11",
    )

    proof = recovered["opening_guide_proof"]
    assert recovered["decision_mode"] == "baseline_opening_guide_pointer"
    assert recovered["point"] != (931, 665)
    assert recovered["bottom_index"] != 9
    assert recovered["confidence"] >= 0.75
    assert proof["frames"] == 12
    assert proof["unresolved_position_keys"] == ["bottom:891"]
    assert proof["strategy_inferred_position_keys"] == []
    assert proof["unknown_identity_metric_resolved"] is False
    assert proof["strict_metric_increment"] == 0
    assert proof["trusted_position_count"] == 14


def test_room398642_detached_opening_pointer_recovers_compact_stack_safely():
    frame = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260809-opening-guide-compact-stack-room398642"
        / "room398642-v1-4-opening-guide-event1.png"
    )
    img = auto_player.cv2.imread(str(frame))
    assert img is not None
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(img, templates)
    layouts = auto_player.detect_meld_pile_layouts(img, templates)
    discards = auto_player.detect_discard_piles(img, templates)
    decision = choose_strategy_discard_state(hand, layouts, discards)

    assert auto_player.detect_actions(img).discard_guide
    assert auto_player._opening_guide_layouts_have_public_progress(
        layouts,
    ) is False
    assert auto_player._opening_guide_top_discard_is_hud_text(img, discards)
    assert len(hand["top"]) == 5
    assert len(hand["bottom"]) == 10
    assert hand["positions"]["top"][1]["position_key"] == "top:449:1"
    assert hand["top"][1][0] == "?"
    assert hand["positions"]["bottom"][-1]["position_key"] == "bottom:891"
    assert hand["bottom"][-1][1] < auto_player.MIN_STRATEGY_TILE_CONFIDENCE
    assert (
        auto_player._rightmost_bottom_pointer_ratio(
            img,
            hand["positions"]["bottom"],
        )
        < auto_player.BASELINE_OPENING_GUIDE_MIN_POINTER_RATIO
    )
    assert decision["status"] == "needs_review"

    memory = {}
    for index in range(11):
        observed = auto_player.baseline_opening_guide_pointer_fallback(
            img,
            hand,
            layouts,
            discards,
            decision,
            memory=memory,
            identity=("fixture-room398642", 1),
            frame_token=f"room398642-event1-{index}",
        )
        assert observed["point"] is None

    recovered = auto_player.baseline_opening_guide_pointer_fallback(
        img,
        hand,
        layouts,
        discards,
        decision,
        memory=memory,
        identity=("fixture-room398642", 1),
        frame_token="room398642-event1-11",
    )

    proof = recovered["opening_guide_proof"]
    assert recovered["decision_mode"] == "baseline_opening_guide_pointer"
    assert recovered["point"] is not None
    assert recovered["bottom_index"] not in {3, 9}
    assert recovered["confidence"] >= 0.75
    assert proof["type"] == "detached_rightmost_pointer"
    assert proof["opening_guide_visual"] is True
    assert proof["rightmost_pointer_ratio"] < 0.07
    assert proof["unresolved_position_keys"] == [
        "bottom:891",
        "top:449:1",
    ]
    assert proof["unavailable_candidate_position_keys"] == ["bottom:409"]
    assert proof["unknown_identity_metric_resolved"] is False
    assert proof["strict_metric_increment"] == 0
    assert proof["trusted_position_count"] == 13


def test_room118072_top_ting_l10_restores_strict_conservation():
    frame = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260805-top-ting-l10-room118072"
        / "room118072-v1-6-top-ting-l10.png"
    )
    img = auto_player.cv2.imread(str(frame))
    assert img is not None
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(img, templates)
    layouts = auto_player.detect_meld_pile_layouts(img, templates)
    discards = auto_player.detect_discard_piles(img, templates)
    decision = choose_strategy_discard_state(hand, layouts, discards)

    assert [code for code, _confidence in hand["top"]] == [
        "L1", "L1", "L8", "L8", "L9", "L9", "L10",
    ]
    assert [code for code, _confidence in hand["bottom"]] == [
        "U1", "U7", "U8", "U9", "U10",
    ]
    assert decision["status"] == "recommendation"
    assert decision["decision_mode"] == "strict"
    assert decision["code"] == "U7"
    assert decision["confidence"] >= 0.75
    assert decision["hand_quality"]["closed_tile_count"] == 12
    assert decision["hand_quality"]["meld_tile_count"] == 3
    assert decision["hand_quality"]["visible_total"] == 15
    assert decision["hand_quality"]["unknown_count"] == 0


def _baseline_opening_middle_same_stack_state():
    frame = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260731-recognition"
        / "cycle8-opening-guide-middle-stack-l4-v1-4-event422.png"
    )
    img = auto_player.cv2.imread(str(frame))
    assert img is not None
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(img, templates)
    # Keep this fixture focused on the fallback gate even when a later clean
    # L4 template makes the historical ambiguous slot directly recognizable.
    target_key = hand["positions"]["bottom"][4]["position_key"]
    hand["bottom"][4] = ("?", 0.0)
    hand["codes"] = [code for code, _confidence in hand["top"] + hand["bottom"]]
    hand["positions"]["bottom"][4]["recognition"].update({
        "code": "?",
        "ambiguous": True,
    })
    for observation in hand["observations"]:
        if observation["position_key"] == target_key:
            observation.update({
                "code": "?",
                "confidence": 0.0,
                "ambiguous": True,
            })
            break
    layouts = auto_player.detect_meld_pile_layouts(img, templates)
    discards = auto_player.detect_discard_piles(img, templates)
    decision = choose_strategy_discard_state(hand, layouts, discards)
    assert hand["positions"]["bottom"][4]["position_key"] == "bottom:489"
    assert hand["bottom"][4][0] == "?"
    return img, hand, layouts, discards, decision


def _baseline_opening_middle_same_stack_recovery(
    state,
    memory,
    *,
    frame_token,
):
    img, hand, layouts, discards, decision = state
    return auto_player.baseline_opening_guide_pointer_fallback(
        img,
        hand,
        layouts,
        discards,
        decision,
        memory=memory,
        identity=("controller-cycle8", 422),
        frame_token=frame_token,
    )


def test_baseline_opening_middle_same_stack_rejects_second_ambiguous_tile():
    state = _baseline_opening_middle_same_stack_state()
    memory = {}
    for index in range(11):
        observed = _baseline_opening_middle_same_stack_recovery(
            state,
            memory,
            frame_token=f"event422-{index}",
        )
        assert observed["point"] is None

    recovered = _baseline_opening_middle_same_stack_recovery(
        state,
        memory,
        frame_token="event422-11",
    )

    assert recovered["point"] is None
    assert recovered["code"] is None
    assert recovered["status"] == "needs_review"
    assert recovered["unknown_count"] == 2
    assert recovered["hand_codes"].count("?") == 2
    assert len(memory["same_stack_reference"]["frame_tokens"]) == 12
    top_pointer = next(
        observation
        for observation in state[1]["observations"]
        if observation["position_key"] == "top:851:1"
    )
    assert top_pointer["code"] == "?"
    assert top_pointer["margin"] < 0.015


def test_baseline_opening_middle_same_stack_rejects_repeated_frame_token():
    state = _baseline_opening_middle_same_stack_state()
    memory = {}
    for _ in range(12):
        observed = _baseline_opening_middle_same_stack_recovery(
            state,
            memory,
            frame_token="event422-same-frame",
        )

    assert observed["point"] is None
    assert len(memory["same_stack_reference"]["frame_tokens"]) == 1


def test_baseline_opening_middle_same_stack_resets_on_action_event_change():
    state = _baseline_opening_middle_same_stack_state()
    memory = {}
    for index in range(11):
        observed = _baseline_opening_middle_same_stack_recovery(
            state,
            memory,
            frame_token=f"event422-before-reset-{index}",
        )
        assert observed["point"] is None

    img, hand, layouts, discards, decision = state
    observed = auto_player.baseline_opening_guide_pointer_fallback(
        img,
        hand,
        layouts,
        discards,
        decision,
        memory=memory,
        identity=("controller-cycle8", 423),
        frame_token="event423-after-reset",
    )

    assert observed["point"] is None
    assert memory["identity"] == ("controller-cycle8", 423)
    assert len(memory["same_stack_reference"]["frame_tokens"]) == 1


def test_baseline_opening_middle_same_stack_keeps_geometry_gate():
    state = list(_baseline_opening_middle_same_stack_state())
    hand = deepcopy(state[1])
    bottom = hand["positions"]["bottom"][4]
    bottom_center_x = bottom["x"] + bottom["w"] / 2.0
    aligned_top = min(
        hand["positions"]["top"],
        key=lambda position: abs(
            position["x"] + position["w"] / 2.0 - bottom_center_x
        ),
    )
    aligned_top["x"] += 4
    state[1] = hand
    memory = {}

    for index in range(12):
        observed = _baseline_opening_middle_same_stack_recovery(
            tuple(state),
            memory,
            frame_token=f"event422-drift-{index}",
        )

    assert observed["point"] is None
    assert "same_stack_reference" not in memory


def test_baseline_opening_middle_same_stack_keeps_reference_threshold(
    monkeypatch,
):
    state = _baseline_opening_middle_same_stack_state()
    memory = {}
    monkeypatch.setattr(
        auto_player,
        "BASELINE_OPENING_GUIDE_SAME_STACK_MIN_REFERENCE_CONFIDENCE",
        1.01,
    )

    for index in range(12):
        observed = _baseline_opening_middle_same_stack_recovery(
            state,
            memory,
            frame_token=f"event422-threshold-{index}",
        )

    assert observed["point"] is None
    assert "same_stack_reference" not in memory


def test_baseline_opening_middle_same_stack_keeps_click_threshold():
    state = list(_baseline_opening_middle_same_stack_state())
    hand = deepcopy(state[1])
    hand["bottom"][5] = ("U5", 0.74)
    state[1] = hand
    memory = {}

    for index in range(12):
        observed = _baseline_opening_middle_same_stack_recovery(
            tuple(state),
            memory,
            frame_token=f"event422-click-{index}",
        )

    assert observed["point"] is None


def test_baseline_opening_pointer_memory_resets_on_action_event_change():
    img, hand, layouts, discards, decision = (
        _baseline_opening_pointer_state()
    )
    memory = {}
    for _ in range(11):
        auto_player.baseline_opening_guide_pointer_fallback(
            img,
            hand,
            layouts,
            discards,
            decision,
            memory=memory,
            identity=("controller-a", 77),
        )
    assert memory["frames"] == 11

    reset = auto_player.baseline_opening_guide_pointer_fallback(
        img,
        hand,
        layouts,
        discards,
        decision,
        memory=memory,
        identity=("controller-a", 78),
    )

    assert reset["point"] is None
    assert memory["identity"] == ("controller-a", 78)
    assert memory["frames"] == 1


def test_baseline_opening_pointer_rejects_any_public_progress():
    img, hand, layouts, discards, decision = (
        _baseline_opening_pointer_state()
    )
    discards["left"]["detected_count"] = 1
    memory = {}

    for _ in range(20):
        rejected = auto_player.baseline_opening_guide_pointer_fallback(
            img,
            hand,
            layouts,
            discards,
            decision,
            memory=memory,
            identity=("controller-a", 77),
        )

    assert rejected["point"] is None
    assert memory.get("frames", 0) == 0


def test_baseline_opening_pointer_ignores_proven_top_hud_text():
    img, hand, layouts, discards, decision = (
        _baseline_opening_pointer_state()
    )
    fixture = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260731-recognition"
        / "opening-guide-top-hud-false-positive.png"
    )
    incident = auto_player.cv2.imread(str(fixture))
    assert incident is not None
    img[:75, 260:750] = incident[:75, 260:750]
    observed_piles = auto_player.detect_discard_piles(img)
    discards["top"] = observed_piles["top"]

    assert discards["top"]["detected_count"] == 2
    assert discards["top"]["recognized_count"] == 0
    assert discards["top"]["unknown_count"] == 2
    assert auto_player._opening_guide_top_discard_is_hud_text(
        img,
        discards,
    )

    memory = {}
    for _ in range(12):
        recovered = auto_player.baseline_opening_guide_pointer_fallback(
            img,
            hand,
            layouts,
            discards,
            decision,
            memory=memory,
            identity=("controller-a", 77),
        )

    assert recovered["decision_mode"] == "baseline_opening_guide_pointer"
    assert recovered["point"] not in {(529, 665), (931, 665)}
    assert recovered["opening_guide_proof"][
        "ignored_top_hud_false_positive_frames"
    ] == 12


def test_baseline_opening_pointer_rejects_real_top_discards():
    img, hand, layouts, discards, decision = (
        _baseline_opening_pointer_state()
    )
    template = auto_player.np.full(
        (34, 35, 3),
        235,
        dtype=auto_player.np.uint8,
    )
    template[8:27, 15:20] = 20
    img[4:38, 340:375] = template
    img[4:38, 375:410] = template
    observed_piles = auto_player.detect_discard_piles(
        img,
        templates={"lower_1": [template]},
    )
    discards["top"] = observed_piles["top"]

    assert discards["top"]["detected_count"] == 2
    assert not auto_player._opening_guide_top_discard_is_hud_text(
        img,
        discards,
    )

    unknown_discards = dict(discards)
    unknown_discards["top"] = {
        **discards["top"],
        "recognized_count": 0,
        "unknown_count": 2,
        "tiles": [],
    }
    assert not auto_player._opening_guide_top_discard_is_hud_text(
        img,
        unknown_discards,
    )

    memory = {}
    for _ in range(20):
        rejected = auto_player.baseline_opening_guide_pointer_fallback(
            img,
            hand,
            layouts,
            discards,
            decision,
            memory=memory,
            identity=("controller-a", 77),
        )

    assert rejected["point"] is None
    assert memory.get("frames", 0) == 0


def test_baseline_opening_pointer_ignores_opponent_back_only_hand_columns():
    img, hand, layouts, discards, _decision = (
        _baseline_opening_pointer_state()
    )
    hand["bottom"][4] = ("U5", 0.70)
    hand["codes"] = [
        code for code, _confidence in hand["top"] + hand["bottom"]
    ]
    hand["observations"][9].update({
        "code": "U5",
        "confidence": 0.70,
        "ambiguous": False,
    })
    layouts["top"] = {
        "column_count": 2,
        "columns": [
                {
                    "visible_slots": 3,
                    "face_count": 0,
                    "back_count": 3,
                    "type_hint": "kan",
                    "visible_tiles": [],
                    "slots": [
                    {"state": "empty"},
                    {"state": "back"},
                    {"state": "back"},
                    {"state": "back"},
                ],
            },
                {
                    "visible_slots": 3,
                    "face_count": 0,
                    "back_count": 3,
                    "type_hint": "kan",
                    "visible_tiles": [],
                    "slots": [
                    {"state": "empty"},
                    {"state": "back"},
                    {"state": "back"},
                    {"state": "back"},
                ],
            },
        ],
    }
    decision = choose_strategy_discard_state(hand, layouts, discards)
    memory = {}

    for _ in range(12):
        recovered = auto_player.baseline_opening_guide_pointer_fallback(
            img,
            hand,
            layouts,
            discards,
            decision,
            memory=memory,
            identity=("controller-a", 77),
        )

    assert recovered["decision_mode"] == "baseline_opening_guide_pointer"
    assert recovered["point"] not in {(529, 665), (931, 665)}
    assert recovered["opening_guide_proof"][
        "unavailable_candidate_position_keys"
    ] == ["bottom:489"]


def test_baseline_opening_pointer_rejects_opponent_face_up_meld():
    img, hand, layouts, discards, decision = (
        _baseline_opening_pointer_state()
    )
    layouts["top"] = {
        "column_count": 1,
        "columns": [{
            "visible_slots": 3,
            "face_count": 1,
            "back_count": 2,
            "type_hint": "peng",
            "visible_tiles": [{"code": "U5", "confidence": 0.9}],
            "slots": [
                {"state": "empty"},
                {"state": "back"},
                {"state": "back"},
                {"state": "face"},
            ],
        }],
    }
    memory = {}

    for _ in range(20):
        rejected = auto_player.baseline_opening_guide_pointer_fallback(
            img,
            hand,
            layouts,
            discards,
            decision,
            memory=memory,
            identity=("controller-a", 77),
        )

    assert rejected["point"] is None
    assert memory.get("frames", 0) == 0


def test_baseline_opening_pointer_rejects_two_weak_click_candidates():
    img, hand, layouts, discards, _decision = (
        _baseline_opening_pointer_state()
    )
    for bottom_index in (4, 5):
        code = "U5" if bottom_index == 4 else "U6"
        hand["bottom"][bottom_index] = (code, 0.70)
        hand["observations"][5 + bottom_index].update({
            "code": code,
            "confidence": 0.70,
            "ambiguous": False,
        })
    hand["codes"] = [
        code for code, _confidence in hand["top"] + hand["bottom"]
    ]
    decision = choose_strategy_discard_state(hand, layouts, discards)
    memory = {}

    for _ in range(20):
        rejected = auto_player.baseline_opening_guide_pointer_fallback(
            img,
            hand,
            layouts,
            discards,
            decision,
            memory=memory,
            identity=("controller-a", 77),
        )

    assert rejected["point"] is None


def _room151435_dual_trailing_opening_pointer_state():
    frame = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260812-opening-guide-dual-trailing-room151435"
        / "room151435-v1-7-opening-guide-event2715.png"
    )
    img = auto_player.cv2.imread(str(frame))
    assert img is not None
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(img, templates)
    layouts = auto_player.detect_meld_pile_layouts(img, templates)
    discards = auto_player.detect_discard_piles(img, templates)
    decision = choose_strategy_discard_state(hand, layouts, discards)
    return img, hand, layouts, discards, decision


def test_room151435_dual_trailing_opening_pointer_selects_only_clear_tile():
    img, hand, layouts, discards, decision = (
        _room151435_dual_trailing_opening_pointer_state()
    )
    assert hand["detected_count"] == 15
    assert decision["status"] == "needs_review"
    assert decision["hand_quality"]["unknown_count"] == 3
    assert {
        observation["position_key"]
        for observation in hand["observations"]
        if observation["code"] == "?"
    } == {"top:771:1", "bottom:811", "bottom:891"}

    memory = {}
    for index in range(12):
        recovered = auto_player.baseline_opening_guide_pointer_fallback(
            img,
            hand,
            layouts,
            discards,
            decision,
            memory=memory,
            identity=("room151435", 2715),
            frame_token=f"room151435-event2715-{index}",
        )

    proof = recovered["opening_guide_proof"]
    assert recovered["decision_mode"] == "baseline_opening_guide_pointer"
    assert recovered["point"] not in {(851, 665), (931, 665)}
    assert recovered["confidence"] >= 0.75
    assert proof["type"] == "moving_right_guide_pointer"
    assert set(proof["unresolved_position_keys"]) == {
        "top:771:1",
        "bottom:811",
        "bottom:891",
    }
    assert proof["rightmost_pointer_ratio"] >= 0.07
    assert proof["second_trailing_pointer_ratio"] >= 0.035
    assert proof["trusted_position_count"] == 12


def test_room151435_moving_pointer_top_overlap_keeps_same_gate():
    frame = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260812-opening-guide-dual-trailing-room151435"
        / "room151435-v1-7-opening-guide-event2715-top-overlap.png"
    )
    img = auto_player.cv2.imread(str(frame))
    assert img is not None
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(img, templates)
    layouts = auto_player.detect_meld_pile_layouts(img, templates)
    discards = auto_player.detect_discard_piles(img, templates)
    decision = choose_strategy_discard_state(hand, layouts, discards)
    assert decision["hand_quality"]["unknown_count"] == 3

    memory = {}
    for index in range(12):
        recovered = auto_player.baseline_opening_guide_pointer_fallback(
            img,
            hand,
            layouts,
            discards,
            decision,
            memory=memory,
            identity=("room151435-moving", 2715),
            frame_token=f"room151435-moving-event2715-{index}",
        )

    proof = recovered["opening_guide_proof"]
    assert recovered["decision_mode"] == "baseline_opening_guide_pointer"
    assert recovered["point"] not in {(851, 665), (931, 665)}
    assert proof["type"] == "moving_right_guide_pointer"
    assert set(proof["unresolved_position_keys"]) == {
        "top:771:1",
        "top:931:1",
        "bottom:811",
        "bottom:891",
    }
    assert proof["rightmost_pointer_ratio"] >= 0.07
    assert proof["rightmost_top_pointer_ratio"] >= 0.035
    assert proof["trusted_position_count"] == 11


def _room151435_detached_pointer_terminal_state():
    frame = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260812-opening-guide-dual-trailing-room151435"
        / "room151435-v1-7-opening-guide-event2715-detached.png"
    )
    img = auto_player.cv2.imread(str(frame))
    assert img is not None
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(img, templates)
    layouts = auto_player.detect_meld_pile_layouts(img, templates)
    discards = auto_player.detect_discard_piles(img, templates)
    decision = choose_strategy_discard_state(hand, layouts, discards)
    return img, hand, layouts, discards, decision


def test_room151435_detached_pointer_recovers_center_851_slot_safely():
    img, hand, layouts, discards, decision = (
        _room151435_detached_pointer_terminal_state()
    )
    assert decision["hand_quality"]["unknown_count"] == 1
    untrusted = {
        observation["position_key"]
        for observation in hand["observations"]
        if (
            observation.get("ambiguous")
            or observation.get("code") in {None, "?"}
            or float(observation.get("confidence", 0.0))
            < auto_player.MIN_STRATEGY_TILE_CONFIDENCE
        )
    }
    assert untrusted == {"top:771:1", "bottom:811"}

    memory = {}
    for index in range(12):
        recovered = auto_player.baseline_opening_guide_pointer_fallback(
            img,
            hand,
            layouts,
            discards,
            decision,
            memory=memory,
            identity=("room151435-detached", 2715),
            frame_token=f"room151435-detached-event2715-{index}",
        )

    proof = recovered["opening_guide_proof"]
    assert recovered["decision_mode"] == "baseline_opening_guide_pointer"
    assert recovered["point"] != (851, 665)
    assert recovered["confidence"] >= 0.75
    assert proof["type"] == "detached_rightmost_pointer"
    assert set(proof["unresolved_position_keys"]) == untrusted
    assert proof["selected_position_key"] not in untrusted


def test_room137936_detached_pointer_ignores_aligned_top_unknown():
    frame = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260813-opening-guide-aligned-top-room137936"
        / "room137936-v1-6-opening-guide-event1444.png"
    )
    img = auto_player.cv2.imread(str(frame))
    assert img is not None
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(img, templates)
    layouts = auto_player.detect_meld_pile_layouts(img, templates)
    discards = auto_player.detect_discard_piles(img, templates)
    decision = choose_strategy_discard_state(hand, layouts, discards)
    untrusted = {
        observation["position_key"]
        for observation in hand["observations"]
        if (
            observation.get("ambiguous")
            or observation.get("code") in {None, "?"}
            or float(observation.get("confidence", 0.0))
            < auto_player.MIN_STRATEGY_TILE_CONFIDENCE
        )
    }

    assert auto_player.detect_actions(img).discard_guide
    assert hand["detected_count"] == 15
    assert decision["status"] == "needs_review"
    assert untrusted == {"top:851:1", "bottom:891"}

    memory = {}
    for index in range(11):
        observed = auto_player.baseline_opening_guide_pointer_fallback(
            img,
            hand,
            layouts,
            discards,
            decision,
            memory=memory,
            identity=("room137936", 1444),
            frame_token=f"room137936-event1444-{index}",
        )
        assert observed["point"] is None

    recovered = auto_player.baseline_opening_guide_pointer_fallback(
        img,
        hand,
        layouts,
        discards,
        decision,
        memory=memory,
        identity=("room137936", 1444),
        frame_token="room137936-event1444-11",
    )

    proof = recovered["opening_guide_proof"]
    assert recovered["decision_mode"] == "baseline_opening_guide_pointer"
    assert recovered["confidence"] >= 0.75
    assert proof["type"] == "detached_rightmost_pointer"
    assert set(proof["unresolved_position_keys"]) == untrusted
    assert proof["selected_position_key"] not in untrusted
    assert proof["unavailable_candidate_position_keys"] == ["bottom:811"]
    assert proof["trusted_position_count"] == 13


def test_room137936_upper_right_pointer_keeps_aligned_pair_unresolved():
    frame = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260813-opening-guide-aligned-top-room137936"
        / "room137936-v1-6-opening-guide-event1446-top-overlap.png"
    )
    img = auto_player.cv2.imread(str(frame))
    assert img is not None
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(img, templates)
    layouts = auto_player.detect_meld_pile_layouts(img, templates)
    discards = auto_player.detect_discard_piles(img, templates)
    decision = choose_strategy_discard_state(hand, layouts, discards)
    untrusted = {
        observation["position_key"]
        for observation in hand["observations"]
        if (
            observation.get("ambiguous")
            or observation.get("code") in {None, "?"}
            or float(observation.get("confidence", 0.0))
            < auto_player.MIN_STRATEGY_TILE_CONFIDENCE
        )
    }

    assert auto_player.detect_actions(img).discard_guide
    assert hand["detected_count"] == 15
    assert decision["status"] == "needs_review"
    assert decision["hand_quality"]["unknown_count"] == 3
    assert untrusted == {"top:851:1", "top:931:1", "bottom:891"}

    memory = {}
    for index in range(11):
        observed = auto_player.baseline_opening_guide_pointer_fallback(
            img,
            hand,
            layouts,
            discards,
            decision,
            memory=memory,
            identity=("room137936", 1446),
            frame_token=f"room137936-event1446-{index}",
        )
        assert observed["point"] is None

    recovered = auto_player.baseline_opening_guide_pointer_fallback(
        img,
        hand,
        layouts,
        discards,
        decision,
        memory=memory,
        identity=("room137936", 1446),
        frame_token="room137936-event1446-11",
    )

    proof = recovered["opening_guide_proof"]
    assert recovered["decision_mode"] == "baseline_opening_guide_pointer"
    assert recovered["confidence"] >= 0.75
    assert proof["type"] == "moving_upper_right_guide_pointer"
    assert set(proof["unresolved_position_keys"]) == untrusted
    assert proof["selected_position_key"] not in untrusted
    assert proof["rightmost_top_pointer_ratio"] >= 0.07
    assert proof["rightmost_pointer_ratio"] < 0.07
    assert proof["trusted_position_count"] == 12


def test_room151435_detached_pointer_rejects_slot_left_of_right_guide_zone():
    img, hand, layouts, discards, decision = (
        _room151435_detached_pointer_terminal_state()
    )
    shifted = deepcopy(hand)
    target = next(
        position
        for position in shifted["positions"]["bottom"]
        if position["position_key"] == "bottom:811"
    )
    target["x"] = int(
        auto_player.BASELINE_OPENING_GUIDE_DETACHED_MIN_CENTER_X
        - target["w"] / 2
        - 1
    )
    memory = {}
    for index in range(20):
        rejected = auto_player.baseline_opening_guide_pointer_fallback(
            img,
            shifted,
            layouts,
            discards,
            decision,
            memory=memory,
            identity=("room151435-detached-left", 2715),
            frame_token=f"room151435-detached-left-{index}",
        )

    assert rejected["point"] is None


def test_room151435_dual_trailing_opening_pointer_requires_second_overlap(
    monkeypatch,
):
    img, hand, layouts, discards, decision = (
        _room151435_dual_trailing_opening_pointer_state()
    )
    original = auto_player._bottom_position_pointer_ratio

    def without_second_overlap(frame, position):
        if position.get("position_key") in {"bottom:811", "top:931:1"}:
            return 0.0
        return original(frame, position)

    monkeypatch.setattr(
        auto_player,
        "_bottom_position_pointer_ratio",
        without_second_overlap,
    )
    memory = {}
    for index in range(20):
        rejected = auto_player.baseline_opening_guide_pointer_fallback(
            img,
            hand,
            layouts,
            discards,
            decision,
            memory=memory,
            identity=("room151435", 2715),
            frame_token=f"room151435-no-second-overlap-{index}",
        )

    assert rejected["point"] is None
    assert memory.get("frames", 0) == 0


def test_baseline_opening_three_unknowns_rejects_nontrailing_geometry():
    img, hand, layouts, discards, _decision = (
        _baseline_opening_pointer_state()
    )
    hand["top"][0] = ("?", 0.0)
    hand["codes"] = [
        code for code, _confidence in hand["top"] + hand["bottom"]
    ]
    hand["observations"][0].update({
        "code": "?",
        "confidence": 0.0,
        "ambiguous": True,
    })
    decision = choose_strategy_discard_state(hand, layouts, discards)
    memory = {}
    for index in range(20):
        rejected = auto_player.baseline_opening_guide_pointer_fallback(
            img,
            hand,
            layouts,
            discards,
            decision,
            memory=memory,
            identity=("controller-a", 77),
            frame_token=f"nontrailing-three-{index}",
        )

    assert rejected["point"] is None
    assert memory.get("frames", 0) == 0


def test_baseline_opening_pointer_rejects_without_pointer_pixels():
    img, hand, layouts, discards, decision = (
        _baseline_opening_pointer_state()
    )
    img[:] = 0
    memory = {}

    for _ in range(20):
        rejected = auto_player.baseline_opening_guide_pointer_fallback(
            img,
            hand,
            layouts,
            discards,
            decision,
            memory=memory,
            identity=("controller-a", 77),
        )

    assert rejected["point"] is None
    assert memory.get("frames", 0) == 0


def _post_claim_ambiguous_top_state(*, support_x: int = 580):
    top = [("U3", 0.78), ("?", 0.64), ("L7", 0.98)]
    bottom = [
        ("U3", 0.99),
        ("U5", 0.92),
        ("U6", 0.95),
        ("U7", 0.90),
        ("L8", 0.88),
        ("L9", 0.90),
    ]
    hand = {
        "top": top,
        "bottom": bottom,
        "codes": [code for code, _confidence in top + bottom],
        "detected_count": 9,
        "positions": {
            "top": [
                {"x": 330, "y": 540, "w": 72, "h": 78},
                {
                    "x": 580,
                    "y": 540,
                    "w": 72,
                    "h": 78,
                    "position_key": "top:616:1",
                    "recognition": {
                        "code": "?",
                        "best_code": "L7",
                        "confidence": 0.64,
                        "runner_up_code": "L2",
                        "runner_up_confidence": 0.62,
                        "margin": 0.02,
                        "ambiguous": True,
                    },
                },
                {"x": support_x, "y": 461, "w": 72, "h": 78},
            ],
            "bottom": [
                {"x": 330 + index * 82, "y": 619, "w": 82, "h": 93}
                for index in range(len(bottom))
            ],
        },
    }
    empty_layout = {"columns": [], "column_count": 0}
    pile_layouts = {
        seat: dict(empty_layout) for seat in ("self", "left", "top", "right")
    }
    pile_layouts["self"] = {
        "column_count": 2,
        "columns": [
            {"visible_slots": 3, "type_hint": "kan_or_wei", "slots": []},
            {"visible_slots": 3, "type_hint": "chi", "slots": []},
        ],
    }
    discard_piles = {
        seat: {"tiles": [], "detected_count": 0, "recognized_count": 0}
        for seat in ("self", "left", "top", "right")
    }
    strict = choose_strategy_discard_state(
        hand,
        pile_layouts,
        discard_piles,
    )
    floor = {
        "claim_action": "chi",
        "claim_event_id": 25,
        "discard_event_id": 26,
        "event_gap": 1,
        "meld_tile_floor": 6,
        "group_floor": 2,
    }
    return hand, strict, floor


def test_recent_claim_recovers_one_same_stack_ambiguous_top_duplicate():
    hand, strict, floor = _post_claim_ambiguous_top_state()

    decision = auto_player.baseline_partial_discard_fallback(
        hand,
        strict,
        recent_claim_floor=floor,
    )

    assert strict["status"] == "needs_review"
    assert strict["hand_quality"]["visible_total"] == 15
    assert strict["hand_quality"]["unknown_count"] == 1
    assert decision["status"] == "baseline_fallback"
    assert decision["decision_mode"] == "baseline_partial_observation"
    assert decision["base_decision_mode"] == "strict"
    assert decision["point"] is not None
    assert decision["confidence"] >= 0.75
    assert decision["hand_codes"].count("?") == 0
    assert decision["ambiguity_recovery"] == {
        "kind": "recent_claim_same_stack_top_duplicate",
        "position_key": "top:616:1",
        "inferred_code": "L7",
        "inferred_confidence": 0.64,
        "claim_event_id": 25,
        "discard_event_id": 26,
    }


def test_recent_claim_top_duplicate_recovery_requires_same_stack_support():
    hand, strict, floor = _post_claim_ambiguous_top_state(support_x=500)

    assert auto_player.baseline_partial_discard_fallback(
        hand,
        strict,
        recent_claim_floor=floor,
    ) is strict


def _post_chi_multiset_receipt_fixture():
    fixture_dir = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260805-post-chi-multiset-receipt"
    )
    claim_frame = (
        fixture_dir / "room114015-v1-7-chi-offer-l8-event172.png"
    )
    post_frame = (
        fixture_dir
        / "room114015-v1-7-post-chi-pointer-u4-event174.png"
    )
    claim_img = auto_player.cv2.imread(str(claim_frame))
    post_img = auto_player.cv2.imread(str(post_frame))
    assert claim_img is not None
    assert post_img is not None
    _peng, chi, offered = auto_player.recognize_response_decisions(
        claim_img,
        chi_visible=True,
        peng_visible=False,
    )
    assert chi is not None
    record = {
        "status": "queued",
        "device": "V1-7",
        "action": "chi",
        "code": offered["code"],
        "controller_epoch": "fixture",
        "controller_event_id": 172,
        "executed_at_epoch": auto_player.time.time(),
        "decision": chi,
        "sample_frame": str(claim_frame.resolve()),
    }
    floor = auto_player.BaselineExecutionJournal._claim_floor_from_record(
        record,
    )
    assert floor is not None
    floor.update({"discard_event_id": 174, "event_gap": 2})
    return post_img, post_frame, floor


def test_post_chi_multiset_receipt_recovers_pointer_hidden_u4():
    post_img, post_frame, floor = _post_chi_multiset_receipt_fixture()

    decision = auto_player.choose_strategy_discard(
        post_img,
        recent_claim_floor=floor,
        frame_token=str(post_frame),
    )

    assert decision["status"] == "baseline_fallback"
    assert (
        decision["decision_mode"]
        == "baseline_recent_claim_multiset_receipt"
    )
    assert decision["code"] == "L6"
    assert decision["bottom_index"] == 5
    assert decision["confidence"] >= 0.75
    assert decision["hand_codes"].count("?") == 0
    proof = decision["multiset_receipt_proof"]
    assert proof["inferred_code"] == "U4"
    assert proof["consumed_codes"] == ["U8", "U8"]
    assert proof["planned_discard"] == "L6"
    assert proof["event_gap"] == 2


def test_post_chi_multiset_receipt_rejects_wrong_transaction_or_plan():
    post_img, post_frame, floor = _post_chi_multiset_receipt_fixture()
    wrong_support = deepcopy(floor)
    wrong_support["claim_support_tiles"] = ["U8", "U7"]
    wrong_plan = deepcopy(floor)
    wrong_plan["planned_post_claim_discard"] = "U10"
    wrong_gap = deepcopy(floor)
    wrong_gap["event_gap"] = auto_player.RECENT_CLAIM_MAX_EVENT_GAP + 1
    non_exact_gap = deepcopy(floor)
    non_exact_gap.update({"claim_code": "U8", "event_gap": 3})

    for invalid in (wrong_support, wrong_plan, wrong_gap, non_exact_gap):
        decision = auto_player.choose_strategy_discard(
            post_img,
            recent_claim_floor=invalid,
            frame_token=str(post_frame),
        )
        assert decision["status"] == "needs_review"
        assert decision["point"] is None


def test_post_chi_multiset_ting_mask_requires_three_distinct_frames(
    monkeypatch,
):
    post_img, _post_frame, floor = _post_chi_multiset_receipt_fixture()
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(post_img, templates)
    layouts = auto_player.detect_meld_pile_layouts(post_img, templates)
    discards = auto_player.detect_discard_piles(post_img, templates)
    strict = auto_player.choose_strategy_discard_state(
        hand,
        layouts,
        discards,
    )
    unknown = hand["positions"]["top"][-1]["recognition"]
    unknown.update({
        "best_code": "U5",
        "confidence": 0.61,
        "runner_up_code": "L1",
        "runner_up_confidence": 0.60,
        "margin": 0.01,
        "ambiguous": True,
        "candidates": [
            {"code": "U5", "confidence": 0.61},
            {"code": "L1", "confidence": 0.60},
            {"code": "L8", "confidence": 0.59},
        ],
    })
    weak_masked_match = auto_player.hand_reader.MatchResult(
        code="U4",
        score=0.74,
        runner_up_code="L4",
        runner_up_score=0.69,
        margin=0.05,
        ambiguous=False,
        context="baseline_claim_ting_receipt",
        candidates=(("U4", 0.74), ("L4", 0.69), ("L3", 0.64)),
    )
    monkeypatch.setattr(
        auto_player.hand_reader,
        "rank_glyph",
        lambda *_args, **_kwargs: weak_masked_match,
    )

    first = auto_player.baseline_recent_claim_multiset_receipt_fallback(
        hand,
        layouts,
        discards,
        strict,
        floor,
        img=post_img,
        frame_token="frame-1",
    )
    repeated = auto_player.baseline_recent_claim_multiset_receipt_fallback(
        hand,
        layouts,
        discards,
        strict,
        floor,
        img=post_img,
        frame_token="frame-1",
    )
    second = auto_player.baseline_recent_claim_multiset_receipt_fallback(
        hand,
        layouts,
        discards,
        strict,
        floor,
        img=post_img,
        frame_token="frame-2",
    )
    recovered = auto_player.baseline_recent_claim_multiset_receipt_fallback(
        hand,
        layouts,
        discards,
        strict,
        floor,
        img=post_img,
        frame_token="frame-3",
    )

    assert first["status"] == "needs_review"
    assert repeated["status"] == "needs_review"
    assert second["status"] == "needs_review"
    assert recovered["status"] == "baseline_fallback"
    assert recovered["code"] == "L6"
    proof = recovered["multiset_receipt_proof"]
    assert proof["top_ting_receipt_resolution"] is False
    assert proof["top_ting_temporal_resolution"] is True
    assert proof["top_ting_temporal_frames"] == 3
    assert proof["top_ting_temporal_min_frames"] == 3


def _post_chi_bottom_pointer_receipt_fixture():
    fixture_dir = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260806-post-chi-bottom-pointer-room750919"
    )
    claim_frame = fixture_dir / "room750919-v1-6-chi-offer-l7-event532.png"
    post_frame = (
        fixture_dir
        / "room750919-v1-6-post-chi-pointer-u10-event534.png"
    )
    claim_img = auto_player.cv2.imread(str(claim_frame))
    post_img = auto_player.cv2.imread(str(post_frame))
    assert claim_img is not None
    assert post_img is not None
    _peng, chi, offered = auto_player.recognize_response_decisions(
        claim_img,
        chi_visible=True,
        peng_visible=False,
    )
    assert chi is not None
    assert offered["code"] == "L7"
    record = {
        "status": "queued",
        "device": "V1-6",
        "action": "chi",
        "code": offered["code"],
        "controller_epoch": "fixture-room750919",
        "controller_event_id": 532,
        "executed_at_epoch": auto_player.time.time(),
        "decision": chi,
        "sample_frame": str(claim_frame.resolve()),
    }
    floor = auto_player.BaselineExecutionJournal._claim_floor_from_record(
        record,
    )
    assert floor is not None
    floor.update({"discard_event_id": 534, "event_gap": 2})
    return post_img, post_frame, floor


def test_post_chi_multiset_receipt_recovers_pointer_hidden_bottom_u10():
    post_img, post_frame, floor = _post_chi_bottom_pointer_receipt_fixture()

    decision = auto_player.choose_strategy_discard(
        post_img,
        recent_claim_floor=floor,
        frame_token=str(post_frame),
    )

    assert decision["status"] == "baseline_fallback"
    assert decision["decision_mode"] == (
        "baseline_recent_claim_multiset_receipt"
    )
    assert decision["code"] == "U7"
    assert decision["bottom_index"] == 6
    assert decision["confidence"] >= 0.75
    assert decision["hand_codes"].count("?") == 0
    proof = decision["multiset_receipt_proof"]
    assert proof["unknown_row"] == "bottom"
    assert proof["unknown_index"] == 9
    assert proof["inferred_code"] == "U10"
    assert proof["candidate_confidence"] >= 0.50
    assert proof["candidate_margin"] >= 0.20
    assert proof["pointer_skin_ratio"] >= 0.07
    assert proof["planned_discard"] == "U1"
    assert proof["selected_matches_plan"] is False
    assert proof["strict_strategy_recomputed"] is True
    assert proof["selected_shanten_after"] <= proof["planned_shanten_after"]


def test_post_chi_bottom_pointer_receipt_keeps_candidate_gates():
    post_img, _post_frame, floor = _post_chi_bottom_pointer_receipt_fixture()
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(post_img, templates)
    layouts = auto_player.detect_meld_pile_layouts(post_img, templates)
    discards = auto_player.detect_discard_piles(post_img, templates)
    strict = auto_player.choose_strategy_discard_state(
        hand,
        layouts,
        discards,
    )
    recognition = hand["positions"]["bottom"][-1]["recognition"]
    recognition["confidence"] = 0.49
    recognition["candidates"][0]["confidence"] = 0.49

    decision = auto_player.baseline_recent_claim_multiset_receipt_fallback(
        hand,
        layouts,
        discards,
        strict,
        floor,
        img=post_img,
    )

    assert decision["status"] == "needs_review"
    assert decision["point"] is None


def _post_chi_top_case_receipt_fixture():
    fixture_dir = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260806-post-chi-top-case-room739469"
    )
    claim_frame = fixture_dir / "room739469-v1-6-chi-offer-u4-event287.png"
    post_frame = fixture_dir / "room739469-v1-6-post-chi-top-u9-event289.png"
    claim_img = auto_player.cv2.imread(str(claim_frame))
    post_img = auto_player.cv2.imread(str(post_frame))
    assert claim_img is not None
    assert post_img is not None
    _peng, chi, offered = auto_player.recognize_response_decisions(
        claim_img,
        chi_visible=True,
        peng_visible=False,
    )
    assert chi is not None
    assert offered["code"] == "U4"
    record = {
        "status": "queued",
        "device": "V1-6",
        "action": "chi",
        "code": offered["code"],
        "controller_epoch": "fixture-room739469",
        "controller_event_id": 287,
        "executed_at_epoch": auto_player.time.time(),
        "decision": chi,
        "sample_frame": str(claim_frame.resolve()),
    }
    floor = auto_player.BaselineExecutionJournal._claim_floor_from_record(
        record,
    )
    assert floor is not None
    floor["claim_support_tiles"] = ["U5", "U6"]
    floor.update({"discard_event_id": 289, "event_gap": 2})
    return post_img, post_frame, floor


def test_post_chi_receipt_resolves_near_tied_top_case_candidate():
    post_img, post_frame, floor = _post_chi_top_case_receipt_fixture()

    decision = auto_player.choose_strategy_discard(
        post_img,
        recent_claim_floor=floor,
        frame_token=str(post_frame),
    )

    assert decision["status"] == "baseline_fallback"
    assert decision["decision_mode"] == (
        "baseline_recent_claim_multiset_receipt"
    )
    assert decision["code"] == "U9"
    assert decision["bottom_index"] == 5
    proof = decision["multiset_receipt_proof"]
    assert proof["unknown_row"] == "top"
    assert proof["inferred_code"] == "U9"
    assert proof["visual_best_code"] == "L9"
    assert proof["candidate_rank"] == 2
    assert proof["candidate_confidence"] >= 0.60
    assert proof["candidate_margin"] <= 0.02
    assert proof["top_case_receipt_resolution"] is True


def test_post_chi_top_receipt_allows_safer_recomputed_bottom_action():
    post_img, post_frame, floor = _post_chi_top_case_receipt_fixture()
    floor["planned_post_claim_discard"] = "L1"

    decision = auto_player.choose_strategy_discard(
        post_img,
        recent_claim_floor=floor,
        frame_token=str(post_frame),
    )

    assert decision["status"] == "baseline_fallback"
    assert decision["decision_mode"] == (
        "baseline_recent_claim_multiset_receipt"
    )
    assert decision["code"] == "U9"
    proof = decision["multiset_receipt_proof"]
    assert proof["unknown_row"] == "top"
    assert proof["planned_discard"] == "L1"
    assert proof["selected_matches_plan"] is False
    assert proof["strict_strategy_recomputed"] is True
    assert proof["recomputed_plan_safe"] is True
    assert proof["selected_shanten_after"] <= proof[
        "planned_shanten_after"
    ]


def test_post_chi_top_case_receipt_keeps_identity_gates():
    post_img, _post_frame, floor = _post_chi_top_case_receipt_fixture()
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(post_img, templates)
    layouts = auto_player.detect_meld_pile_layouts(post_img, templates)
    discards = auto_player.detect_discard_piles(post_img, templates)
    strict = auto_player.choose_strategy_discard_state(
        hand,
        layouts,
        discards,
    )

    low_confidence = deepcopy(hand)
    low_recognition = low_confidence["positions"]["top"][3]["recognition"]
    low_recognition["candidates"][1]["confidence"] = 0.59
    wrong_number = deepcopy(hand)
    wrong_recognition = wrong_number["positions"]["top"][3]["recognition"]
    wrong_recognition["best_code"] = "L8"
    wrong_recognition["candidates"][0]["code"] = "L8"

    for invalid_hand in (low_confidence, wrong_number):
        decision = auto_player.baseline_recent_claim_multiset_receipt_fallback(
            invalid_hand,
            layouts,
            discards,
            strict,
            floor,
            img=post_img,
        )
        assert decision["status"] == "needs_review"
        assert decision["point"] is None


def test_room988323_exact_chi_receipt_survives_three_controller_events():
    fixture_dir = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260812-post-chi-top-u9-event-gap-room988323"
    )
    claim_frame = fixture_dir / "room988323-v1-4-chi-l3-event2821.png"
    post_frame = (
        fixture_dir / "room988323-v1-4-post-chi-top-u9-event2824.png"
    )
    claim_img = auto_player.cv2.imread(str(claim_frame))
    post_img = auto_player.cv2.imread(str(post_frame))

    assert claim_img is not None
    assert post_img is not None
    _peng, chi, offered = auto_player.recognize_response_decisions(
        claim_img,
        chi_visible=True,
        peng_visible=False,
    )
    assert chi is not None
    assert offered["code"] == "L3"
    floor = auto_player.BaselineExecutionJournal._claim_floor_from_record({
        "status": "queued",
        "device": "V1-4",
        "action": "chi",
        "code": offered["code"],
        "controller_epoch": "fixture-room988323",
        "controller_event_id": 2821,
        "executed_at_epoch": auto_player.time.time(),
        "decision": chi,
        "sample_frame": str(claim_frame.resolve()),
    })
    assert floor is not None
    assert floor["claim_support_tiles"] == ["L3", "U3"]
    floor.update({"discard_event_id": 2824, "event_gap": 3})

    decision = auto_player.choose_strategy_discard(
        post_img,
        recent_claim_floor=floor,
        frame_token=str(post_frame),
    )

    assert decision["status"] == "baseline_fallback"
    assert decision["decision_mode"] == (
        "baseline_recent_claim_multiset_receipt"
    )
    assert decision["code"] == "L6"
    assert decision["confidence"] >= 0.95
    proof = decision["multiset_receipt_proof"]
    assert proof["event_gap"] == 3
    assert proof["unknown_position_key"] == "top:697:1"
    assert proof["inferred_code"] == "U9"
    assert proof["visual_best_code"] == "L9"
    assert proof["candidate_rank"] == 2
    assert proof["top_case_receipt_resolution"] is True
    assert proof["selected_bottom_index"] == 1
    assert decision["code"] == "L6"
    assert proof["recomputed_plan_safe"] is True

    too_far = auto_player.choose_strategy_discard(
        post_img,
        recent_claim_floor={
            **floor,
            "discard_event_id": 2826,
            "event_gap": auto_player.RECENT_CLAIM_MAX_EVENT_GAP + 1,
        },
        frame_token=str(post_frame),
    )
    assert too_far["status"] == "needs_review"
    assert too_far["point"] is None


def _room204440_post_chi_u9_fixture():
    fixture_dir = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260812-post-chi-top-u9-room204440"
    )
    post_frame = fixture_dir / "room204440-v1-7-discard-event4211.png"
    post_img = auto_player.cv2.imread(str(post_frame))
    assert post_img is not None
    floor = {
        "claim_action": "chi",
        "claim_event_id": 4210,
        "discard_event_id": 4211,
        "event_gap": 1,
        "controller_epoch": "1916-1786467069606283000",
        "prior_meld_tile_count": 3,
        "meld_tile_floor": 6,
        "group_floor": 2,
        "claim_code": "U1",
        "claim_support_tiles": ["L1", "U1"],
        "pre_claim_hand_codes": [
            "L1", "L2", "L2", "L7", "U9", "U1",
            "U2", "U7", "U8", "U9", "U10",
        ],
        "pre_claim_hand_is_exact": True,
        "planned_post_claim_discard": "U9",
        "strict_claim_hand_receipt": {
            "schema": "mayou.strict-claim-hand-receipt.v1",
            "codes": [
                "L1", "L2", "L2", "L7", "U9", "U1",
                "U2", "U7", "U8", "U9", "U10",
            ],
            "sample_sha256": (
                "c1886cf0a9bac5002c51166e33f782214c8b31e8e1b788ad"
                "68ac35510d602694"
            ),
        },
    }
    return post_img, post_frame, floor


def test_room204440_exact_chi_receipt_reaches_strict_u9_discard():
    post_img, post_frame, floor = _room204440_post_chi_u9_fixture()

    decision = auto_player.choose_strategy_discard(
        post_img,
        recent_claim_floor=floor,
        frame_token=str(post_frame),
    )

    assert decision["status"] == "recommendation"
    assert decision["decision_mode"] == "strict"
    assert decision["code"] == "U9"
    assert decision["bottom_index"] == 3
    assert decision["confidence"] >= 0.75
    assert decision["hand_quality"]["visible_total"] == 15
    assert decision["hand_quality"]["unknown_count"] == 0
    assert decision["hand_quality"]["threshold"] == 0.65


def test_room204440_u9_template_does_not_relax_nearby_top_positions():
    post_img, _post_frame, _floor = _room204440_post_chi_u9_fixture()
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(post_img, templates)
    observations = {
        item["position_key"]: item
        for item in hand["observations"]
    }

    assert observations["top:656:1"]["code"] == "U9"
    assert observations["top:493:1"]["code"] == "L7"
    assert observations["top:412:1"]["code"] == "L2"
    assert observations["top:412:2"]["code"] == "L2"


def _post_chi_multi_ting_stack_fixture():
    fixture_dir = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260806-post-chi-multi-top-ting-room979115"
    )
    claim_frame = fixture_dir / "room979115-v1-4-chi-l7-event1197.png"
    post_frame = fixture_dir / (
        "room979115-v1-4-post-chi-multi-top-ting-event1199.png"
    )
    claim_img = auto_player.cv2.imread(str(claim_frame))
    post_img = auto_player.cv2.imread(str(post_frame))
    assert claim_img is not None
    assert post_img is not None
    chi = auto_player.choose_chi_response(claim_img, "L7")
    assert chi is not None
    assert chi["take"] is True
    assert chi["support_tiles"] == ["L2", "L10"]
    record = {
        "status": "queued",
        "device": "V1-4",
        "action": "chi",
        "code": "L7",
        "controller_epoch": "fixture-room979115",
        "controller_event_id": 1197,
        "executed_at_epoch": auto_player.time.time(),
        "decision": chi,
        "sample_frame": str(claim_frame.resolve()),
    }
    floor = auto_player.BaselineExecutionJournal._claim_floor_from_record(
        record,
    )
    assert floor is not None
    assert floor["pre_claim_hand_codes"] == [
        "L2", "U5", "L5", "U6", "U8", "U1", "U2",
        "U3", "U5", "U6", "U7", "U8", "U9", "L10",
    ]
    floor.update({"discard_event_id": 1199, "event_gap": 2})
    return post_img, post_frame, floor


def test_post_chi_receipt_recovers_two_badge_obscured_top_tiles():
    post_img, post_frame, floor = _post_chi_multi_ting_stack_fixture()
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(post_img, templates)

    assert hand["top"] == [
        ("U5", 0.87),
        ("L5", 0.96),
        ("U6", 0.96),
        ("?", 0.62),
    ]

    decision = auto_player.choose_strategy_discard(
        post_img,
        recent_claim_floor=floor,
        frame_token=str(post_frame),
    )

    assert decision["status"] == "baseline_fallback"
    assert decision["decision_mode"] == (
        "baseline_recent_claim_multiset_receipt"
    )
    assert decision["code"] == "U9"
    assert decision["bottom_index"] == 7
    assert decision["confidence"] >= 0.75
    assert decision["hand_codes"].count("?") == 0
    proof = decision["multiset_receipt_proof"]
    assert proof["expected_post_claim_counts"] == {
        "U5": 2,
        "L5": 1,
        "U6": 2,
        "U8": 2,
        "U1": 1,
        "U2": 1,
        "U3": 1,
        "U7": 1,
        "U9": 1,
    }
    assert proof["observed_known_counts"] == {
        "U5": 2,
        "L5": 1,
        "U6": 2,
        "U1": 1,
        "U2": 1,
        "U3": 1,
        "U7": 1,
        "U8": 1,
        "U9": 1,
    }
    assert proof["unknown_position_key"] == "top:779:1"
    assert proof["inferred_code"] == "U8"
    assert proof["top_ting_receipt_resolution"] is True
    assert proof["top_ting_masked_code"] == "U8"
    assert proof["top_ting_masked_confidence"] >= 0.78
    assert proof["top_ting_masked_margin"] >= 0.08
    assert proof["selected_matches_plan"] is False
    assert proof["recomputed_plan_safe"] is True
    assert proof["selected_shanten_after"] <= proof[
        "planned_shanten_after"
    ]
    assert proof["visual_strategy_threshold_unchanged"] == 0.65



def test_post_chi_multi_ting_recovery_keeps_all_joint_gates():
    post_img, _post_frame, floor = _post_chi_multi_ting_stack_fixture()
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(post_img, templates)
    layouts = auto_player.detect_meld_pile_layouts(post_img, templates)
    discards = auto_player.detect_discard_piles(post_img, templates)
    strict = auto_player.choose_strategy_discard_state(
        hand,
        layouts,
        discards,
    )
    assert strict["status"] == "needs_review"
    assert strict["hand_quality"]["unknown_count"] == 1

    no_badges = post_img.copy()
    for position in hand["positions"]["top"]:
        if position["recognition"]["code"] != "?":
            continue
        x, y, width, height = (
            int(position[key]) for key in ("x", "y", "w", "h")
        )
        corner_y = max(1, int(height * 0.45))
        corner_x = int(width * 0.62)
        no_badges[
            y:y + corner_y,
            x + corner_x:x + width,
        ] = 255

    weak_stack = deepcopy(hand)
    weak_stack["bottom"][4] = ("U6", 0.74)
    weak_stack["bottom"][6] = ("U8", 0.74)

    rejected = [
        auto_player.baseline_recent_claim_multi_ting_stack_fallback(
            hand,
            layouts,
            discards,
            strict,
            floor,
            img=no_badges,
        ),
        auto_player.baseline_recent_claim_multi_ting_stack_fallback(
            weak_stack,
            layouts,
            discards,
            strict,
            floor,
            img=post_img,
        ),
        auto_player.baseline_recent_claim_multi_ting_stack_fallback(
            hand,
            layouts,
            discards,
            strict,
            {**floor, "claim_support_tiles": ["U4", "U4"]},
            img=post_img,
        ),
        auto_player.baseline_recent_claim_multi_ting_stack_fallback(
            hand,
            layouts,
            discards,
            strict,
            {**floor, "event_gap": 3},
            img=post_img,
        ),
    ]
    assert all(item["status"] == "needs_review" for item in rejected)
    assert all(item["point"] is None for item in rejected)


def _post_chi_aligned_top_ting_fixture():
    fixture_dir = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260806-post-chi-aligned-top-ting-room979115"
    )
    claim_frame = fixture_dir / "room979115-v1-4-chi-u6-event1240.png"
    post_frame = fixture_dir / (
        "room979115-v1-4-post-chi-aligned-top-ting-event1242.png"
    )
    claim_img = auto_player.cv2.imread(str(claim_frame))
    post_img = auto_player.cv2.imread(str(post_frame))
    assert claim_img is not None
    assert post_img is not None
    chi = auto_player.choose_chi_response(claim_img, "U6")
    assert chi is not None
    assert chi["take"] is True
    assert chi["support_tiles"] == ["L6", "U6"]
    assert chi["post_claim_discard"] == "U7"
    floor = auto_player.BaselineExecutionJournal._claim_floor_from_record({
        "status": "queued",
        "device": "V1-4",
        "action": "chi",
        "code": "U6",
        "controller_epoch": "fixture-room979115-aligned",
        "controller_event_id": 1240,
        "executed_at_epoch": auto_player.time.time(),
        "decision": chi,
        "sample_frame": str(claim_frame.resolve()),
    })
    assert floor is not None
    assert floor["pre_claim_hand_is_exact"] is True
    assert floor["strict_claim_hand_receipt"] is not None
    assert floor["strict_claim_hand_receipt_source"] == (
        "embedded_sample_verified"
    )
    floor.update({"discard_event_id": 1242, "event_gap": 2})
    return post_img, post_frame, floor


def test_post_chi_recovers_badged_top_from_aligned_bottom_duplicate():
    post_img, post_frame, floor = _post_chi_aligned_top_ting_fixture()
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(post_img, templates)

    assert hand["top"] == [
        ("?", 0.61),
        ("U10", 0.78),
        ("L10", 0.99),
    ]
    decision = auto_player.choose_strategy_discard(
        post_img,
        recent_claim_floor=floor,
        frame_token=str(post_frame),
    )

    assert decision["status"] == "baseline_fallback"
    assert decision["decision_mode"] == (
        "baseline_recent_claim_tenpai_aligned_stack"
    )
    assert decision["code"] == "U7"
    assert decision["bottom_index"] == 3
    assert decision["confidence"] >= 0.75
    assert decision["hand_codes"].count("?") == 0
    assert decision["hand_quality"][
        "tenpai_aligned_stack_confirmed"
    ] is True

    proof = decision["ambiguity_recovery"]
    assert proof["kind"] == (
        "recent_claim_tenpai_aligned_bottom_duplicate"
    )
    assert proof["inferred_code"] == "U9"
    assert proof["candidate_rank"] == 2
    assert proof["candidate_confidence"] >= 0.60
    assert proof["tenpai_badge_ratio"] >= 0.30
    assert proof["aligned_bottom_support"]["bottom_index"] == 4
    assert proof["aligned_bottom_support"]["confidence"] >= 0.75
    assert proof["pre_claim_expected_closed_lower_bound"] == 8
    assert proof["observed_closed_count"] == 9
    assert proof["lower_bound_gap"] == 1
    assert proof["claim_group_visible"] is True
    assert proof["planned_discard"] == "U7"
    assert proof["selected_matches_plan"] is True
    assert proof["visual_strategy_threshold_unchanged"] == 0.65


def test_post_chi_aligned_top_ting_recovery_keeps_joint_gates():
    post_img, _post_frame, floor = _post_chi_aligned_top_ting_fixture()
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(post_img, templates)
    layouts = auto_player.detect_meld_pile_layouts(post_img, templates)
    discards = auto_player.detect_discard_piles(post_img, templates)
    strict = auto_player.choose_strategy_discard_state(
        hand,
        layouts,
        discards,
    )
    assert strict["status"] == "needs_review"
    assert strict["hand_quality"]["unknown_count"] == 1

    unknown_position = hand["positions"]["top"][0]
    no_badge = post_img.copy()
    x, y, width, height = (
        int(unknown_position[key]) for key in ("x", "y", "w", "h")
    )
    no_badge[
        y:y + max(1, int(height * 0.45)),
        x + int(width * 0.62):x + width,
    ] = 255

    weak_stack = deepcopy(hand)
    weak_stack["bottom"][4] = ("U9", 0.74)
    third_rank = deepcopy(hand)
    candidates = third_rank["positions"]["top"][0][
        "recognition"
    ]["candidates"]
    candidates[1], candidates[2] = candidates[2], candidates[1]

    rejected = [
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            hand,
            strict,
            floor,
            img=no_badge,
        ),
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            weak_stack,
            strict,
            floor,
            img=post_img,
        ),
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            third_rank,
            strict,
            floor,
            img=post_img,
        ),
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            hand,
            strict,
            {**floor, "planned_post_claim_discard": "U10"},
            img=post_img,
        ),
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            hand,
            strict,
            {**floor, "event_gap": 3},
            img=post_img,
        ),
    ]
    assert rejected == [None, None, None, None, None]


def _post_chi_exact_aligned_top_ting_fixture():
    fixture_dir = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260807-post-chi-exact-top-ting-room218221"
    )
    claim_frame = fixture_dir / "room218221-v1-6-chi-u10-event1752.png"
    post_frame = fixture_dir / (
        "room218221-v1-6-post-chi-exact-top-ting-event1754.png"
    )
    claim_img = auto_player.cv2.imread(str(claim_frame))
    post_img = auto_player.cv2.imread(str(post_frame))
    assert claim_img is not None
    assert post_img is not None
    chi = auto_player.choose_chi_response(claim_img, "U10")
    assert chi is not None
    assert chi["take"] is True
    assert chi["support_tiles"] == ["L10", "U10"]
    assert chi["post_claim_discard"] == "U7"
    floor = auto_player.BaselineExecutionJournal._claim_floor_from_record({
        "status": "queued",
        "device": "V1-6",
        "action": "chi",
        "code": "U10",
        "controller_epoch": "fixture-room218221-exact",
        "controller_event_id": 1752,
        "executed_at_epoch": auto_player.time.time(),
        "decision": chi,
        "sample_frame": str(claim_frame.resolve()),
    })
    assert floor is not None
    assert floor["pre_claim_hand_is_exact"] is True
    assert floor["strict_claim_hand_receipt_source"] == (
        "embedded_sample_verified"
    )
    receipt = floor["strict_claim_hand_receipt"]
    assert receipt is not None
    assert receipt["codes"] == chi["trusted_hand_codes"]
    assert receipt["sample_frame"] == str(claim_frame.resolve())
    floor.update({"discard_event_id": 1754, "event_gap": 2})
    return post_img, post_frame, floor


def test_post_chi_exact_receipt_recovers_aligned_badged_top_tile():
    post_img, post_frame, floor = _post_chi_exact_aligned_top_ting_fixture()
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(post_img, templates)

    assert hand["top"] == [
        ("L4", 0.88),
        ("L4", 0.9),
        ("L5", 0.99),
        ("L5", 0.96),
        ("L7", 0.99),
        ("?", 0.61),
    ]
    assert hand["bottom"] == [
        ("U4", 0.98),
        ("U5", 1.0),
        ("L6", 0.97),
        ("U7", 0.74),
        ("L8", 0.99),
        ("U9", 0.84),
    ]
    decision = auto_player.choose_strategy_discard(
        post_img,
        recent_claim_floor=floor,
        frame_token=str(post_frame),
    )

    assert decision["status"] == "baseline_fallback"
    assert decision["decision_mode"] == (
        "baseline_recent_claim_tenpai_aligned_stack"
    )
    assert decision["code"] == "U7"
    assert decision["bottom_index"] == 3
    assert decision["confidence"] == 0.74
    assert decision["hand_codes"].count("?") == 0

    proof = decision["ambiguity_recovery"]
    assert proof["inferred_code"] == "U9"
    assert proof["candidate_rank"] == 1
    assert proof["candidate_confidence"] >= 0.60
    assert proof["tenpai_badge_ratio"] >= 0.30
    assert proof["aligned_bottom_support"]["bottom_index"] == 5
    assert proof["aligned_bottom_support"]["confidence"] >= 0.75
    assert proof["pre_claim_expected_closed_lower_bound"] == 12
    assert proof["observed_closed_count"] == 12
    assert proof["lower_bound_gap"] == 0
    assert proof["receipt_mode"] == "exact_multiset"
    assert proof["pre_claim_hand_is_exact"] is True
    assert proof["receipt_multiset_exact"] is True
    assert proof["strict_claim_receipt_sha256"] == (
        "b6a2dab1901bd8e06780c1ccffaa6926b0e7f984f1a61415a9e642e163d46c78"
    )
    assert proof["planned_discard_pre_claim_confidence"] == 0.92
    assert proof["selected_current_confidence"] == 0.74
    assert proof["claim_group_visible"] is True
    assert proof["planned_discard"] == "U7"
    assert proof["selected_matches_plan"] is True
    assert proof["visual_strategy_threshold_unchanged"] == 0.65


def test_post_chi_exact_receipt_recovery_keeps_all_joint_gates():
    post_img, _post_frame, floor = _post_chi_exact_aligned_top_ting_fixture()
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(post_img, templates)
    layouts = auto_player.detect_meld_pile_layouts(post_img, templates)
    discards = auto_player.detect_discard_piles(post_img, templates)
    strict = auto_player.choose_strategy_discard_state(
        hand,
        layouts,
        discards,
    )
    assert strict["status"] == "needs_review"
    assert strict["hand_quality"]["unknown_count"] == 1

    unknown_position = hand["positions"]["top"][-1]
    no_badge = post_img.copy()
    x, y, width, height = (
        int(unknown_position[key]) for key in ("x", "y", "w", "h")
    )
    no_badge[
        y:y + max(1, int(height * 0.45)),
        x + int(width * 0.62):x + width,
    ] = 255

    weak_stack = deepcopy(hand)
    weak_stack["bottom"][5] = ("U9", 0.74)
    weak_selected = deepcopy(hand)
    weak_selected["bottom"][3] = ("U7", 0.64)
    bad_receipt = deepcopy(floor)
    bad_receipt["strict_claim_hand_receipt"]["sample_sha256"] = "not-a-sha"
    altered_pre_claim = deepcopy(floor)
    altered_pre_claim["pre_claim_hand_codes"][0] = "L3"
    altered_receipt = deepcopy(floor)
    altered_receipt["strict_claim_hand_receipt"]["codes"][0] = "L3"

    rejected = [
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            hand,
            strict,
            {**floor, "pre_claim_hand_is_exact": False},
            img=post_img,
        ),
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            hand,
            strict,
            {**floor, "strict_claim_hand_receipt": None},
            img=post_img,
        ),
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            hand,
            strict,
            bad_receipt,
            img=post_img,
        ),
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            hand,
            strict,
            altered_pre_claim,
            img=post_img,
        ),
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            hand,
            strict,
            altered_receipt,
            img=post_img,
        ),
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            hand,
            strict,
            {**floor, "claim_support_tiles": ["L3", "U10"]},
            img=post_img,
        ),
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            hand,
            strict,
            floor,
            img=no_badge,
        ),
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            weak_stack,
            strict,
            floor,
            img=post_img,
        ),
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            hand,
            strict,
            {**floor, "planned_post_claim_discard": "U9"},
            img=post_img,
        ),
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            hand,
            strict,
            {**floor, "event_gap": 3},
            img=post_img,
        ),
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            weak_selected,
            strict,
            floor,
            img=post_img,
        ),
    ]
    assert rejected == [None] * len(rejected)


def _post_chi_guide_occluded_top_ting_fixture():
    fixture_dir = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260807-post-chi-guide-occluded-ting-room920597"
    )
    claim_frame = fixture_dir / "room920597-v1-4-chi-l1-event2110.png"
    post_frame = fixture_dir / (
        "room920597-v1-4-post-chi-guide-top-ting-event2112.png"
    )
    claim_img = auto_player.cv2.imread(str(claim_frame))
    post_img = auto_player.cv2.imread(str(post_frame))
    assert claim_img is not None
    assert post_img is not None
    chi = auto_player.choose_chi_response(claim_img, "L1")
    assert chi is not None
    assert chi["take"] is True
    assert chi["support_tiles"] == ["L1", "U1"]
    assert chi["post_claim_discard"] == "U4"
    floor = auto_player.BaselineExecutionJournal._claim_floor_from_record({
        "status": "queued",
        "device": "V1-4",
        "action": "chi",
        "code": "L1",
        "controller_epoch": "fixture-room920597-guide",
        "controller_event_id": 2110,
        "executed_at_epoch": auto_player.time.time(),
        "decision": chi,
        "sample_frame": str(claim_frame.resolve()),
    })
    assert floor is not None
    assert floor["pre_claim_hand_is_exact"] is True
    assert floor["strict_claim_hand_receipt"] is not None
    assert floor["strict_claim_hand_receipt"]["sample_sha256"] == (
        "048d88304a1bb88294a72c4c22bc4289707b22bcfc811e67a9e6d1db8500ca76"
    )
    floor.update({"discard_event_id": 2112, "event_gap": 2})
    return post_img, post_frame, floor


def test_post_chi_exact_receipt_recovers_guide_occluded_ting_hand():
    post_img, post_frame, floor = _post_chi_guide_occluded_top_ting_fixture()
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(post_img, templates)

    assert hand["top"] == [
        ("U2", 0.95),
        ("L2", 0.94),
        ("?", 0.68),
        ("U6", 0.95),
    ]
    assert hand["bottom"] == [
        ("U2", 0.96),
        ("U4", 0.83),
        ("U5", 0.95),
        ("U6", 0.86),
        ("U7", 0.8),
        ("U8", 0.95),
        ("U9", 1.0),
        ("U10", 0.77),
    ]
    decision = auto_player.choose_strategy_discard(
        post_img,
        recent_claim_floor=floor,
        frame_token=str(post_frame),
    )

    assert decision["status"] == "baseline_fallback"
    assert decision["decision_mode"] == (
        "baseline_recent_claim_multiset_receipt"
    )
    assert decision["code"] == "U6"
    assert decision["bottom_index"] == 3
    assert decision["confidence"] == 0.86
    assert decision["hand_codes"].count("?") == 0
    assert decision["hand_quality"]["ambiguous_quad_count"] == 1
    assert decision["hand_quality"][
        "duplicate_supported_low_confidence_count"
    ] == 0

    proof = decision["multiset_receipt_proof"]
    assert proof["inferred_code"] == "U4"
    assert proof["candidate_rank"] == 1
    assert proof["candidate_confidence"] == 0.6765
    assert proof["top_ting_badge_ratio"] >= 0.38
    assert proof["unknown_position_key"] == "top:371:1"
    assert proof["planned_discard"] == "U4"
    assert proof["selected_matches_plan"] is False
    assert proof["recomputed_plan_safe"] is True
    assert proof["visual_strategy_threshold_unchanged"] == 0.65


def test_post_chi_guide_occluded_ting_recovery_keeps_joint_gates():
    post_img, _post_frame, floor = _post_chi_guide_occluded_top_ting_fixture()
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(post_img, templates)
    layouts = auto_player.detect_meld_pile_layouts(post_img, templates)
    discards = auto_player.detect_discard_piles(post_img, templates)
    strict = auto_player.choose_strategy_discard_state(
        hand,
        layouts,
        discards,
    )
    assert strict["status"] == "needs_review"
    assert strict["hand_quality"]["unknown_count"] == 1

    unknown_position = hand["positions"]["top"][2]
    no_badge = post_img.copy()
    x, y, width, height = (
        int(unknown_position[key]) for key in ("x", "y", "w", "h")
    )
    no_badge[
        y:y + max(1, int(height * 0.45)),
        x + int(width * 0.62):x + width,
    ] = 255
    no_identity_pending = deepcopy(strict)
    no_identity_pending["meld_pile_layouts"]["self"][
        "tile_identity_pending"
    ] = False
    wrong_column_shape = deepcopy(strict)
    wrong_column_shape["meld_pile_layouts"]["self"]["columns"][0][
        "visible_slots"
    ] = 3
    proven_quad = deepcopy(strict)
    proven_quad["hand_quality"]["proven_visible_quad_count"] = 1
    bad_receipt = deepcopy(floor)
    bad_receipt["strict_claim_hand_receipt"]["sample_sha256"] = "not-a-sha"
    weak_selected = deepcopy(hand)
    weak_selected["bottom"][3] = ("U6", 0.74)

    rejected = [
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            hand, strict, {**floor, "pre_claim_hand_is_exact": False},
            img=post_img,
        ),
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            hand, strict, bad_receipt, img=post_img,
        ),
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            hand, no_identity_pending, floor, img=post_img,
        ),
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            hand, wrong_column_shape, floor, img=post_img,
        ),
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            hand, proven_quad, floor, img=post_img,
        ),
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            hand, strict, {**floor, "prior_meld_tile_count": 3},
            img=post_img,
        ),
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            hand, strict, {**floor, "event_gap": 3}, img=post_img,
        ),
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            hand, strict, floor, img=no_badge,
        ),
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            weak_selected, strict, floor, img=post_img,
        ),
    ]
    assert rejected == [None] * len(rejected)


def _post_chi_choice_top_ting_fixture():
    fixture_dir = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260807-post-chi-choice-top-ting-room652922"
    )
    claim_frame = fixture_dir / "room652922-v1-4-chi-l4-event2424.png"
    post_frame = fixture_dir / (
        "room652922-v1-4-post-chi-choice-top-ting-event2427.png"
    )
    claim_img = auto_player.cv2.imread(str(claim_frame))
    post_img = auto_player.cv2.imread(str(post_frame))
    assert claim_img is not None
    assert post_img is not None
    chi = auto_player.choose_chi_response(claim_img, "L4")
    assert chi is not None
    assert chi["take"] is True
    assert chi["support_tiles"] == ["L3", "L5"]
    assert chi["post_claim_discard"] == "U9"
    floor = auto_player.BaselineExecutionJournal._claim_floor_from_record({
        "status": "queued",
        "device": "V1-4",
        "action": "chi",
        "code": "L4",
        "controller_epoch": "fixture-room652922-choice",
        "controller_event_id": 2424,
        "executed_at_epoch": auto_player.time.time(),
        "decision": chi,
        "sample_frame": str(claim_frame.resolve()),
    })
    assert floor is not None
    assert floor["pre_claim_hand_is_exact"] is True
    assert floor["strict_claim_hand_receipt"] is not None
    assert floor["strict_claim_hand_receipt"]["sample_sha256"] == (
        "37ee337fcdde34aeaca45a11550146d4a8fd3a9a22cf348616e7448a6afbef2b"
    )
    floor.update({
        "selected_choice_event_id": 2425,
        "selected_choice_index": 1,
        "discard_event_id": 2427,
        "event_gap": 3,
    })
    return post_img, post_frame, floor


def test_post_chi_choice_chain_recovers_badged_top_tile():
    post_img, post_frame, floor = _post_chi_choice_top_ting_fixture()
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(post_img, templates)

    assert hand["top"] == [
        ("L7", 0.79),
        ("L7", 0.78),
        ("L8", 0.94),
        ("?", 0.61),
    ]
    assert hand["bottom"] == [
        ("L1", 1.0),
        ("L2", 0.98),
        ("L3", 0.88),
        ("L6", 0.97),
        ("U7", 0.93),
        ("U8", 1.0),
        ("U9", 0.83),
        ("U10", 0.78),
    ]
    decision = auto_player.choose_strategy_discard(
        post_img,
        recent_claim_floor=floor,
        frame_token=str(post_frame),
    )

    assert decision["status"] == "baseline_fallback"
    assert decision["decision_mode"] == (
        "baseline_recent_claim_tenpai_aligned_stack"
    )
    assert decision["code"] == "U9"
    assert decision["bottom_index"] == 6
    assert decision["confidence"] == 0.83
    assert decision["hand_codes"].count("?") == 0

    proof = decision["ambiguity_recovery"]
    assert proof["inferred_code"] == "U9"
    assert proof["candidate_rank"] == 1
    assert proof["candidate_confidence"] >= 0.60
    assert proof["tenpai_badge_ratio"] >= 0.36
    assert proof["aligned_bottom_support"]["bottom_index"] == 6
    assert proof["aligned_bottom_support"]["confidence"] >= 0.83
    assert proof["planned_discard"] == "U9"
    assert proof["selected_matches_plan"] is True
    assert proof["strict_claim_receipt_sha256"] is None
    event_chain = proof["claim_choice_event_chain"]
    assert event_chain == {
        "mode": "verified_chi_choice",
        "claim_event_id": 2424,
        "choice_event_id": 2425,
        "discard_event_id": 2427,
        "selected_choice_index": 1,
        "claim_to_choice_event_gap": 1,
        "choice_to_discard_event_gap": 2,
        "claim_to_discard_event_gap": 3,
    }
    assert proof["visual_strategy_threshold_unchanged"] == 0.65


def test_post_chi_choice_exact_receipt_recovers_badge_removed_candidate():
    post_img, _post_frame, floor = _post_chi_choice_top_ting_fixture()
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(post_img, templates)
    layouts = auto_player.detect_meld_pile_layouts(post_img, templates)
    discards = auto_player.detect_discard_piles(post_img, templates)

    masked = deepcopy(hand)
    masked["top"][-1] = ("?", 0.61)
    recognition = masked["positions"]["top"][-1]["recognition"]
    recognition.update({
        "code": "?",
        "best_code": "L1",
        "confidence": 0.6108,
        "runner_up_code": "U5",
        "runner_up_confidence": 0.6091,
        "margin": 0.0017,
        "ambiguous": True,
        "candidates": [
            {"code": "L1", "confidence": 0.6108},
            {"code": "U5", "confidence": 0.6091},
            {"code": "L8", "confidence": 0.6042},
        ],
    })
    exact_pre_claim = [
        "L7", "L7", "L8", "U9",
        "L1", "L2", "L3", "L6", "U7", "U8", "U9", "U10",
        *floor["claim_support_tiles"],
    ]
    floor = deepcopy(floor)
    floor["pre_claim_hand_codes"] = exact_pre_claim
    floor["strict_claim_hand_receipt"]["codes"] = exact_pre_claim
    strict = auto_player.choose_strategy_discard_state(
        masked,
        layouts,
        discards,
    )
    assert strict["status"] == "needs_review"
    assert strict["hand_quality"]["unknown_count"] == 1

    recovered = auto_player.baseline_recent_claim_top_duplicate_fallback(
        masked,
        strict,
        floor,
        img=post_img,
    )

    assert recovered is not None
    assert recovered["status"] == "baseline_fallback"
    assert recovered["decision_mode"] == (
        "baseline_recent_claim_tenpai_aligned_stack"
    )
    assert recovered["code"] == "U9"
    assert recovered["point"] == (779, 665)
    proof = recovered["ambiguity_recovery"]
    assert proof["inferred_code"] == "U9"
    assert proof["candidate_rank"] is None
    assert proof["receipt_multiset_exact"] is True
    assert proof["claim_group_visible"] is True
    assert proof["selected_matches_plan"] is True
    assert proof["chi_choice_exact_receipt_aligned_identity"] is True
    assert proof["aligned_identity_source"] == (
        "strict_chi_receipt_multiset_and_bottom_duplicate"
    )

    invalid_receipt = deepcopy(floor)
    invalid_receipt["strict_claim_hand_receipt"][
        "sample_sha256"
    ] = "not-a-sha"
    weak_bottom = deepcopy(masked)
    weak_bottom["bottom"][6] = ("U9", 0.74)
    third_rank = deepcopy(masked)
    third_rank["positions"]["top"][-1]["recognition"][
        "candidates"
    ][2] = {"code": "U9", "confidence": 0.6042}

    rejected = [
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            masked, strict, invalid_receipt, img=post_img,
        ),
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            masked,
            strict,
            {**floor, "planned_post_claim_discard": "U10"},
            img=post_img,
        ),
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            weak_bottom, strict, floor, img=post_img,
        ),
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            third_rank, strict, floor, img=post_img,
        ),
    ]
    assert rejected == [None, None, None, None]


def test_post_chi_choice_ting_recovery_requires_verified_event_chain():
    post_img, _post_frame, floor = _post_chi_choice_top_ting_fixture()
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(post_img, templates)
    layouts = auto_player.detect_meld_pile_layouts(post_img, templates)
    discards = auto_player.detect_discard_piles(post_img, templates)
    strict = auto_player.choose_strategy_discard_state(
        hand,
        layouts,
        discards,
    )
    assert strict["status"] == "needs_review"
    assert strict["hand_quality"]["unknown_count"] == 1

    missing_choice = deepcopy(floor)
    missing_choice.pop("selected_choice_event_id")
    invalid_choice_index = {**floor, "selected_choice_index": 3}
    choice_before_claim = {**floor, "selected_choice_event_id": 2423}
    choice_too_far_from_discard = {
        **floor,
        "discard_event_id": 2428,
        "event_gap": 4,
    }
    mismatched_total_gap = {**floor, "event_gap": 4}
    wrong_claim_action = {**floor, "claim_action": "peng"}
    invalid_receipt = deepcopy(floor)
    invalid_receipt["strict_claim_hand_receipt"][
        "sample_sha256"
    ] = "not-a-sha"

    rejected = [
        auto_player.baseline_recent_claim_top_duplicate_fallback(
            hand, strict, candidate, img=post_img,
        )
        for candidate in (
            missing_choice,
            invalid_choice_index,
            choice_before_claim,
            choice_too_far_from_discard,
            mismatched_total_gap,
            wrong_claim_action,
            invalid_receipt,
        )
    ]
    assert rejected == [None] * len(rejected)


def test_post_chi_choice_exact_receipt_accepts_support_only_claim_column(
    monkeypatch,
):
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    hand = {
        "top": [("U3", 0.79), ("L3", 0.98), ("?", 0.68)],
        "bottom": [("U3", 0.99), ("U4", 0.85), ("U6", 0.86)],
        "positions": {
            "top": [
                {"x": 457, "y": 540, "w": 72, "h": 78, "level": 1},
                {"x": 457, "y": 461, "w": 72, "h": 78, "level": 2},
                {
                    "x": 539,
                    "y": 540,
                    "w": 72,
                    "h": 78,
                    "level": 1,
                    "position_key": "top:575:1",
                    "recognition": {
                        "best_code": "U4",
                        "confidence": 0.6807,
                        "margin": 0.0137,
                        "ambiguous": True,
                        "candidates": [
                            {"code": "U4", "confidence": 0.6807},
                            {"code": "U6", "confidence": 0.6670},
                        ],
                    },
                },
            ],
            "bottom": [
                {"x": 453, "y": 619, "w": 81, "h": 93},
                {
                    "x": 534,
                    "y": 619,
                    "w": 82,
                    "h": 93,
                    "position_key": "bottom:534",
                },
                {"x": 616, "y": 619, "w": 81, "h": 93},
            ],
        },
    }
    support_tiles = [
        {"code": "L5", "confidence": 0.97},
        {"code": "L6", "confidence": 0.95},
    ]
    claim_column = {
        "visible_slots": 3,
        "face_count": 3,
        "back_count": 0,
        "type_hint": "exposed_group_unknown",
        "visible_tiles": support_tiles,
        "identity_candidates": [
            {"code": "L8", "confidence": 0.71, "ambiguous": True},
            {"code": "L5", "confidence": 0.97, "ambiguous": False},
            {"code": "L6", "confidence": 0.95, "ambiguous": False},
        ],
    }
    self_layout = {
        "column_count": 3,
        "columns": [
            {
                "visible_slots": 3,
                "face_count": 1,
                "back_count": 2,
                "type_hint": "kan_or_wei",
            },
            {
                "visible_slots": 3,
                "face_count": 1,
                "back_count": 2,
                "type_hint": "kan_or_wei",
            },
            claim_column,
        ],
    }
    decision = {
        "status": "needs_review",
        "point": None,
        "hand_quality": {
            "visible_total": 15,
            "closed_tile_count": 6,
            "meld_tile_count": 9,
            "unknown_count": 1,
            "reasons": ["1 hand tile(s) are unknown"],
            "proven_visible_quad_count": 0,
            "inferred_occluded_quad_count": 0,
        },
        "meld_pile_layouts": {"self": self_layout},
        "discard_piles": {},
    }
    pre_claim_codes = [
        "U3", "L3", "U4", "L6", "U3", "U4", "L5", "U6",
    ]
    floor = {
        "claim_action": "chi",
        "claim_event_id": 139,
        "discard_event_id": 142,
        "event_gap": 3,
        "selected_choice_event_id": 140,
        "selected_choice_index": 0,
        "claim_code": "L4",
        "claim_support_tiles": ["L5", "L6"],
        "pre_claim_hand_codes": pre_claim_codes,
        "pre_claim_hand_is_exact": True,
        "strict_claim_hand_receipt": {
            "schema": "mayou.strict-claim-hand-receipt.v1",
            "codes": pre_claim_codes,
            "sample_sha256": "a" * 64,
            "rows": {
                "top": [],
                "bottom": [
                    {"code": code, "confidence": 0.95}
                    for code in pre_claim_codes
                ],
            },
        },
        "planned_post_claim_discard": "U6",
        "meld_tile_floor": 9,
        "group_floor": 3,
    }

    monkeypatch.setattr(
        auto_player.hand_reader,
        "_tenpai_badge_ratio",
        lambda _cell: 0.38,
    )
    monkeypatch.setattr(
        auto_player,
        "choose_strategy_discard_state",
        lambda *_args, **_kwargs: {
            "status": "recommendation",
            "decision_mode": "strict",
            "code": "U6",
            "confidence": 0.86,
            "point": (656, 665),
            "bottom_index": 2,
            "hand_quality": {"strategy_ready": True},
        },
    )

    recovered = auto_player.baseline_recent_claim_top_duplicate_fallback(
        hand,
        decision,
        floor,
        img=img,
    )
    assert recovered["code"] == "U6"
    assert recovered["ambiguity_recovery"][
        "chi_choice_support_only_group_confirmed"
    ] is True

    wrong_support = deepcopy(decision)
    wrong_support["meld_pile_layouts"]["self"]["columns"][2][
        "visible_tiles"
    ][1]["code"] = "L7"
    assert auto_player.baseline_recent_claim_top_duplicate_fallback(
        hand,
        wrong_support,
        floor,
        img=img,
    ) is None


def test_post_peng_receipt_recovers_badge_obscured_exact_identity():
    fixture_dir = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260806-post-peng-top-ting-room971921"
    )
    claim_frame = fixture_dir / "room971921-v1-7-peng-u4-event422.png"
    post_frame = (
        fixture_dir / "room971921-v1-7-post-peng-top-ting-u8-event424.png"
    )
    claim_img = auto_player.cv2.imread(str(claim_frame))
    post_img = auto_player.cv2.imread(str(post_frame))
    assert claim_img is not None
    assert post_img is not None
    peng, _chi, offered = auto_player.recognize_response_decisions(
        claim_img,
        chi_visible=False,
        peng_visible=True,
    )
    assert peng is not None
    assert offered["code"] == "U4"
    floor = auto_player.BaselineExecutionJournal._claim_floor_from_record({
        "status": "queued",
        "device": "V1-7",
        "action": "peng",
        "code": offered["code"],
        "controller_epoch": "fixture-room971921",
        "controller_event_id": 422,
        "executed_at_epoch": auto_player.time.time(),
        "decision": peng,
        "sample_frame": str(claim_frame.resolve()),
    })
    assert floor is not None
    assert floor["claim_support_tiles"] == ["U4", "U4"]
    floor.update({"discard_event_id": 424, "event_gap": 2})

    decision = auto_player.choose_strategy_discard(
        post_img,
        recent_claim_floor=floor,
        frame_token=str(post_frame),
    )

    assert decision["status"] == "baseline_fallback"
    assert decision["decision_mode"] == (
        "baseline_recent_claim_multiset_receipt"
    )
    assert decision["code"] == "U6"
    assert decision["confidence"] >= 0.75
    assert decision["hand_quality"]["unknown_count"] == 0
    assert decision["hand_quality"]["visible_total"] == 15
    proof = decision["multiset_receipt_proof"]
    assert proof["inferred_code"] == "U8"
    assert proof["visual_best_code"] == "U5"
    assert proof["top_ting_receipt_resolution"] is True
    assert proof["top_ting_badge_ratio"] >= 0.30
    assert proof["top_ting_masked_code"] == "U8"
    assert proof["top_ting_masked_confidence"] >= 0.78
    assert proof["top_ting_masked_margin"] >= 0.08
    assert proof["selected_matches_plan"] is True

    for unsafe_floor in (
        {**floor, "claim_support_tiles": ["L4", "L4"]},
        {**floor, "planned_post_claim_discard": "L6"},
    ):
        rejected = auto_player.choose_strategy_discard(
            post_img,
            recent_claim_floor=unsafe_floor,
            frame_token=str(post_frame),
        )
        assert rejected["status"] == "needs_review"
        assert rejected["point"] is None


def _post_peng_low_confidence_selected_receipt_fixture():
    fixture_dir = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260812-post-peng-receipt-room361852"
    )
    frame = fixture_dir / "room361852-v1-7-post-peng-l3-event152.png"
    img = auto_player.cv2.imread(str(frame))
    assert img is not None
    record = {
        "status": "queued",
        "device": "V1-7",
        "action": "peng",
        "code": "L1",
        "controller_epoch": "1916-1786467069606283000",
        "controller_event_id": 150,
        "executed_at_epoch": auto_player.time.time(),
        "decision": {
            "post_claim_discard": "L3",
            "trusted_hand_codes": [
                "L1", "U3", "U4", "L4", "L7", "L7", "L1",
                "U2", "L3", "U4", "U7", "L8", "L9", "L10",
            ],
            "hand_quality": {
                "strategy_ready": True,
                "closed_tile_count": 14,
                "meld_tile_count": 0,
                "unknown_count": 0,
                "count_is_lower_bound": False,
            },
        },
    }
    floor = auto_player.BaselineExecutionJournal._claim_floor_from_record(
        record,
    )
    assert floor is not None
    floor.update({"discard_event_id": 152, "event_gap": 2})
    return img, frame, floor


def test_post_peng_receipt_recovers_unambiguous_low_confidence_planned_tile():
    img, frame, floor = _post_peng_low_confidence_selected_receipt_fixture()

    decision = auto_player.choose_strategy_discard(
        img,
        recent_claim_floor=floor,
        frame_token=str(frame),
    )

    assert decision["status"] == "baseline_fallback"
    assert decision["decision_mode"] == (
        "baseline_recent_claim_multiset_receipt"
    )
    assert decision["code"] == "L3"
    assert decision["bottom_index"] == 1
    assert decision["confidence"] == 0.65
    proof = decision["multiset_receipt_proof"]
    assert proof["inferred_code"] == "U4"
    assert proof["selected_matches_plan"] is True
    assert proof["selected_receipt_safe"] is True
    assert proof["selected_receipt_evidence"]["position_key"] == (
        "bottom:371"
    )
    assert proof["selected_receipt_evidence"]["margin"] >= 0.30
    assert proof["visual_strategy_threshold_unchanged"] == 0.65


def _post_peng_top_pointer_room377694_fixture():
    fixture_dir = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260812-post-peng-top-pointer-u8-room377694"
    )
    pre_frame = (
        fixture_dir / "room377694-v1-7-pre-peng-l9-event1481.png"
    )
    post_frame = (
        fixture_dir
        / "room377694-v1-7-post-peng-pointer-u8-event1483.png"
    )
    img = auto_player.cv2.imread(str(post_frame))
    assert img is not None
    record = {
        "status": "queued",
        "device": "V1-7",
        "action": "peng",
        "code": "L9",
        "controller_epoch": "1916-1786467069606283000",
        "controller_event_id": 1481,
        "executed_at_epoch": auto_player.time.time(),
        "sample_frame": str(pre_frame),
        "decision": {
            "post_claim_discard": "L1",
            "trusted_hand_codes": [
                "L4", "L6", "L8", "U8", "L9", "L1", "U2",
                "L4", "L5", "L6", "U7", "L8", "U8", "L9",
            ],
            "hand_quality": {
                "strategy_ready": True,
                "closed_tile_count": 14,
                "meld_tile_count": 0,
                "unknown_count": 0,
                "count_is_lower_bound": False,
            },
        },
    }
    floor = auto_player.BaselineExecutionJournal._claim_floor_from_record(
        record,
    )
    assert floor is not None
    assert floor["pre_claim_hand_is_exact"] is True
    assert floor["strict_claim_hand_receipt"] is not None
    floor.update({"discard_event_id": 1483, "event_gap": 2})
    return img, post_frame, floor


def test_post_peng_receipt_recovers_top_tile_fully_obscured_by_pointer():
    img, post_frame, floor = _post_peng_top_pointer_room377694_fixture()
    hand = auto_player.hand_reader.read_hand_image(
        img,
        auto_player.hand_reader.load_templates(),
    )

    assert hand["top"][3] == ("?", 0.0)
    assert hand["positions"]["top"][3]["position_key"] == "top:861:1"
    assert hand["positions"]["top"][3]["recognition"]["candidates"] == []

    decision = auto_player.choose_strategy_discard(
        img,
        recent_claim_floor=floor,
        frame_token=str(post_frame),
    )

    assert decision["status"] == "baseline_fallback"
    assert decision["decision_mode"] == (
        "baseline_recent_claim_multiset_receipt"
    )
    assert decision["code"] == "L1"
    assert decision["point"] == (289, 665)
    proof = decision["multiset_receipt_proof"]
    assert proof["inferred_code"] == "U8"
    assert proof["top_pointer_receipt_resolution"] is True
    assert proof["pointer_skin_ratio"] >= 0.05
    assert proof["selected_matches_plan"] is True
    assert proof["top_pointer_selected_evidence"]["position_key"] == (
        "bottom:248"
    )
    assert proof["top_pointer_selected_evidence"]["confidence"] >= 0.90
    assert proof["top_pointer_selected_evidence"]["margin"] >= 0.30
    assert proof["visual_strategy_threshold_unchanged"] == 0.65


def test_post_peng_top_pointer_receipt_rejects_incomplete_proof(monkeypatch):
    img, post_frame, floor = _post_peng_top_pointer_room377694_fixture()

    for unsafe_floor in (
        {**floor, "pre_claim_hand_is_exact": False},
        {**floor, "strict_claim_hand_receipt": None},
        {**floor, "event_gap": 1},
        {**floor, "planned_post_claim_discard": "U2"},
    ):
        rejected = auto_player.choose_strategy_discard(
            img,
            recent_claim_floor=unsafe_floor,
            frame_token=str(post_frame),
        )
        assert rejected["status"] == "needs_review"
        assert rejected["point"] is None

    monkeypatch.setattr(
        auto_player.hand_reader,
        "_pointer_skin_ratio",
        lambda _cell: 0.0,
    )
    rejected = auto_player.choose_strategy_discard(
        img,
        recent_claim_floor=floor,
        frame_token=str(post_frame),
    )
    assert rejected["status"] == "needs_review"
    assert rejected["point"] is None


def _post_peng_multi_ting_room145114_fixture():
    fixture_dir = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260812-post-peng-multi-ting-room145114"
    )
    frame = (
        fixture_dir
        / "room145114-v1-4-post-peng-multi-ting-event643.png"
    )
    img = auto_player.cv2.imread(str(frame))
    assert img is not None
    record = {
        "status": "queued",
        "device": "V1-4",
        "action": "peng",
        "code": "U10",
        "controller_epoch": "1916-1786467069606283000",
        "controller_event_id": 641,
        "executed_at_epoch": auto_player.time.time(),
        "decision": {
            "post_claim_discard": "L9",
            "trusted_hand_codes": [
                "U5", "L5", "U7", "L9", "U9", "U10",
                "U5", "U7", "L9", "U9", "U10",
            ],
            "hand_quality": {
                "strategy_ready": True,
                "closed_tile_count": 11,
                "meld_tile_count": 3,
                "unknown_count": 0,
                "count_is_lower_bound": False,
            },
        },
    }
    floor = auto_player.BaselineExecutionJournal._claim_floor_from_record(
        record,
    )
    assert floor is not None
    floor.update({"discard_event_id": 643, "event_gap": 2})
    return img, frame, floor


def test_post_peng_multi_ting_receipt_recovers_exact_room145114_frame():
    img, frame, floor = _post_peng_multi_ting_room145114_fixture()
    hand = auto_player.hand_reader.read_hand_image(
        img,
        auto_player.hand_reader.load_templates(),
    )

    assert hand["top"][2][0] == "U7"
    assert hand["positions"]["top"][2]["recognition"]["context"] == (
        "hand_hint"
    )
    assert hand["top"][4][0] == "?"

    decision = auto_player.choose_strategy_discard(
        img,
        recent_claim_floor=floor,
        frame_token=str(frame),
    )

    assert decision["status"] == "baseline_fallback"
    assert decision["decision_mode"] == (
        "baseline_recent_claim_multiset_receipt"
    )
    assert decision["code"] == "L9"
    assert decision["bottom_index"] == 2
    proof = decision["multiset_receipt_proof"]
    assert proof["inferred_code"] == "U9"
    assert proof["selected_matches_plan"] is True
    assert proof["meld_layout_receipt_normalized"] is True
    assert proof["visual_strategy_threshold_unchanged"] == 0.65


def test_post_peng_multi_ting_meld_normalization_requires_exact_receipt():
    img, frame, floor = _post_peng_multi_ting_room145114_fixture()
    floor["pre_claim_hand_is_exact"] = False

    decision = auto_player.choose_strategy_discard(
        img,
        recent_claim_floor=floor,
        frame_token=str(frame),
    )

    assert decision["status"] == "needs_review"
    assert decision["point"] is None


def test_post_peng_low_confidence_selected_receipt_rejects_weak_evidence():
    img, _frame, floor = _post_peng_low_confidence_selected_receipt_fixture()
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(img, templates)
    layouts = auto_player.detect_meld_pile_layouts(img, templates)
    discards = auto_player.detect_discard_piles(img, templates)
    strict = auto_player.choose_strategy_discard_state(
        hand,
        layouts,
        discards,
    )

    weak_cases = []
    too_low = deepcopy(hand)
    too_low["bottom"][1] = ("L3", 0.61)
    weak_cases.append(too_low)
    ambiguous = deepcopy(hand)
    ambiguous["positions"]["bottom"][1]["recognition"][
        "ambiguous"
    ] = True
    weak_cases.append(ambiguous)
    weak_margin = deepcopy(hand)
    weak_margin["positions"]["bottom"][1]["recognition"]["margin"] = 0.19
    weak_cases.append(weak_margin)
    multiple_low = deepcopy(hand)
    multiple_low["bottom"][0] = ("U2", 0.64)
    weak_cases.append(multiple_low)

    for weak_hand in weak_cases:
        rejected = auto_player.baseline_recent_claim_multiset_receipt_fallback(
            weak_hand,
            layouts,
            discards,
            strict,
            deepcopy(floor),
            img=img,
        )
        assert rejected is strict


def test_post_peng_low_confidence_selected_receipt_requires_exact_transaction():
    img, frame, floor = _post_peng_low_confidence_selected_receipt_fixture()

    unsafe_floors = []
    wrong_plan = deepcopy(floor)
    wrong_plan["planned_post_claim_discard"] = "U2"
    unsafe_floors.append(wrong_plan)
    wrong_support = deepcopy(floor)
    wrong_support["claim_support_tiles"] = ["L1", "U1"]
    unsafe_floors.append(wrong_support)
    wrong_gap = deepcopy(floor)
    wrong_gap["event_gap"] = 3
    unsafe_floors.append(wrong_gap)

    for unsafe_floor in unsafe_floors:
        rejected = auto_player.choose_strategy_discard(
            img,
            recent_claim_floor=unsafe_floor,
            frame_token=str(frame),
        )
        assert rejected["status"] == "needs_review"
        assert rejected["point"] is None


def test_post_peng_structural_receipt_recovers_badge_removed_candidate(
    monkeypatch,
):
    fixture_dir = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260810-post-peng-top-ting-room398642"
    )
    claim_frame = fixture_dir / "room398642-v1-4-peng-l10-event75.png"
    post_frame = (
        fixture_dir
        / "room398642-v1-4-post-peng-top-ting-u8-event77.png"
    )
    claim_img = auto_player.cv2.imread(str(claim_frame))
    post_img = auto_player.cv2.imread(str(post_frame))
    assert claim_img is not None
    assert post_img is not None

    templates = auto_player.hand_reader.load_templates()
    records = {
        kind: [
            sample
            for sample in samples
            if sample.path != (
                "upper_8/"
                "verified-20260813-room438325-post-chi-top-u8.png"
            )
        ]
        for kind, samples in templates.records.items()
    }
    pre_confirmation_templates = auto_player.hand_reader.TemplateLibrary(
        dict(templates),
        records,
    )
    monkeypatch.setattr(
        auto_player.hand_reader,
        "load_templates",
        lambda: pre_confirmation_templates,
    )

    peng, _chi, offered = auto_player.recognize_response_decisions(
        claim_img,
        chi_visible=False,
        peng_visible=True,
    )
    assert peng is not None
    assert peng["take"] is True
    assert offered["code"] == "L10"
    assert peng["post_claim_discard"] == "U8"
    floor = auto_player.BaselineExecutionJournal._claim_floor_from_record({
        "status": "queued",
        "device": "V1-4",
        "action": "peng",
        "code": offered["code"],
        "controller_epoch": "fixture-room398642",
        "controller_event_id": 75,
        "executed_at_epoch": auto_player.time.time(),
        "decision": peng,
        "sample_frame": str(claim_frame.resolve()),
    })
    assert floor is not None
    assert floor["pre_claim_hand_is_exact"] is True
    assert floor["claim_support_tiles"] == ["L10", "L10"]
    receipt = floor["strict_claim_hand_receipt"]
    assert receipt is not None
    assert receipt["sample_sha256"] == (
        "76876efad260adbd7e7401c71270bf7fa881c1c65481475f85f8453571923bfb"
    )
    floor.update({"discard_event_id": 77, "event_gap": 2})

    decision = auto_player.choose_strategy_discard(
        post_img,
        recent_claim_floor=floor,
        frame_token=str(post_frame),
    )

    assert decision["status"] == "baseline_fallback"
    assert decision["decision_mode"] == (
        "baseline_recent_claim_tenpai_aligned_stack"
    )
    assert decision["code"] == "U9"
    assert decision["point"] == (779, 665)
    assert decision["confidence"] >= 0.75
    proof = decision["ambiguity_recovery"]
    assert proof["position_key"] == "top:697:1"
    assert proof["inferred_code"] == "U8"
    assert proof["candidate_rank"] is None
    assert proof["tenpai_badge_ratio"] >= 0.30
    assert proof["aligned_bottom_support"]["confidence"] >= 0.75
    assert proof["receipt_multiset_exact"] is True
    assert proof["peng_group_structurally_confirmed"] is True
    assert proof["aligned_identity_source"] == (
        "strict_receipt_multiset_and_bottom_duplicate"
    )
    assert proof["planned_discard"] == "U8"
    assert proof["selected_matches_plan"] is False
    assert proof["decision_authority"] == "current_strict_exact_multiset"
    assert proof["visual_strategy_threshold_unchanged"] == 0.65

    for unsafe_floor in (
        {
            **floor,
            "strict_claim_hand_receipt": {
                **receipt,
                "sample_sha256": "invalid",
            },
        },
        {**floor, "pre_claim_hand_is_exact": False},
        {**floor, "claim_support_tiles": ["L4", "L4"]},
        {**floor, "claim_action": "chi"},
        {**floor, "discard_event_id": 78, "event_gap": 3},
        {**floor, "planned_post_claim_discard": "U7"},
    ):
        rejected = auto_player.choose_strategy_discard(
            post_img,
            recent_claim_floor=unsafe_floor,
            frame_token=str(post_frame),
        )
        assert rejected["status"] == "needs_review"
        assert rejected["point"] is None


def test_post_chi_bi_temporal_ting_recovery_requires_exact_event_chain():
    fixture_dir = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260811-post-chi-bi-top-ting-room484150"
    )
    post_frame = (
        fixture_dir
        / "room484150-v1-7-post-chi-bi-top-ting-event1042.png"
    )
    post_img = auto_player.cv2.imread(str(post_frame))
    assert post_img is not None
    floor = {
        "claim_action": "chi",
        "claim_event_id": 1038,
        "controller_epoch": "controller-room484150",
        "selected_choice_event_id": 1039,
        "selected_choice_index": 1,
        "bi_choice_event_id": 1040,
        "bi_choice_index": 0,
        "bi_choice_verified": True,
        "discard_event_id": 1042,
        "event_gap": 4,
        "prior_meld_tile_count": 0,
        "meld_tile_floor": 6,
        "group_floor": 2,
        "claim_code": "L3",
        "bi_offered_tile": "L3",
        "primary_claim_support_tiles": ["L2", "L4"],
        "bi_support_tiles": ["U3", "U3"],
        "claim_support_tiles": ["L2", "L4", "U3", "U3"],
        "pre_claim_hand_codes": [
            "U3", "L3", "L5", "U8", "L9", "L2", "U3",
            "L4", "U5", "U7", "U8", "U9", "L10",
        ],
        "pre_claim_hand_is_exact": True,
        "planned_post_claim_discard": "U8",
        "_bi_ting_memory": {},
    }

    first = auto_player.choose_strategy_discard(
        post_img,
        recent_claim_floor=floor,
        frame_token="frame-a",
    )
    duplicate = auto_player.choose_strategy_discard(
        post_img,
        recent_claim_floor=floor,
        frame_token="frame-a",
    )
    second = auto_player.choose_strategy_discard(
        post_img,
        recent_claim_floor=floor,
        frame_token="frame-b",
    )
    recovered = auto_player.choose_strategy_discard(
        post_img,
        recent_claim_floor=floor,
        frame_token="frame-c",
    )

    for pending in (first, duplicate, second):
        assert pending["status"] == "needs_review"
        assert pending["point"] is None
    assert recovered["status"] == "baseline_fallback"
    assert recovered["decision_mode"] == (
        "baseline_recent_chi_bi_ting_temporal"
    )
    assert recovered["code"] == "U8"
    assert recovered["point"] == (575, 665)
    proof = recovered["chi_bi_ting_proof"]
    assert proof["event_chain"]["mode"] == "verified_chi_bi_choice"
    assert proof["expected_closed_count"] == 9
    assert proof["observed_closed_count"] == 9
    assert proof["unknown_position_key"] == "top:575:1"
    assert proof["inferred_code"] == "U8"
    assert proof["tenpai_badge_ratio"] >= 0.30
    assert proof["masked_code"] == "U8"
    assert proof["masked_confidence"] >= 0.70
    assert proof["masked_margin"] >= 0.04
    assert proof["temporal_frames"] == 3
    assert proof["selected_matches_plan"] is True
    assert proof["selected_confidence"] >= 0.75
    assert proof["visual_strategy_threshold_unchanged"] == 0.65

    unsafe = {
        **floor,
        "bi_support_tiles": ["L3", "L3"],
        "_bi_ting_memory": {},
    }
    for index in range(3):
        rejected = auto_player.choose_strategy_discard(
            post_img,
            recent_claim_floor=unsafe,
            frame_token=f"unsafe-{index}",
        )
    assert rejected["status"] == "needs_review"
    assert rejected["point"] is None


def test_post_chi_bi_after_prior_kan_recovers_event_bound_planned_tile():
    fixture_dir = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260811-post-chi-bi-prior-kan-room369466"
    )
    post_frame = (
        fixture_dir
        / "room369466-v1-7-post-chi-bi-prior-kan-event2181.png"
    )
    post_img = auto_player.cv2.imread(str(post_frame))
    assert post_img is not None
    floor = {
        "claim_action": "chi",
        "claim_event_id": 2178,
        "controller_epoch": "controller-room369466",
        "selected_choice_event_id": 2179,
        "selected_choice_index": 0,
        "bi_choice_event_id": 2180,
        "bi_choice_index": 0,
        "bi_choice_verified": True,
        "discard_event_id": 2181,
        "event_gap": 3,
        "prior_meld_tile_count": 3,
        "meld_tile_floor": 9,
        "group_floor": 3,
        "claim_code": "U6",
        "bi_offered_tile": "U6",
        "primary_claim_support_tiles": ["U4", "U5"],
        "bi_support_tiles": ["L6", "L6"],
        "claim_support_tiles": ["U4", "U5", "L6", "L6"],
        "pre_claim_hand_codes": [
            "L6", "L6", "U8", "L10", "U4",
            "U5", "U6", "U8", "U9", "U10",
        ],
        "pre_claim_hand_is_exact": True,
        "planned_post_claim_discard": "U8",
        "_bi_ting_memory": {},
    }

    first = auto_player.choose_strategy_discard(
        post_img,
        recent_claim_floor=floor,
        frame_token="room369466-a",
    )
    second = auto_player.choose_strategy_discard(
        post_img,
        recent_claim_floor=floor,
        frame_token="room369466-b",
    )
    recovered = auto_player.choose_strategy_discard(
        post_img,
        recent_claim_floor=floor,
        frame_token="room369466-c",
    )

    for pending in (first, second):
        assert pending["status"] == "needs_review"
        assert pending["point"] is None
    assert recovered["status"] == "baseline_fallback"
    assert recovered["decision_mode"] == (
        "baseline_recent_chi_bi_ting_temporal"
    )
    assert recovered["code"] == "U8"
    assert recovered["point"] == (494, 665)
    proof = recovered["chi_bi_ting_proof"]
    assert proof["prior_meld_tile_count"] == 3
    assert proof["prior_group_count"] == 1
    assert proof["expected_closed_count"] == 6
    assert proof["observed_closed_count"] == 6
    assert proof["new_group_structure_confirmed"] is True
    assert proof["visually_bound_new_group_count"] == 1
    assert proof["inferred_code"] == "U8"
    assert proof["temporal_frames"] == 3
    assert proof["strict_strategy_discard"] == "U9"
    assert proof["selected_discard"] == "U8"
    assert proof["selected_matches_plan"] is False
    assert proof["receipt_plan_override"] is True
    assert proof["receipt_planned_code_count"] == 2
    assert proof["recovered_planned_code_count"] == 2
    assert proof["selected_confidence"] >= 0.75

    unsafe_floors = (
        {
            **floor,
            "prior_meld_tile_count": 0,
            "meld_tile_floor": 6,
            "group_floor": 2,
            "_bi_ting_memory": {},
        },
        {
            **floor,
            "bi_support_tiles": ["L6", "U6"],
            "claim_support_tiles": ["U4", "U5", "L6", "U6"],
            "_bi_ting_memory": {},
        },
        {
            **floor,
            "planned_post_claim_discard": "U7",
            "_bi_ting_memory": {},
        },
    )
    for unsafe_floor in unsafe_floors:
        for index in range(3):
            rejected = auto_player.choose_strategy_discard(
                post_img,
                recent_claim_floor=unsafe_floor,
                frame_token=f"unsafe-room369466-{index}",
            )
        assert rejected["status"] == "needs_review"
        assert rejected["point"] is None


def _compact_chi_receipt_fixture():
    fixture_dir = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260804-compact-chi-receipt"
    )
    claim_frame = fixture_dir / "room814838-v1-4-chi-event225.png"
    claim_img = auto_player.cv2.imread(str(claim_frame))
    assert claim_img is not None
    decision = auto_player.choose_chi_response(claim_img, "L7")
    record = {
        "status": "queued",
        "device": "V1-4",
        "action": "chi",
        "code": "L7",
        "controller_epoch": "controller-room814838",
        "controller_event_id": 225,
        "executed_at_epoch": 1000.0,
        "sample_frame": str(claim_frame),
        "decision": decision,
    }
    floor = auto_player.BaselineExecutionJournal._claim_floor_from_record(
        record,
    )
    assert floor is not None
    floor.update({"discard_event_id": 227, "event_gap": 2})
    post_frames = sorted(fixture_dir.glob(
        "room814838-v1-4-discard-event227-frame-*.png",
    ))
    assert len(post_frames) == 5
    return record, floor, post_frames


def _compact_chi_post_state(frame: Path):
    img = auto_player.cv2.imread(str(frame))
    assert img is not None
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(img, templates)
    pile_layouts = auto_player.detect_meld_pile_layouts(img, templates)
    discard_piles = auto_player.detect_discard_piles(img, templates)
    strict = choose_strategy_discard_state(
        hand,
        pile_layouts,
        discard_piles,
    )
    return img, hand, pile_layouts, discard_piles, strict


def test_compact_chi_claim_captures_ordered_strict_receipt():
    _record, floor, _post_frames = _compact_chi_receipt_fixture()

    assert floor["strict_claim_hand_receipt_source"] == (
        "embedded_sample_verified"
    )
    assert floor["pre_claim_hand_codes"] == [
        "L7", "U10", "U7", "U8", "L10",
    ]
    assert floor["compact_chi_transaction"] == {
        "schema": "mayou.compact-chi-transaction-receipt.v1",
        "previous_codes": ["L7", "U10", "U7", "U8", "L10"],
        "consumed_codes": ["L7", "U7"],
        "expected_codes": ["U10", "U8", "L10"],
        "expected_rows": {"top": ["U10"], "bottom": ["U8", "L10"]},
        "planned_discard": "U8",
        "target_row": "bottom",
        "target_index": 0,
        "source_target_confidence": 0.92,
        "support_removal_variants": 1,
        "ordered_result_invariant": True,
    }


def test_compact_chi_claim_backfills_receipt_from_archived_sample():
    record, _floor, _post_frames = _compact_chi_receipt_fixture()
    record = deepcopy(record)
    record["decision"].pop("strict_claim_hand_receipt")

    recovered = auto_player.BaselineExecutionJournal._claim_floor_from_record(
        record,
    )

    assert recovered is not None
    assert recovered["strict_claim_hand_receipt_source"] == (
        "sample_frame_backfill"
    )
    assert recovered["compact_chi_transaction"]["expected_codes"] == [
        "U10", "U8", "L10",
    ]
    assert len(recovered["strict_claim_hand_receipt"]["sample_sha256"]) == 64


def test_compact_chi_receipt_recovers_only_after_five_real_frames():
    _record, floor, post_frames = _compact_chi_receipt_fixture()
    decisions = []
    for frame in post_frames:
        img = auto_player.cv2.imread(str(frame))
        assert img is not None
        decisions.append(auto_player.choose_strategy_discard(
            img,
            recent_claim_floor=floor,
            frame_token=frame.name,
        ))

    assert all(decision["point"] is None for decision in decisions[:4])
    recovered = decisions[4]
    assert recovered["status"] == "baseline_fallback"
    assert recovered["decision_mode"] == (
        "baseline_compact_chi_receipt_temporal_full_ev"
    )
    assert recovered["code"] == "U8"
    assert recovered["point"] == (524, 665)
    assert recovered["confidence"] == 0.44
    proof = recovered["compact_chi_receipt_proof"]
    assert proof["temporal_frames"] == 5
    assert proof["transaction_multiset_verified"] is True
    assert proof["full_strategy_agreement"] is True
    assert proof["visual_strategy_threshold_unchanged"] == 0.65


def test_compact_chi_receipt_rejects_duplicate_frame_tokens():
    _record, floor, post_frames = _compact_chi_receipt_fixture()
    frame = post_frames[0]
    img = auto_player.cv2.imread(str(frame))
    assert img is not None

    for _attempt in range(8):
        decision = auto_player.choose_strategy_discard(
            img,
            recent_claim_floor=floor,
            frame_token=frame.name,
        )

    assert decision["point"] is None
    assert floor["_compact_chi_receipt_memory"]["frames"] == 1


def test_compact_chi_receipt_rejects_wrong_event_or_transaction():
    _record, floor, post_frames = _compact_chi_receipt_fixture()
    img = auto_player.cv2.imread(str(post_frames[0]))
    assert img is not None
    wrong_gap = deepcopy(floor)
    wrong_gap["event_gap"] = 3
    wrong_transaction = deepcopy(floor)
    wrong_transaction["compact_chi_transaction"]["expected_codes"] = [
        "U10", "U8", "L9",
    ]

    assert auto_player.choose_strategy_discard(
        img,
        recent_claim_floor=wrong_gap,
        frame_token="wrong-gap",
    )["point"] is None
    assert auto_player.choose_strategy_discard(
        img,
        recent_claim_floor=wrong_transaction,
        frame_token="wrong-transaction",
    )["point"] is None


def test_compact_chi_receipt_rejects_weak_target_or_strategy_divergence(
    monkeypatch,
):
    _record, floor, post_frames = _compact_chi_receipt_fixture()
    _img, hand, layouts, discards, strict = _compact_chi_post_state(
        post_frames[0],
    )
    weak_hand = deepcopy(hand)
    weak_hand["bottom"][0] = ("U8", 0.39)

    assert auto_player.baseline_compact_chi_receipt_discard_fallback(
        weak_hand,
        layouts,
        discards,
        strict,
        deepcopy(floor),
        frame_token="weak-target",
    )["point"] is None

    monkeypatch.setattr(
        auto_player,
        "choose_strategy_discard_state",
        lambda *args, **kwargs: {
            "status": "recommendation",
            "decision_mode": "strict",
            "code": "L10",
            "bottom_index": 1,
            "point": (606, 665),
        },
    )
    assert auto_player.baseline_compact_chi_receipt_discard_fallback(
        hand,
        layouts,
        discards,
        strict,
        deepcopy(floor),
        frame_token="strategy-diverged",
    )["point"] is None


def _compact_chi_multi_ting_fixture():
    fixture_dir = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260807-post-chi-four-meld-multi-ting-room770068"
    )
    claim_frame = fixture_dir / "room770068-v1-4-chi-u4-event2687.png"
    post_frame = fixture_dir / (
        "room770068-v1-4-post-chi-four-meld-multi-ting-event2689.png"
    )
    claim_img = auto_player.cv2.imread(str(claim_frame))
    post_img = auto_player.cv2.imread(str(post_frame))
    assert claim_img is not None
    assert post_img is not None
    chi = auto_player.choose_chi_response(claim_img, "U4")
    assert chi is not None
    assert chi["take"] is True
    assert chi["support_tiles"] == ["L4", "U4"]
    assert chi["post_claim_discard"] == "U10"
    assert chi["trusted_hand_codes"] == ["L2", "L4", "U2", "U4", "U10"]
    floor = auto_player.BaselineExecutionJournal._claim_floor_from_record({
        "status": "queued",
        "device": "V1-4",
        "action": "chi",
        "code": "U4",
        "controller_epoch": "fixture-room770068-compact-multi-ting",
        "controller_event_id": 2687,
        "executed_at_epoch": auto_player.time.time(),
        "decision": chi,
        "sample_frame": str(claim_frame.resolve()),
    })
    assert floor is not None
    assert floor["prior_meld_tile_count"] == 9
    assert floor["meld_tile_floor"] == 12
    assert floor["pre_claim_hand_is_exact"] is True
    assert floor["compact_chi_transaction"]["expected_rows"] == {
        "top": ["L2"],
        "bottom": ["U2", "U10"],
    }
    assert floor["strict_claim_hand_receipt"]["sample_sha256"] == (
        "5f3ad34f30a8a612e67a6b1ba8485d72be06ea9ee456c810edf700b4334df533"
    )
    floor.update({"discard_event_id": 2689, "event_gap": 2})
    return post_img, post_frame, floor


def _compact_chi_multi_ting_state():
    post_img, post_frame, floor = _compact_chi_multi_ting_fixture()
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(post_img, templates)
    layouts = auto_player.detect_meld_pile_layouts(post_img, templates)
    discards = auto_player.detect_discard_piles(post_img, templates)
    strict = auto_player.choose_strategy_discard_state(
        hand,
        layouts,
        discards,
    )
    return post_img, post_frame, floor, hand, layouts, discards, strict


def test_compact_chi_multi_ting_receipt_recovers_after_five_frames():
    post_img, post_frame, floor, hand, _layouts, _discards, strict = (
        _compact_chi_multi_ting_state()
    )
    assert hand["top"] == [("L2", 0.75)]
    assert hand["bottom"] == [("?", 0.21), ("?", 0.24)]
    assert strict["status"] == "needs_review"
    assert strict["hand_quality"]["closed_tile_count"] == 3
    assert strict["hand_quality"]["meld_tile_count"] == 12
    assert strict["hand_quality"]["unknown_count"] == 2

    decisions = [
        auto_player.choose_strategy_discard(
            post_img,
            recent_claim_floor=floor,
            frame_token=f"{post_frame.name}-{index}",
        )
        for index in range(5)
    ]

    assert all(decision["point"] is None for decision in decisions[:4])
    recovered = decisions[4]
    assert recovered["status"] == "baseline_fallback"
    assert recovered["decision_mode"] == (
        "baseline_compact_chi_multi_ting_receipt_temporal_full_ev"
    )
    assert recovered["code"] == "U10"
    assert recovered["point"] == (630, 665)
    assert recovered["bottom_index"] == 1
    assert recovered["confidence"] == 0.94
    proof = recovered["compact_chi_receipt_proof"]
    assert proof["temporal_frames"] == 5
    assert proof["transaction_multiset_verified"] is True
    assert proof["full_strategy_agreement"] is True
    multi = proof["multi_ting_receipt"]
    assert multi["mode"] == "exact_ordered_multi_ting"
    assert multi["strict_claim_receipt_sha256"] == (
        "5f3ad34f30a8a612e67a6b1ba8485d72be06ea9ee456c810edf700b4334df533"
    )
    assert multi["non_target_best_code"] == "U2"
    assert multi["non_target_best_confidence"] >= 0.21
    assert multi["target_tenpai_badge_ratio"] >= 0.47
    assert multi["target_pointer_skin_ratio"] <= 0.05
    assert multi["bottom_geometry"] == {
        "slot_gap": 0,
        "span": 164,
        "same_row": True,
    }
    assert proof["visual_strategy_threshold_unchanged"] == 0.65


def test_compact_chi_multi_ting_receipt_keeps_all_joint_gates():
    post_img, _post_frame, floor, hand, layouts, discards, strict = (
        _compact_chi_multi_ting_state()
    )
    invalid_receipt = deepcopy(floor)
    invalid_receipt["strict_claim_hand_receipt"][
        "sample_sha256"
    ] = "not-a-sha"
    wrong_gap = {**floor, "event_gap": 3}
    wrong_non_target = deepcopy(hand)
    wrong_non_target["positions"]["bottom"][0]["recognition"][
        "best_code"
    ] = "L2"
    broken_geometry = deepcopy(hand)
    broken_geometry["positions"]["bottom"][1]["x"] += 4
    wrong_layout = deepcopy(layouts)
    wrong_layout["self"]["column_count"] = 3
    wrong_transaction = deepcopy(floor)
    wrong_transaction["compact_chi_transaction"]["expected_rows"][
        "bottom"
    ] = ["U2", "L10"]

    target_position = hand["positions"]["bottom"][1]
    no_badge = post_img.copy()
    x, y, width, height = (
        int(target_position[key]) for key in ("x", "y", "w", "h")
    )
    no_badge[
        y:y + max(1, int(height * 0.50)),
        x + int(width * 0.50):x + width,
    ] = 255

    cases = [
        (post_img, hand, layouts, invalid_receipt),
        (post_img, hand, layouts, wrong_gap),
        (post_img, wrong_non_target, layouts, deepcopy(floor)),
        (post_img, broken_geometry, layouts, deepcopy(floor)),
        (post_img, hand, wrong_layout, deepcopy(floor)),
        (post_img, hand, layouts, wrong_transaction),
        (no_badge, hand, layouts, deepcopy(floor)),
    ]
    for index, (img, candidate_hand, candidate_layouts, candidate_floor) in (
        enumerate(cases)
    ):
        result = auto_player.baseline_compact_chi_receipt_discard_fallback(
            candidate_hand,
            candidate_layouts,
            discards,
            strict,
            candidate_floor,
            img=img,
            frame_token=f"negative-{index}",
        )
        assert result["point"] is None


def _compact_chi_stacked_top_multi_ting_fixture():
    fixture_dir = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260810-post-chi-stacked-top-multi-ting-room248369"
    )
    claim_frame = fixture_dir / "room248369-v1-4-chi-l9-event49.png"
    post_frame = fixture_dir / (
        "room248369-v1-4-post-chi-stacked-top-multi-ting-event51.png"
    )
    claim_img = auto_player.cv2.imread(str(claim_frame))
    post_img = auto_player.cv2.imread(str(post_frame))
    assert claim_img is not None
    assert post_img is not None
    chi = auto_player.choose_chi_response(claim_img, "L9")
    assert chi is not None
    assert chi["take"] is True
    assert chi["support_tiles"] == ["L7", "L8"]
    assert chi["post_claim_discard"] == "U10"
    assert chi["trusted_hand_codes"] == ["U2", "U2", "L7", "L8", "U10"]
    floor = auto_player.BaselineExecutionJournal._claim_floor_from_record({
        "status": "queued",
        "device": "V1-4",
        "action": "chi",
        "code": "L9",
        "controller_epoch": "fixture-room248369-stacked-top-multi-ting",
        "controller_event_id": 49,
        "executed_at_epoch": auto_player.time.time(),
        "decision": chi,
        "sample_frame": str(claim_frame.resolve()),
    })
    assert floor is not None
    assert floor["compact_chi_transaction"]["expected_rows"] == {
        "top": ["U2"],
        "bottom": ["U2", "U10"],
    }
    floor.update({"discard_event_id": 51, "event_gap": 2})
    return post_img, post_frame, floor


def test_compact_chi_stacked_top_multi_ting_recovers_after_five_frames():
    post_img, post_frame, floor = (
        _compact_chi_stacked_top_multi_ting_fixture()
    )
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(post_img, templates)
    layouts = auto_player.detect_meld_pile_layouts(post_img, templates)
    strict = auto_player.choose_strategy_discard_state(
        hand,
        layouts,
        auto_player.detect_discard_piles(post_img, templates),
    )
    assert hand["top"] == [("?", 0.67)]
    assert hand["bottom"] == [("?", 0.21), ("?", 0.24)]
    assert strict["status"] == "needs_review"
    assert strict["hand_quality"]["unknown_count"] == 3
    assert strict["hand_quality"]["visible_total"] == 15

    decisions = [
        auto_player.choose_strategy_discard(
            post_img,
            recent_claim_floor=floor,
            frame_token=f"{post_frame.name}-{index}",
        )
        for index in range(5)
    ]

    assert all(decision["point"] is None for decision in decisions[:4])
    recovered = decisions[4]
    assert recovered["status"] == "baseline_fallback"
    assert recovered["decision_mode"] == (
        "baseline_compact_chi_stacked_top_multi_ting_receipt_temporal_full_ev"
    )
    assert recovered["code"] == "U10"
    assert recovered["point"] == (630, 665)
    assert recovered["confidence"] == 0.93
    proof = recovered["compact_chi_receipt_proof"]
    assert proof["temporal_frames"] == 5
    assert proof["full_strategy_agreement"] is True
    stacked = proof["stacked_top_multi_ting_receipt"]
    assert stacked["mode"] == "exact_ordered_stacked_top_multi_ting"
    assert stacked["top_best_code"] == "L2"
    assert stacked["top_best_confidence"] >= 0.67
    assert stacked["non_target_best_code"] == "U2"
    assert stacked["target_tenpai_badge_ratio"] >= 0.47
    assert proof["visual_strategy_threshold_unchanged"] == 0.65


def test_compact_chi_stacked_top_multi_ting_keeps_joint_gates():
    post_img, post_frame, floor = (
        _compact_chi_stacked_top_multi_ting_fixture()
    )
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(post_img, templates)
    layouts = auto_player.detect_meld_pile_layouts(post_img, templates)
    discards = auto_player.detect_discard_piles(post_img, templates)
    strict = auto_player.choose_strategy_discard_state(
        hand, layouts, discards,
    )

    bad_sha = deepcopy(floor)
    bad_sha["strict_claim_hand_receipt"]["sample_sha256"] = "not-a-sha"
    wrong_top_rank = deepcopy(hand)
    wrong_top_rank["positions"]["top"][0]["recognition"].update({
        "best_code": "L3",
        "confidence": 0.99,
    })
    broken_stack = deepcopy(hand)
    broken_stack["positions"]["top"][0]["x"] += 5
    wrong_support = deepcopy(hand)
    wrong_support["positions"]["bottom"][0]["recognition"].update({
        "best_code": "L3",
        "confidence": 0.99,
    })
    wrong_transaction = deepcopy(floor)
    wrong_transaction["compact_chi_transaction"]["expected_rows"][
        "top"
    ] = ["U3"]

    cases = [
        (hand, layouts, bad_sha),
        (wrong_top_rank, layouts, deepcopy(floor)),
        (broken_stack, layouts, deepcopy(floor)),
        (wrong_support, layouts, deepcopy(floor)),
        (hand, layouts, wrong_transaction),
    ]
    for index, (candidate_hand, candidate_layouts, candidate_floor) in (
        enumerate(cases)
    ):
        result = auto_player.baseline_compact_chi_receipt_discard_fallback(
            candidate_hand,
            candidate_layouts,
            discards,
            strict,
            candidate_floor,
            img=post_img,
            frame_token=f"{post_frame.name}-negative-{index}",
        )
        assert result["point"] is None


def _fourth_chi_all_unknown_fixture():
    fixture_dir = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260807-fourth-chi-all-unknown-room547624"
    )
    claim_frame = fixture_dir / (
        "room547624-v1-6-fourth-chi-l8-event2815.png"
    )
    post_frame = fixture_dir / (
        "room547624-v1-6-post-fourth-chi-all-unknown-event2816.png"
    )
    claim_img = auto_player.cv2.imread(str(claim_frame))
    post_img = auto_player.cv2.imread(str(post_frame))
    assert claim_img is not None
    assert post_img is not None
    chi = auto_player.choose_chi_response(claim_img, "L8")
    assert chi is not None
    assert chi["take"] is True
    assert chi["support_tiles"] == ["L7", "L9"]
    assert chi["post_claim_discard"] == "L7"
    assert chi["trusted_hand_codes"] == [
        "L7", "L7", "U8", "L9", "U10",
    ]
    floor = auto_player.BaselineExecutionJournal._claim_floor_from_record({
        "status": "queued",
        "device": "V1-6",
        "action": "chi",
        "code": "L8",
        "controller_epoch": "fixture-room547624-fourth-chi",
        "controller_event_id": 2815,
        "executed_at_epoch": auto_player.time.time(),
        "decision": chi,
        "sample_frame": str(claim_frame.resolve()),
    })
    assert floor is not None
    assert floor["strict_claim_hand_receipt"]["sample_sha256"] == (
        "40177c8501ffcd7fe2b77477f8e1bf467a339faa700217cfbfe58ca56e34d1b5"
    )
    assert floor["compact_chi_transaction"] == {
        "schema": "mayou.compact-chi-transaction-receipt.v1",
        "previous_codes": ["L7", "L7", "U8", "L9", "U10"],
        "consumed_codes": ["L7", "L9"],
        "expected_codes": ["L7", "U8", "U10"],
        "expected_rows": {
            "top": [],
            "bottom": ["L7", "U8", "U10"],
        },
        "planned_discard": "L7",
        "target_row": "bottom",
        "target_index": 0,
        "source_target_confidence": 0.91,
        "support_removal_variants": 1,
        "ordered_result_invariant": True,
    }
    floor.update({"discard_event_id": 2816, "event_gap": 1})
    return post_img, post_frame, floor


def test_fourth_chi_all_unknown_uses_exact_receipt_after_five_frames():
    post_img, post_frame, floor = _fourth_chi_all_unknown_fixture()
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(post_img, templates)
    layouts = auto_player.detect_meld_pile_layouts(post_img, templates)
    strict = auto_player.choose_strategy_discard_state(
        hand,
        layouts,
        auto_player.detect_discard_piles(post_img, templates),
    )
    assert hand["top"] == []
    assert hand["bottom"] == [("?", 0.81), ("?", 0.23), ("?", 0.34)]
    assert strict["status"] == "needs_review"
    assert strict["hand_quality"]["unknown_count"] == 3
    assert strict["hand_quality"]["visible_total"] == 15

    decisions = [
        auto_player.choose_strategy_discard(
            post_img,
            recent_claim_floor=floor,
            frame_token=f"{post_frame.name}-{index}",
        )
        for index in range(5)
    ]
    assert all(decision["point"] is None for decision in decisions[:4])
    recovered = decisions[4]
    assert recovered["status"] == "baseline_fallback"
    assert recovered["decision_mode"] == (
        "baseline_compact_chi_all_bottom_unknown_receipt_temporal_full_ev"
    )
    assert recovered["code"] == "L7"
    assert recovered["point"] == (507, 665)
    assert recovered["confidence"] == 0.81
    proof = recovered["compact_chi_receipt_proof"]
    assert proof["temporal_frames"] == 5
    assert proof["full_strategy_agreement"] is True
    assert proof["visual_strategy_threshold_unchanged"] == 0.65
    exact = proof["all_bottom_unknown_receipt"]
    assert exact["mode"] == "exact_ordered_all_bottom_pointer_segmented"
    assert exact["strict_claim_receipt_sha256"] == (
        "40177c8501ffcd7fe2b77477f8e1bf467a339faa700217cfbfe58ca56e34d1b5"
    )
    assert exact["target_visual_best_code"] == "L7"
    assert exact["target_visual_confidence"] == 0.81
    assert exact["target_pointer_skin_ratio"] == 0.0096
    assert exact["bottom_geometry"] == {
        "span": 245,
        "same_row": True,
        "cell_widths": [108, 84, 53],
        "slot_gaps": [0, 0],
    }
    assert exact["non_target_matches"][0] == {
        "index": 1,
        "expected_code": "U8",
        "best_code": "L8",
        "confidence": 0.2317,
        "shared_rank": True,
    }


def test_fourth_chi_all_unknown_keeps_exact_receipt_gates():
    post_img, post_frame, floor = _fourth_chi_all_unknown_fixture()
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(post_img, templates)
    layouts = auto_player.detect_meld_pile_layouts(post_img, templates)
    discards = auto_player.detect_discard_piles(post_img, templates)
    strict = auto_player.choose_strategy_discard_state(
        hand, layouts, discards,
    )

    bad_sha = deepcopy(floor)
    bad_sha["strict_claim_hand_receipt"]["sample_sha256"] = "not-a-sha"
    weak_target = deepcopy(hand)
    weak_target["positions"]["bottom"][0]["recognition"][
        "confidence"
    ] = 0.79
    wrong_geometry = deepcopy(hand)
    wrong_geometry["positions"]["bottom"][1]["x"] += 4
    wrong_support = deepcopy(hand)
    wrong_support["positions"]["bottom"][1]["recognition"].update({
        "best_code": "L3",
        "confidence": 0.99,
    })

    cases = [
        (hand, bad_sha),
        (weak_target, deepcopy(floor)),
        (wrong_geometry, deepcopy(floor)),
        (wrong_support, deepcopy(floor)),
    ]
    for index, (candidate_hand, candidate_floor) in enumerate(cases):
        result = auto_player.baseline_compact_chi_receipt_discard_fallback(
            candidate_hand,
            layouts,
            discards,
            strict,
            candidate_floor,
            img=post_img,
            frame_token=f"{post_frame.name}-negative-{index}",
        )
        assert result["point"] is None


def _post_peng_hypothesis_fixture_state():
    frame = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260731-recognition"
        / "cycle7-post-peng-hypothesis-invariant-v1-4-event239.png"
    )
    img = auto_player.cv2.imread(str(frame))
    assert img is not None
    production_templates = auto_player.hand_reader.load_templates()
    excluded_path = (
        "upper_7/"
        "verified-20260805-post-peng-hand-ting-top-u7.png"
    )
    records = {
        kind: [
            sample for sample in samples
            if sample.path != excluded_path
        ]
        for kind, samples in production_templates.records.items()
    }
    records = {kind: samples for kind, samples in records.items() if samples}
    templates = auto_player.hand_reader.TemplateLibrary(
        {
            kind: [sample.image for sample in samples]
            for kind, samples in records.items()
        },
        records,
    )
    hand = auto_player.hand_reader.read_hand_image(img, templates)
    pile_layouts = auto_player.detect_meld_pile_layouts(img, templates)
    discard_piles = auto_player.detect_discard_piles(img, templates)
    strict = choose_strategy_discard_state(
        hand,
        pile_layouts,
        discard_piles,
    )
    floor = {
        "claim_action": "peng",
        "claim_event_id": 238,
        "discard_event_id": 239,
        "event_gap": 1,
        "controller_epoch": "controller-cycle7",
        "prior_meld_tile_count": 6,
        "meld_tile_floor": 9,
        "group_floor": 3,
        "_hypothesis_invariant_memory": {},
    }
    return img, hand, pile_layouts, discard_piles, strict, floor


def test_real_post_peng_ting_u7_uses_reviewed_scene_template():
    frame = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260731-recognition"
        / "cycle7-post-peng-hypothesis-invariant-v1-4-event239.png"
    )
    img = auto_player.cv2.imread(str(frame))
    assert img is not None
    hand = auto_player.hand_reader.read_hand_image(
        img, auto_player.hand_reader.load_templates(),
    )

    assert hand["top"][-1] == ("U7", 1.0)
    assert hand["positions"]["top"][-1]["recognition"]["ambiguous"] is False


def _post_peng_hypothesis_invariant_state():
    state = list(_post_peng_hypothesis_fixture_state())
    hand = deepcopy(state[1])
    hand["top"][0] = ("U5", hand["top"][0][1])
    hand["codes"] = [
        code for code, _confidence in hand["top"] + hand["bottom"]
    ]
    state[1] = hand
    state[4] = choose_strategy_discard_state(
        hand,
        state[2],
        state[3],
    )
    return tuple(state)


def _post_peng_hypothesis_recovery(
    state,
    *,
    frame_token,
):
    img, hand, pile_layouts, discard_piles, strict, floor = state
    return auto_player.baseline_recent_claim_hypothesis_invariant_fallback(
        img,
        hand,
        pile_layouts,
        discard_piles,
        strict,
        floor,
        frame_token=frame_token,
    )


def test_real_post_peng_frame_rejects_non_invariant_unknown_action():
    state = _post_peng_hypothesis_fixture_state()
    strict = state[4]

    assert state[1]["top"][0][0] == "L5"
    assert _post_peng_hypothesis_recovery(
        state,
        frame_token="corrected-small-five",
    ) is strict
    assert state[5]["_hypothesis_invariant_memory"] == {}


def test_post_peng_hypothesis_invariant_recovers_after_12_distinct_frames():
    state = _post_peng_hypothesis_invariant_state()
    strict = state[4]

    for index in range(11):
        assert _post_peng_hypothesis_recovery(
            state,
            frame_token=f"event239-{index}",
        ) is strict
    recovered = _post_peng_hypothesis_recovery(
        state,
        frame_token="event239-11",
    )

    assert recovered["status"] == "baseline_fallback"
    assert (
        recovered["decision_mode"]
        == "baseline_recent_claim_hypothesis_invariant"
    )
    assert recovered["code"] == "U5"
    assert recovered["point"] == (493, 665)
    assert recovered["confidence"] == 0.99
    assert recovered["hand_codes"].count("?") == 1
    proof = recovered["hypothesis_invariant_proof"]
    assert proof["unknown_identity_resolved"] is False
    assert proof["temporal_frames"] == 12
    assert proof["hypothesis_count"] == 4
    assert proof["deck_exhausted_hypothesis_codes"] == ["U2", "U10"]
    assert proof[
        "all_color_and_conservation_compatible_hypotheses_tested"
    ] is True
    assert {
        result["hypothesis"] for result in proof["hypotheses"]
    } == set(auto_player.RECENT_CLAIM_RED_CODES) - {"U2", "U10"}
    assert {
        (
            result["selected_code"],
            result["selected_bottom_index"],
            tuple(result["selected_point"]),
        )
        for result in proof["hypotheses"]
    } == {("U5", 0, (493, 665))}


def test_post_peng_hypothesis_invariant_requires_distinct_frame_tokens():
    state = _post_peng_hypothesis_invariant_state()
    strict = state[4]

    for _index in range(20):
        assert _post_peng_hypothesis_recovery(
            state,
            frame_token="same-frame",
        ) is strict

    memory = state[5]["_hypothesis_invariant_memory"]
    assert memory["frames"] == 1


def test_post_peng_hypothesis_invariant_resets_when_event_identity_changes():
    state = _post_peng_hypothesis_invariant_state()
    strict = state[4]
    for index in range(11):
        assert _post_peng_hypothesis_recovery(
            state,
            frame_token=f"event239-{index}",
        ) is strict

    state[5]["controller_epoch"] = "controller-cycle7-restarted"
    assert _post_peng_hypothesis_recovery(
        state,
        frame_token="event239-11",
    ) is strict
    memory = state[5]["_hypothesis_invariant_memory"]
    assert memory["frames"] == 1
    assert memory["first_frame_token"] == "event239-11"


def test_post_peng_hypothesis_invariant_rejects_non_red_glyph_core():
    state = list(_post_peng_hypothesis_invariant_state())
    img = state[0].copy()
    unknown = state[1]["positions"]["top"][2]
    x, y, width, height = (
        int(unknown[key]) for key in ("x", "y", "w", "h")
    )
    img[
        y + int(height * 0.18):y + int(height * 0.93),
        x + int(width * 0.08):x + int(width * 0.72),
    ] = 128
    state[0] = img

    assert _post_peng_hypothesis_recovery(
        state,
        frame_token="non-red",
    ) is state[4]
    assert state[5]["_hypothesis_invariant_memory"] == {}


def test_post_peng_hypothesis_invariant_rejects_geometry_drift():
    state = list(_post_peng_hypothesis_invariant_state())
    hand = deepcopy(state[1])
    hand["positions"]["top"][2]["x"] -= 20
    state[1] = hand

    assert _post_peng_hypothesis_recovery(
        state,
        frame_token="geometry-drift",
    ) is state[4]
    assert state[5]["_hypothesis_invariant_memory"] == {}


def test_post_peng_hypothesis_invariant_rejects_action_divergence(
    monkeypatch,
):
    state = _post_peng_hypothesis_invariant_state()
    strict = state[4]
    original = auto_player.choose_strategy_discard_state

    def divergent_strategy(
        hand,
        pile_layouts,
        discard_piles,
        *,
        additional_pao_danger_codes=None,
    ):
        result = original(
            hand,
            pile_layouts,
            discard_piles,
            additional_pao_danger_codes=additional_pao_danger_codes,
        )
        if hand["top"][2][0] == "L2":
            return {
                **result,
                "code": "U7",
                "bottom_index": 2,
                "point": (656, 665),
                "confidence": 0.73,
            }
        return result

    monkeypatch.setattr(
        auto_player,
        "choose_strategy_discard_state",
        divergent_strategy,
    )

    assert _post_peng_hypothesis_recovery(
        state,
        frame_token="divergent",
    ) is strict
    assert state[5]["_hypothesis_invariant_memory"] == {}


def test_post_peng_hypothesis_invariant_keeps_click_confidence_gate():
    state = list(_post_peng_hypothesis_invariant_state())
    hand = deepcopy(state[1])
    hand["bottom"][0] = ("U5", 0.74)
    hand["codes"] = [
        code for code, _confidence in hand["top"] + hand["bottom"]
    ]
    state[1] = hand
    state[4] = choose_strategy_discard_state(
        hand,
        state[2],
        state[3],
    )

    assert _post_peng_hypothesis_recovery(
        state,
        frame_token="weak-click",
    ) is state[4]
    assert state[5]["_hypothesis_invariant_memory"] == {}


def test_recent_claim_floor_repairs_only_the_missing_meld_count():
    codes = "L1 L4 L5 U6 U7 U1 U3 U4 L5 U6 U7 U9".split()
    hand = {
        "top": [(code, 0.90) for code in codes[:5]],
        "bottom": [(code, 0.90) for code in codes[5:]],
        "codes": codes,
        "detected_count": 12,
        "positions": {
            "top": [],
            "bottom": [
                {"x": 250 + index * 80, "y": 620, "w": 80, "h": 90}
                for index in range(len(codes[5:]))
            ],
        },
    }
    pile_layouts = {
        seat: {"columns": [], "column_count": 0}
        for seat in ("self", "left", "top", "right")
    }
    discard_piles = {
        seat: {"tiles": [], "detected_count": 0, "recognized_count": 0}
        for seat in ("self", "left", "top", "right")
    }
    strict = choose_strategy_discard_state(
        hand, pile_layouts, discard_piles,
    )

    decision = auto_player.baseline_recent_claim_discard_fallback(
        hand,
        pile_layouts,
        discard_piles,
        strict,
        {
            "claim_action": "peng",
            "claim_event_id": 231,
            "discard_event_id": 232,
            "controller_epoch": "controller-a",
            "executed_at_epoch": 100.0,
            "prior_meld_tile_count": 0,
            "meld_tile_floor": 3,
            "group_floor": 1,
            "event_gap": 1,
        },
    )

    assert strict["status"] == "needs_review"
    assert strict["hand_quality"]["visible_total"] == 12
    assert decision["status"] == "recommendation"
    assert decision["decision_mode"] == "baseline_recent_claim_meld_floor"
    assert decision["base_decision_mode"] == "strict"
    assert decision["point"] is not None
    assert decision["hand_quality"]["visible_total"] == 15
    assert decision["recent_claim_inference"]["visual_meld_tile_count"] == 0
    assert (
        decision["recent_claim_inference"]["inferred_meld_tile_count"]
        == 3
    )


def test_recent_claim_floor_does_not_hide_an_unknown_closed_tile():
    codes = "L1 L4 L5 U6 U7 U1 U3 U4 L5 U6 U7 ?".split()
    hand = {
        "top": [(code, 0.90) for code in codes[:5]],
        "bottom": [(code, 0.90) for code in codes[5:]],
        "codes": codes,
        "detected_count": 12,
        "positions": {
            "top": [],
            "bottom": [
                {"x": 250 + index * 80, "y": 620, "w": 80, "h": 90}
                for index in range(len(codes[5:]))
            ],
        },
    }
    pile_layouts = {
        seat: {"columns": [], "column_count": 0}
        for seat in ("self", "left", "top", "right")
    }
    discard_piles = {
        seat: {"tiles": [], "detected_count": 0, "recognized_count": 0}
        for seat in ("self", "left", "top", "right")
    }
    strict = choose_strategy_discard_state(
        hand, pile_layouts, discard_piles,
    )

    decision = auto_player.baseline_recent_claim_discard_fallback(
        hand,
        pile_layouts,
        discard_piles,
        strict,
        {
            "meld_tile_floor": 3,
            "group_floor": 1,
        },
    )

    assert decision is strict
    assert decision["point"] is None
    assert len(decision["hand_quality"]["reasons"]) == 2


def test_clear_quad_columns_count_four_physical_cards_for_discard():
    codes = "U4 U5 L6 L8".split()
    hand = {
        "top": [],
        "bottom": [(code, 0.90) for code in codes],
        "codes": codes,
        "detected_count": len(codes),
        "positions": {
            "top": [],
            "bottom": [
                {"x": 370 + index * 82, "y": 619, "w": 82, "h": 93}
                for index in range(len(codes))
            ],
        },
    }
    pile_layouts = {
        seat: {"columns": [], "column_count": 0}
        for seat in ("self", "left", "top", "right")
    }
    pile_layouts["self"] = {
        "column_count": 3,
        "columns": [
            {"visible_slots": 4, "type_hint": "ti_or_pao"},
            {"visible_slots": 4, "type_hint": "pao"},
            {"visible_slots": 3, "type_hint": "kan_or_wei"},
        ],
    }
    discard_piles = {
        seat: {"tiles": [], "detected_count": 0, "recognized_count": 0}
        for seat in ("self", "left", "top", "right")
    }

    decision = choose_strategy_discard_state(hand, pile_layouts, discard_piles)

    assert decision["strategy_ready"] is True
    assert decision["decision_mode"] == "strict"
    assert decision["hand_quality"]["visible_total"] == 15
    assert decision["point"] is not None


def test_strategy_hand_accepts_proven_clear_quad_turn_at_sixteen():
    hand = {
        "top": [("L1", 0.90)] * 3,
        "bottom": [("U1", 0.90)] * 6,
        "detected_count": 9,
    }
    self_layout = {
        "columns": [
            {
                "visible_slots": 3,
                "type_hint": "triplet_occluded",
                "slots": [
                    {"state": "back"},
                    {"state": "back"},
                    {"state": "face"},
                ],
            },
            {
                "visible_slots": 4,
                "type_hint": "quad_unknown",
                "slots": [
                    {"state": "back"},
                    {"state": "back"},
                    {"state": "face"},
                    {"state": "face"},
                ],
            },
        ],
    }

    quality = strategy_hand_quality(hand, self_layout)

    assert quality["strategy_ready"] is True
    assert quality["visible_total"] == 16
    assert quality["proven_visible_quad_count"] == 1
    assert quality["proven_quad_turn"] is True


def test_strategy_hand_keeps_unproven_sixteen_tile_state_degraded():
    hand = {
        "top": [("L1", 0.90)] * 4,
        "bottom": [("U1", 0.90)] * 6,
        "detected_count": 10,
    }
    self_layout = {
        "columns": [
            {"visible_slots": 3, "type_hint": "peng", "slots": []},
            {"visible_slots": 3, "type_hint": "chi", "slots": []},
        ],
    }

    quality = strategy_hand_quality(hand, self_layout)

    assert quality["strategy_ready"] is False
    assert quality["visible_total"] == 16
    assert quality["proven_visible_quad_count"] == 0
    assert quality["proven_quad_turn"] is False
    assert quality["reasons"] == [
        "visible tile total is 16, expected 15",
    ]


def test_cycle4_proven_quad_turn_frames_replay_as_strict():
    fixture_dir = (
        Path(__file__).parent / "cv_fixtures" / "20260731-recognition"
    )
    cases = [
        ("cycle4-proven-quad-turn-v1-4-event14.png", "U3", (534, 665)),
        ("cycle4-proven-quad-turn-v1-4-event18.png", "U9", (656, 665)),
        ("cycle4-proven-quad-turn-v1-4-event51.png", "U3", (412, 665)),
        ("cycle4-proven-quad-turn-v1-6-event199.png", "L7", (575, 665)),
    ]

    for name, expected_code, expected_point in cases:
        img = auto_player.cv2.imread(str(fixture_dir / name))
        assert img is not None

        decision = auto_player.choose_strategy_discard(img)

        assert decision["status"] == "recommendation"
        assert decision["decision_mode"] == "strict"
        assert decision["strategy_ready"] is True
        assert decision["hand_quality"]["visible_total"] == 16
        assert decision["hand_quality"]["proven_quad_turn"] is True
        assert decision["code"] == expected_code
        assert decision["point"] == expected_point


def test_pointer_occluded_quad_hint_counts_as_triplet():
    hand = {
        "top": [("L1", 0.90)] * 3,
        "bottom": [("U1", 0.90)] * 6,
        "detected_count": 9,
    }
    self_layout = {
        "columns": [
            {
                "visible_slots": 4,
                "type_hint": "quad_unknown",
                "slots": [
                    {"state": "back"},
                    {"state": "occluded"},
                    {"state": "face"},
                    {"state": "face"},
                ],
            },
            {"visible_slots": 3, "type_hint": "peng", "slots": []},
        ],
    }

    quality = strategy_hand_quality(hand, self_layout)

    assert quality["strategy_ready"] is True
    assert quality["visible_total"] == 15
    assert quality["inferred_occluded_quad_count"] == 0


def test_complete_hand_infers_one_real_quad_under_pointer():
    hand = {
        "top": [("L1", 0.90)] * 2,
        "bottom": [("U1", 0.90)] * 6,
        "detected_count": 8,
    }
    covered = {
        "visible_slots": 4,
        "type_hint": "quad_unknown",
        "slots": [
            {"state": "back"},
            {"state": "occluded"},
            {"state": "face"},
            {"state": "face"},
        ],
    }
    self_layout = {"columns": [covered, dict(covered)]}

    quality = strategy_hand_quality(hand, self_layout)

    assert quality["strategy_ready"] is True
    assert quality["visible_total"] == 15
    assert quality["meld_tile_count"] == 7
    assert quality["ambiguous_quad_count"] == 2
    assert quality["inferred_occluded_quad_count"] == 1


def test_baseline_pauses_while_room_manager_owns_navigation(tmp_path):
    state = tmp_path / "room-manager.json"
    state.write_text('{"stage":"joining"}', encoding="utf-8")
    assert not auto_player.room_manager_allows_gameplay(state)

    state.write_text('{"stage":"monitoring"}', encoding="utf-8")
    assert auto_player.room_manager_allows_gameplay(state)


def test_peng_only_when_unique_pair_strictly_improves_shanten():
    improving = "L1 L1 L2 L3 L4 L5 L6 L7 U2 U3 U4 U5 U6 U8".split()
    tenpai = "L1 L1 L2 L3 L4 L5 L6 L7 L8 L9 L10 U2 U3 U4".split()

    decision = evaluate_peng_claim(improving)
    assert {
        key: decision[key]
        for key in (
            "take",
            "tile",
            "shanten_before",
            "shanten_after",
            "draw_analysis",
            "reason",
        )
    } == {
        "take": True,
        "tile": "L1",
        "shanten_before": 2,
        "shanten_after": 1,
        "draw_analysis": "complete",
        "reason": "unique pair and peng strictly improves shanten",
    }
    assert decision["post_claim_discard"] == "U8"
    assert decision["post_claim_discard_options"][0]["rank"] == 1
    assert evaluate_peng_claim(tenpai)["take"] is False


def test_peng_passes_when_pair_identity_is_ambiguous():
    decision = evaluate_peng_claim("L1 L1 L2 L2 L3 L4 L5 L6".split())

    assert decision["take"] is False
    assert decision["tile"] is None


def test_peng_uses_offered_tile_when_hand_has_other_pairs():
    hand = "L1 L1 L2 L2 L3 L4 L5 L6 L7 U3 U4 U5 U8 U9".split()

    decision = evaluate_peng_claim(hand, "L1")

    assert decision["tile"] == "L1"


def test_existing_melds_reduce_discard_shanten():
    hand = "L1 L2 L3 L4 L5 L6 L7 L8 L9".split()
    bottom = "L7 L8 L9".split()

    without_melds = rank_discard_codes(hand, bottom)
    with_two_melds = rank_discard_codes(
        hand, bottom, meld_types=["wei", "kan_or_wei"],
    )

    assert min(row["shanten_after"] for row in with_two_melds) < min(
        row["shanten_after"] for row in without_melds
    )


def test_chi_only_when_unique_option_strictly_improves_shanten():
    hand = "L1 L2 L6 L6 L7 L8 L9 L10 U1 U3 U4 U5 U8 U9".split()
    decision = evaluate_chi_claim(hand, "L3")

    assert decision["option_count"] == 1
    assert decision["support_tiles"] == ["L1", "L2"]
    assert decision["shanten_after"] < decision["shanten_before"]
    assert decision["take"] is True


def test_chi_takes_the_best_of_multiple_support_pairs():
    hand = "L1 L2 L4 L6 L6 L7 L8 L9 U1 U3 U4 U5 U8 U9".split()
    decision = evaluate_chi_claim(hand, "L3")

    assert decision["take"] is True
    assert decision["option_count"] == 2
    assert decision["shanten_after"] < decision["shanten_before"]


def test_claims_need_current_frame_offered_tile():
    hand = {
        "top": [("L1", 0.9)] * 5,
        "bottom": [("L2", 0.9)] * 9,
        "detected_count": 14,
        "top_occluded": False,
    }
    self_layout = {"columns": []}

    chi = auto_player.choose_chi_response_state(hand, self_layout)
    peng = auto_player.choose_peng_response_state(hand, self_layout)

    assert chi["status"] == "needs_review"
    assert chi["offered_tile"] is None
    assert peng["status"] == "needs_review"
    assert peng["tile"] is None


def test_response_frame_is_read_once_and_offered_tile_reaches_both_claims(
    monkeypatch,
):
    calls = []
    hand = {
        "top": [("L1", 0.9)] * 5,
        "bottom": [("L2", 0.9)] * 9,
        "detected_count": 14,
        "top_occluded": False,
    }
    self_layout = {"columns": []}
    monkeypatch.setattr(
        auto_player.hand_reader,
        "load_templates",
        lambda: "templates",
    )
    monkeypatch.setattr(
        auto_player.hand_reader,
        "read_hand_image",
        lambda image, templates, action_bar: (
            calls.append(("hand", templates, action_bar)) or hand
        ),
    )
    monkeypatch.setattr(
        auto_player,
        "detect_meld_pile_layouts",
        lambda image, templates: (
            calls.append(("melds", templates)) or {"self": self_layout}
        ),
    )
    monkeypatch.setattr(
        auto_player,
        "detect_response_offered_tile",
        lambda image, templates: (
            calls.append(("offered", templates))
            or {"visible": True, "code": "U6", "confidence": 0.91}
        ),
    )
    monkeypatch.setattr(
        auto_player,
        "choose_peng_response_state",
        lambda recognized, layout, offered: {
            "take": True,
            "tile": offered,
        },
    )
    monkeypatch.setattr(
        auto_player,
        "choose_chi_response_state",
        lambda recognized, layout, offered: {
            "take": False,
            "offered_tile": offered,
        },
    )

    peng, chi, offered = auto_player.recognize_response_decisions(
        np.zeros((720, 1280, 3), dtype=np.uint8),
        chi_visible=True,
        peng_visible=True,
    )

    assert calls == [
        ("hand", "templates", True),
        ("melds", "templates"),
        ("offered", "templates"),
    ]
    assert peng == {"take": True, "tile": "U6"}
    assert chi == {"take": False, "offered_tile": "U6"}
    assert offered["code"] == "U6"


def test_unknown_offered_tile_is_rejected_before_engine_parsing():
    hand = {
        "top": [("L1", 0.9)] * 5,
        "bottom": [("L2", 0.9)] * 9,
        "detected_count": 14,
        "top_occluded": False,
    }
    self_layout = {"columns": []}

    chi = auto_player.choose_chi_response_state(hand, self_layout, "?")
    peng = auto_player.choose_peng_response_state(hand, self_layout, "?")

    assert chi["status"] == "needs_review"
    assert chi["offered_tile"] is None
    assert peng["status"] == "needs_review"
    assert peng["tile"] is None
    assert evaluate_chi_claim(["L1"], "?") == {
        "take": False,
        "offered_tile": None,
        "reason": "offered tile unknown",
    }
    assert evaluate_peng_claim(["L1", "L1"], "?") == {
        "take": False,
        "tile": None,
        "reason": "offered tile is invalid",
    }


def test_controller_fast_action_defers_claim_window_to_full_recognition():
    state = {
        "actions": {
            "chi_button": True,
            "peng_button": True,
            "pass_button": True,
        },
    }

    action = auto_player.controller_fast_action("V1-6", state)

    assert action is None


def test_controller_fast_action_prioritizes_round_confirm():
    state = {
        "actions": {
            "confirm_button": True,
            "ready": True,
        },
    }

    action = auto_player.controller_fast_action("V1-5", state)

    assert action == ("confirm", "tapfast V1-5 1185 675")


def test_controller_fast_action_confirms_wufu_baojing_at_registered_point():
    state = {"actions": {"baojing_confirm": True}}

    assert auto_player.controller_fast_action("V1-7", state) == (
        "baojing-confirm",
        "tapfast V1-7 820 440",
    )


def test_controller_fast_action_relaunches_game_from_android_home():
    state = {"actions": {"android_home": True}}

    action = auto_player.controller_fast_action("V1-5", state)

    assert action == ("launch-game", "tapfast V1-5 270 530")


def test_controller_fast_action_never_clicks_marketing_popups():
    for popup in ("promotion_popup", "welfare_popup"):
        state = {
            "actions": {
                popup: True,
                "ready": True,
                "center_popup_confirm": True,
            },
        }

        assert auto_player.controller_fast_action("V1-6", state) is None


def test_live_fast_path_blocks_marketing_device_without_full_read(
    tmp_path, monkeypatch,
):
    live = tmp_path / "live.json"
    monkeypatch.setattr(auto_player, "LIVE_STATE", live)
    monkeypatch.setattr(auto_player, "command_pending", lambda: False)
    monkeypatch.setattr(
        auto_player,
        "write_command",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("marketing popups must never be clicked")
        ),
    )
    decision_devices = ["stale"]
    for popup in ("promotion_popup", "welfare_popup"):
        live.write_text(json.dumps({
            "devices": {
                "V1-6": {
                    "urgency": "discard",
                    "actions": {
                        popup: True,
                        "discard_guide": True,
                        "ready": True,
                    },
                },
            },
        }), encoding="utf-8")

        result = auto_player.act_from_live_state(
            {},
            devices=["V1-6"],
            decision_devices=decision_devices,
        )

        assert result == "fast-locked"
        assert decision_devices == []


def test_slow_path_marks_welfare_popup_restart_only(monkeypatch):
    frame = Path("welfare-popup.png")
    detection = Detection(
        device="V1-4",
        frame=frame,
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=True,
        has_player_info_popup=False,
        has_popup_confirm=True,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=True,
        has_hu=False,
        has_pass=False,
        can_discard=True,
        discard_point=(500, 665),
        discard_decision={"code": "U5"},
    )
    monkeypatch.setattr(auto_player, "command_pending", lambda: False)
    monkeypatch.setattr(auto_player, "latest_frame", lambda *_a, **_k: frame)
    monkeypatch.setattr(auto_player, "detect", lambda *_a, **_k: detection)
    monkeypatch.setattr(auto_player, "collect_frame", lambda *_a, **_k: None)
    monkeypatch.setattr(
        auto_player,
        "write_command",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("marketing popups must never be clicked")
        ),
    )

    result = auto_player.act_once({}, devices=["V1-4"])

    assert result == "V1-4: marketing-popup-restart-only"


def test_live_fast_path_requests_full_read_for_discard_and_response(
    tmp_path, monkeypatch,
):
    live = tmp_path / "live.json"
    monkeypatch.setattr(auto_player, "LIVE_STATE", live)
    monkeypatch.setattr(auto_player, "command_pending", lambda: False)
    payload = {
        "devices": {
            "V1-5": {"urgency": "idle", "actions": {}},
        },
    }
    live.write_text(json.dumps(payload), encoding="utf-8")

    assert auto_player.act_from_live_state({}, devices=["V1-5"]) == "passive"

    payload["devices"]["V1-5"]["urgency"] = "discard"
    live.write_text(json.dumps(payload), encoding="utf-8")
    assert auto_player.act_from_live_state(
        {}, devices=["V1-5"],
    ) == "decision-needed"

    payload["devices"]["V1-5"].update({
        "urgency": "response",
        "actions": {
            "chi_button": True,
            "peng_button": True,
            "pass_button": True,
        },
    })
    live.write_text(json.dumps(payload), encoding="utf-8")
    assert auto_player.act_from_live_state(
        {}, devices=["V1-5"],
    ) == "decision-needed"


def test_live_fast_path_scopes_full_read_to_active_device(
    tmp_path, monkeypatch,
):
    live = tmp_path / "live.json"
    monkeypatch.setattr(auto_player, "LIVE_STATE", live)
    monkeypatch.setattr(auto_player, "command_pending", lambda: False)
    live.write_text(json.dumps({
        "devices": {
            "V1-4": {
                "urgency": "discard",
                "actions": {"discard_guide": True},
            },
            "V1-6": {"urgency": "idle", "actions": {}},
            "V1-7": {"urgency": "transition", "actions": {"dealing": True}},
        },
    }), encoding="utf-8")
    decision_devices = ["stale-device"]

    result = auto_player.act_from_live_state(
        {},
        devices=["V1-4", "V1-6", "V1-7"],
        decision_devices=decision_devices,
    )

    assert result == "decision-needed"
    assert decision_devices == ["V1-4"]


def test_live_fast_path_preserves_simultaneous_decision_devices(
    tmp_path, monkeypatch,
):
    live = tmp_path / "live.json"
    monkeypatch.setattr(auto_player, "LIVE_STATE", live)
    monkeypatch.setattr(auto_player, "command_pending", lambda: False)
    live.write_text(json.dumps({
        "devices": {
            "V1-4": {
                "urgency": "response",
                "actions": {"pass_button": True},
            },
            "V1-6": {"urgency": "idle", "actions": {}},
            "V1-7": {
                "urgency": "response",
                "actions": {"peng_button": True, "pass_button": True},
            },
        },
    }), encoding="utf-8")
    decision_devices = []

    result = auto_player.act_from_live_state(
        {},
        devices=["V1-4", "V1-6", "V1-7"],
        decision_devices=decision_devices,
    )

    assert result == "decision-needed"
    assert decision_devices == ["V1-4", "V1-7"]


def test_current_action_event_id_requires_visible_fresh_action(
    tmp_path, monkeypatch,
):
    live = tmp_path / "live.json"
    monkeypatch.setattr(auto_player, "LIVE_STATE", live)
    payload = {
        "event_id": 77,
        "devices": {
            "V1-6": {"actions": {"discard_guide": True}},
        },
    }
    live.write_text(json.dumps(payload), encoding="utf-8")

    assert auto_player.current_action_event_id(
        "V1-6", "discard_guide",
    ) == 77
    payload["devices"]["V1-6"]["actions"]["discard_guide"] = False
    live.write_text(json.dumps(payload), encoding="utf-8")
    assert auto_player.current_action_event_id(
        "V1-6", "discard_guide",
    ) is None


def test_current_action_event_id_prefers_device_local_identity(
    tmp_path, monkeypatch,
):
    live = tmp_path / "live.json"
    monkeypatch.setattr(auto_player, "LIVE_STATE", live)
    live.write_text(
        json.dumps({
            "event_id": 77,
            "devices": {
                "V1-6": {
                    "action_event_id": 12,
                    "actions": {"discard_guide": True},
                },
            },
        }),
        encoding="utf-8",
    )

    assert auto_player.current_action_event_id(
        "V1-6", "discard_guide",
    ) == 12


def test_discard_command_is_bound_to_current_action_event(monkeypatch):
    frame = Path("discard-event-bound.png")
    detection = Detection(
        device="V1-6",
        frame=frame,
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=False,
        can_discard=True,
        discard_point=(400, 665),
        discard_decision={"code": "U3"},
        discard_turn_signature="turn-77",
        action_event_id=77,
        controller_epoch="controller-a",
    )
    written = []
    monkeypatch.setattr(auto_player, "command_pending", lambda: False)
    monkeypatch.setattr(
        auto_player, "latest_frame",
        lambda device, max_age: frame if device == "V1-6" else None,
    )
    monkeypatch.setattr(auto_player, "detect", lambda device, path: detection)
    monkeypatch.setattr(auto_player, "collect_frame", lambda *args: None)
    monkeypatch.setattr(auto_player, "write_discard_decision", lambda *args: None)
    monkeypatch.setattr(
        auto_player, "current_visible_event_identity",
        lambda device, actions, max_age=5.0: ("controller-a", 77),
    )
    monkeypatch.setattr(
        auto_player,
        "write_command",
        lambda name, lines: written.append((name, lines)),
    )

    result = auto_player.act_once(
        {},
        set(),
        {},
        devices=["V1-6"],
        allow_discard=True,
    )

    assert result == "V1-6: discard U3 from 400,665"
    assert written == [
        (
            "v1-6-auto-discard",
            [
                "swipeactionfast V1-6 discard_guide 77 "
                "400 665 400 350 450",
            ],
        ),
    ]


def test_response_command_is_event_bound_and_persistently_idempotent(
    tmp_path, monkeypatch,
):
    current = {"frame": Path("pass-event-a.png"), "event_id": 91}
    base = Detection(
        device="V1-6",
        frame=current["frame"],
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=True,
        can_discard=False,
        discard_point=None,
        discard_decision=None,
        action_event_id=91,
        controller_epoch="controller-a",
        state_signature="response-window-a",
    )
    written = []
    monkeypatch.setattr(auto_player, "command_pending", lambda: False)
    monkeypatch.setattr(
        auto_player, "latest_frame",
        lambda device, max_age: (
            current["frame"] if device == "V1-6" else None
        ),
    )
    monkeypatch.setattr(
        auto_player,
        "detect",
        lambda device, path: replace(
            base,
            frame=path,
            action_event_id=current["event_id"],
        ),
    )
    monkeypatch.setattr(auto_player, "collect_frame", lambda *args: None)
    monkeypatch.setattr(auto_player, "write_action_decision", lambda *args: None)
    monkeypatch.setattr(
        auto_player,
        "current_visible_event_identity",
        lambda device, actions, max_age=5.0: (
            "controller-a", current["event_id"],
        ),
    )
    monkeypatch.setattr(
        auto_player,
        "write_command",
        lambda name, lines: written.append((name, lines)),
    )
    trace = tmp_path / "baseline-trace.ndjson"
    metrics = tmp_path / "baseline-metrics.json"
    journal = auto_player.BaselineExecutionJournal.load(trace, metrics)

    result = auto_player.act_once(
        {},
        set(),
        {},
        devices=["V1-6"],
        journal=journal,
    )

    assert result == "V1-6: pass"
    assert written == [(
        "v1-6-auto-pass",
        ["tapactioneventfast V1-6 pass_button 91 1145 437"],
    )]

    current["frame"] = Path("pass-event-b.png")
    current["event_id"] = 91
    restarted = auto_player.BaselineExecutionJournal.load(trace, metrics)
    result = auto_player.act_once(
        {},
        set(),
        {},
        devices=["V1-6"],
        journal=restarted,
    )

    assert result == "V1-6: duplicate response suppressed"
    assert len(written) == 1
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    assert payload["devices"]["V1-6"]["queued_by_action"] == {"pass": 1}
    assert payload["devices"]["V1-6"]["suppressed_duplicate_events"] == 1


def test_same_visible_event_gets_one_guarded_retry_after_timeout(
    tmp_path,
    monkeypatch,
):
    clock = {"now": 1000.0}
    current = {
        "frame": Path("pass-retry-a.png"),
        "state_signature": "response-window-a",
    }
    base = Detection(
        device="V1-6",
        frame=current["frame"],
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=True,
        can_discard=False,
        discard_point=None,
        discard_decision=None,
        action_event_id=91,
        controller_epoch="controller-a",
        state_signature="response-window-a",
    )
    written = []
    monkeypatch.setattr(auto_player.time, "time", lambda: clock["now"])
    commands = tmp_path / "commands"
    commands.mkdir()
    monkeypatch.setattr(auto_player, "COMMANDS", commands)
    monkeypatch.setattr(auto_player, "command_pending", lambda: False)
    monkeypatch.setattr(
        auto_player,
        "latest_frame",
        lambda device, max_age: (
            current["frame"] if device == "V1-6" else None
        ),
    )
    monkeypatch.setattr(
        auto_player,
        "detect",
        lambda device, path: replace(
            base,
            frame=path,
            state_signature=current["state_signature"],
        ),
    )
    monkeypatch.setattr(auto_player, "collect_frame", lambda *args: None)
    monkeypatch.setattr(auto_player, "write_action_decision", lambda *args: None)
    monkeypatch.setattr(
        auto_player,
        "current_visible_event_identity",
        lambda device, actions, max_age=5.0: ("controller-a", 91),
    )
    def write_retry_command(name, lines):
        written.append((name, lines))
        return commands / f"{len(written):04d}-{name}.cmd"

    monkeypatch.setattr(auto_player, "write_command", write_retry_command)
    trace = tmp_path / "baseline-trace.ndjson"
    metrics = tmp_path / "baseline-metrics.json"
    journal = auto_player.BaselineExecutionJournal.load(trace, metrics)
    cooldown = {}
    acted_frames = set()
    action_states = {}

    first = auto_player.act_once(
        cooldown,
        acted_frames,
        action_states,
        devices=["V1-6"],
        journal=journal,
    )
    assert first == "V1-6: pass"
    assert len(written) == 1
    pending = journal.pending_actions["V1-6"]
    _write_transport_receipt(
        commands,
        Path(pending["command_file"]),
        pending["command"],
        completed_at=clock["now"] + 0.1,
    )

    clock["now"] += 5.0
    current["frame"] = Path("pass-retry-b.png")
    before_timeout = auto_player.act_once(
        cooldown,
        acted_frames,
        action_states,
        devices=["V1-6"],
        journal=journal,
    )
    assert before_timeout == "idle"
    assert len(written) == 1

    clock["now"] += 6.0
    current["frame"] = Path("pass-retry-c.png")
    current["state_signature"] = "response-window-animated"
    retry = auto_player.act_once(
        cooldown,
        acted_frames,
        action_states,
        devices=["V1-6"],
        journal=journal,
    )
    assert retry == "V1-6: pass"
    assert len(written) == 2
    assert written[0] == written[1]

    clock["now"] += 20.0
    current["frame"] = Path("pass-retry-d.png")
    after_retry = auto_player.act_once(
        cooldown,
        acted_frames,
        action_states,
        devices=["V1-6"],
        journal=journal,
    )
    assert after_retry == "idle"
    assert len(written) == 2

    records = [
        json.loads(line)
        for line in trace.read_text(encoding="utf-8").splitlines()
    ]
    assert [record["status"] for record in records] == [
        "queued",
        "retry_queued",
    ]
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    device_metrics = payload["devices"]["V1-6"]
    assert device_metrics["queued"] == 1
    assert device_metrics["queued_by_action"] == {"pass": 1}
    assert device_metrics["guarded_retries"] == 1
    assert device_metrics["guarded_retries_by_action"] == {"pass": 1}

    restarted = auto_player.BaselineExecutionJournal.load(trace, metrics)
    assert restarted.retry_due(base, 91, "pass", now=clock["now"]) is False


def test_guarded_choice_retry_requires_the_exact_same_command(
    tmp_path,
    monkeypatch,
):
    clock = {"now": 2000.0}
    monkeypatch.setattr(auto_player.time, "time", lambda: clock["now"])
    choice = Detection(
        device="V1-6",
        frame=Path("choice-a.png"),
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=False,
        can_discard=False,
        discard_point=None,
        discard_decision=None,
        has_chi_choice=True,
        chi_choice_decision={
            "status": "recommendation",
            "selected_index": 0,
            "point": [557, 410],
            "offered_tile": "U9",
        },
        action_event_id=308,
        controller_epoch="controller-a",
        state_signature="choice-window-a",
    )
    command = "tapchoiceeventfast V1-6 chi_choice_popup 308 557 410"
    journal = auto_player.BaselineExecutionJournal.load(
        tmp_path / "choice-trace.ndjson",
        tmp_path / "choice-metrics.json",
    )
    commands = tmp_path / "commands"
    commands.mkdir()
    monkeypatch.setattr(auto_player, "COMMANDS", commands)
    command_file = commands / "2000-choice.cmd"
    journal.record_queued(
        choice,
        event_id=308,
        action="chi_choice",
        command=command,
        sample=None,
        command_file=command_file,
    )
    _write_transport_receipt(
        commands,
        command_file,
        command,
        completed_at=clock["now"] + 0.1,
    )
    clock["now"] += auto_player.BASELINE_ACTION_RETRY_SECONDS + 1

    animated = replace(
        choice,
        frame=Path("choice-b.png"),
        state_signature="choice-window-animated",
    )
    changed_option = replace(
        animated,
        chi_choice_decision={
            **animated.chi_choice_decision,
            "selected_index": 1,
            "point": [637, 410],
        },
    )

    assert journal.retry_due(
        animated,
        308,
        "chi_choice",
        now=clock["now"],
    ) is True
    assert journal.retry_due(
        changed_option,
        308,
        "chi_choice",
        now=clock["now"],
    ) is False


def test_persistent_discard_allows_one_receipted_fresh_frame_retry(
    tmp_path,
    monkeypatch,
):
    clock = {"now": 1000.0}
    monkeypatch.setattr(auto_player.time, "time", lambda: clock["now"])
    detection = Detection(
        device="V1-6",
        frame=Path("discard-retry.png"),
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=False,
        can_discard=True,
        discard_point=(412, 665),
        discard_decision={"status": "recommendation", "code": "L3"},
        action_event_id=91,
        controller_epoch="controller-a",
        state_signature="discard-guide-a",
        discard_turn_signature="discard-turn-a",
        is_game_table=True,
    )
    journal = auto_player.BaselineExecutionJournal.load(
        tmp_path / "discard-trace.ndjson",
        tmp_path / "discard-metrics.json",
    )
    command = auto_player.execution_command_line(detection, "discard", 91)
    assert command is not None
    commands = tmp_path / "commands"
    done = commands / "done"
    done.mkdir(parents=True)
    monkeypatch.setattr(auto_player, "COMMANDS", commands)
    first_command_file = commands / "1000-discard.cmd"
    journal.record_queued(
        detection,
        event_id=91,
        action="discard",
        command=command,
        sample=None,
        command_file=first_command_file,
    )

    first_retry_at = clock["now"] + auto_player.BASELINE_ACTION_RETRY_SECONDS + 1
    clock["now"] = first_retry_at
    fresh = replace(detection, frame=Path("discard-retry-fresh.png"))
    assert journal.retry_due(fresh, 91, "discard", now=first_retry_at) is False
    (commands.parent / "command-receipts.json").write_text(
        json.dumps({
            "receipts": {first_command_file.name: {
                "status": "accepted",
                "completed_at_epoch": 1000.2,
                "records": [{
                    "command": command,
                    "accepted": True,
                }],
            }},
        }),
        encoding="utf-8",
    )
    assert journal.retry_due(
        detection, 91, "discard", now=first_retry_at,
    ) is False
    assert journal.retry_due(
        fresh, 91, "discard", now=first_retry_at,
    ) is True
    second_command_file = commands / "1011-discard.cmd"
    journal.record_queued(
        fresh,
        event_id=91,
        action="discard",
        command=command,
        sample=None,
        command_file=second_command_file,
    )
    (commands.parent / "command-receipts.json").write_text(
        json.dumps({
            "receipts": {second_command_file.name: {
                "status": "accepted",
                "completed_at_epoch": 1011.2,
                "records": [{
                    "command": command,
                    "accepted": True,
                }],
            }},
        }),
        encoding="utf-8",
    )
    second_retry_at = clock["now"] + auto_player.BASELINE_ACTION_RETRY_SECONDS + 1
    clock["now"] = second_retry_at
    assert journal.retry_due(
        replace(fresh, frame=Path("discard-retry-later.png")),
        91,
        "discard",
        now=second_retry_at,
    ) is False


def test_pending_action_confirms_when_controller_event_advances(
    tmp_path,
    monkeypatch,
):
    clock = {"now": 1000.0}
    monkeypatch.setattr(auto_player.time, "time", lambda: clock["now"])
    commands = tmp_path / "commands"
    done = commands / "done"
    done.mkdir(parents=True)
    monkeypatch.setattr(auto_player, "COMMANDS", commands)
    detection = Detection(
        device="V1-6",
        frame=Path("discard-queued.png"),
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=False,
        can_discard=True,
        discard_point=(412, 665),
        discard_decision={"status": "recommendation", "code": "L3"},
        action_event_id=91,
        controller_epoch="controller-a",
        discard_turn_signature="discard-turn-a",
        is_game_table=True,
    )
    command = auto_player.execution_command_line(detection, "discard", 91)
    command_file = commands / "1000-discard.cmd"
    journal = auto_player.BaselineExecutionJournal.load(
        tmp_path / "discard-trace.ndjson",
        tmp_path / "discard-metrics.json",
    )
    journal.record_queued(
        detection,
        event_id=91,
        action="discard",
        command=command,
        sample=None,
        command_file=command_file,
    )
    (commands.parent / "command-receipts.json").write_text(
        json.dumps({
            "receipts": {command_file.name: {
                "status": "accepted",
                "completed_at_epoch": 1000.2,
                "records": [{"command": command, "accepted": True}],
            }},
        }),
        encoding="utf-8",
    )

    clock["now"] = 1001.0
    advanced = replace(
        detection,
        frame=Path("next-action.png"),
        can_discard=False,
        discard_point=None,
        action_event_id=92,
    )
    journal.observe_detection(advanced, None, now=clock["now"])

    assert journal.pending_actions == {}
    records = [
        json.loads(line)
        for line in journal.trace_path.read_text(encoding="utf-8").splitlines()
    ]
    assert records[-1]["status"] == "confirmed"
    assert records[-1]["transport_status"] == "accepted"
    assert records[-1]["confirmation_basis"] == "action_event_advanced"
    reloaded = auto_player.BaselineExecutionJournal.load(
        journal.trace_path,
        journal.metrics_path,
    )
    assert reloaded.pending_actions == {}


def test_pending_action_state_stays_bounded_over_ten_thousand_actions(
    tmp_path,
    monkeypatch,
):
    clock = {"now": 1000.0}
    monkeypatch.setattr(auto_player.time, "time", lambda: clock["now"])
    monkeypatch.setattr(auto_player, "MAX_TRACKED_EXECUTION_EVENTS", 64)
    journal = auto_player.BaselineExecutionJournal.load(
        tmp_path / "scale-trace.ndjson",
        tmp_path / "scale-metrics.json",
    )
    real_flush = journal.flush
    monkeypatch.setattr(journal, "flush", lambda *, force: None)
    real_path_open = Path.open

    def open_without_scale_trace(path, *args, **kwargs):
        if path == journal.trace_path:
            return io.StringIO()
        return real_path_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_without_scale_trace)
    devices = auto_player.BASELINE_DEVICES

    for index in range(10_000):
        device = devices[index % len(devices)]
        event_id = index + 1
        detection = Detection(
            device=device,
            frame=Path(f"frame-{index}.png"),
            has_system_settings=False,
            has_permission=False,
            has_final_score=False,
            has_welfare_popup=False,
            has_player_info_popup=False,
            has_popup_confirm=False,
            has_submit_selected=False,
            has_confirm=False,
            has_ready=False,
            has_hu=False,
            has_pass=True,
            can_discard=False,
            discard_point=None,
            discard_decision=None,
            action_event_id=event_id,
            controller_epoch="scale-controller",
            is_game_table=True,
        )
        command = (
            f"tapactioneventfast {device} pass_button "
            f"{event_id} 1145 437"
        )
        clock["now"] += 0.001
        journal.record_queued(
            detection,
            event_id=event_id,
            action="pass",
            command=command,
            sample=None,
            command_file=Path(f"{event_id}.cmd"),
        )

    monkeypatch.setattr(journal, "flush", real_flush)
    journal.flush(force=True)
    payload = json.loads(journal.metrics_path.read_text(encoding="utf-8"))
    assert set(journal.pending_actions) == set(devices)
    assert len(journal.executed_events) <= 64
    assert len(journal.executed_event_last_at) <= 64
    assert len(journal.executed_event_commands) <= 64
    assert len(payload["pending_action_state"]) == len(devices)
    assert "action_transactions" not in payload
    assert "response_episode_state" not in payload
    assert journal.metrics_path.stat().st_size < 20_000


def test_response_episode_allows_one_retry_across_event_id_churn(
    tmp_path,
    monkeypatch,
):
    clock = {"now": 1000.0}
    monkeypatch.setattr(auto_player.time, "time", lambda: clock["now"])
    commands = tmp_path / "commands"
    commands.mkdir()
    monkeypatch.setattr(auto_player, "COMMANDS", commands)
    first = Detection(
        device="V1-7",
        frame=Path("chi-event-407.png"),
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=True,
        can_discard=False,
        discard_point=None,
        discard_decision=None,
        has_chi=True,
        chi_decision={
            "take": True,
            "offered_tile": "L8",
            "support_tiles": ["L6", "L7"],
        },
        action_event_id=407,
        controller_epoch="controller-a",
        state_signature="response-window-a",
        is_game_table=True,
    )
    trace = tmp_path / "response-episode-trace.ndjson"
    metrics = tmp_path / "response-episode-metrics.json"
    journal = auto_player.BaselineExecutionJournal.load(trace, metrics)
    journal.record_queued(
        first,
        event_id=407,
        action="chi",
        command="tapactioneventfast V1-7 chi_button 407 715 431",
        sample=None,
        command_file=commands / "1000-chi.cmd",
    )
    _write_transport_receipt(
        commands,
        commands / "1000-chi.cmd",
        "tapactioneventfast V1-7 chi_button 407 715 431",
        completed_at=1000.1,
    )

    clock["now"] += 5.0
    event_409 = replace(
        first,
        frame=Path("chi-event-409.png"),
        action_event_id=409,
        state_signature="response-window-b",
    )
    assert journal.contains(
        "V1-7",
        409,
        "chi",
        detection=event_409,
        now=clock["now"],
    )

    clock["now"] += 6.0
    assert not journal.contains(
        "V1-7",
        409,
        "chi",
        detection=event_409,
        now=clock["now"],
    )
    journal.record_queued(
        event_409,
        event_id=409,
        action="chi",
        command="tapactioneventfast V1-7 chi_button 409 715 431",
        sample=None,
    )

    clock["now"] += 20.0
    event_411 = replace(
        event_409,
        frame=Path("chi-event-411.png"),
        action_event_id=411,
        state_signature="response-window-c",
    )
    assert journal.contains(
        "V1-7",
        411,
        "chi",
        detection=event_411,
        now=clock["now"],
    )
    assert journal.contains(
        "V1-7",
        411,
        "pass",
        detection=replace(
            event_411,
            has_chi=False,
            chi_decision=None,
        ),
        now=clock["now"],
    )

    restarted = auto_player.BaselineExecutionJournal.load(trace, metrics)
    assert restarted.contains(
        "V1-7",
        411,
        "chi",
        detection=event_411,
        now=clock["now"],
    )

    idle = replace(
        event_411,
        frame=Path("idle-a.png"),
        has_chi=False,
        has_pass=False,
        chi_decision=None,
        action_event_id=None,
    )
    restarted.observe_detection(idle, None, now=clock["now"])
    clock["now"] += auto_player.RESPONSE_EPISODE_CLEAR_SECONDS + 0.1
    restarted.observe_detection(
        replace(idle, frame=Path("idle-b.png")),
        None,
        now=clock["now"],
    )

    next_response = replace(
        first,
        frame=Path("chi-event-420.png"),
        action_event_id=420,
        state_signature="response-window-next",
    )
    assert not restarted.contains(
        "V1-7",
        420,
        "chi",
        detection=next_response,
        now=clock["now"],
    )

    records = [
        json.loads(line)
        for line in trace.read_text(encoding="utf-8").splitlines()
    ]
    attempts = [
        record for record in records
        if record["status"] in {"queued", "retry_queued"}
    ]
    assert [record["status"] for record in attempts] == [
        "queued",
        "retry_queued",
    ]
    assert [record["response_episode_attempt"] for record in attempts] == [
        1,
        2,
    ]
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    device_metrics = payload["devices"]["V1-7"]
    assert device_metrics["queued_by_action"] == {"chi": 1}
    assert device_metrics["guarded_retries_by_action"] == {"chi": 1}
    assert payload["pending_action_state"] == {}


def test_missing_receipt_stays_pending_and_allows_one_churned_event_retry(
    tmp_path,
    monkeypatch,
):
    clock = {"now": 1000.0}
    monkeypatch.setattr(auto_player.time, "time", lambda: clock["now"])
    commands = tmp_path / "commands"
    commands.mkdir()
    monkeypatch.setattr(auto_player, "COMMANDS", commands)
    first = _recent_claim_detection(event_id=42)
    command = "tapactioneventfast V1-6 peng_button 42 860 431"
    command_file = commands / "1000-peng.cmd"
    journal = auto_player.BaselineExecutionJournal.load(
        tmp_path / "missing-receipt-trace.ndjson",
        tmp_path / "missing-receipt-metrics.json",
    )
    journal.record_queued(
        first,
        event_id=42,
        action="peng",
        command=command,
        sample=None,
        command_file=command_file,
    )
    (commands.parent / "command-receipts.json").write_text(
        json.dumps({"receipts": {"unrelated.cmd": {"status": "accepted"}}}),
        encoding="utf-8",
    )
    clock["now"] += auto_player.BASELINE_ACTION_RETRY_SECONDS + 1.0
    churned = replace(
        first,
        frame=Path("claim-churned.png"),
        action_event_id=43,
    )

    assert not journal.contains(
        "V1-6", 43, "peng", detection=churned, now=clock["now"],
    )
    assert journal.pending_actions["V1-6"]["transport_status"] == "pending"

    journal.record_queued(
        churned,
        event_id=43,
        action="peng",
        command="tapactioneventfast V1-6 peng_button 43 860 431",
        sample=None,
    )
    assert journal.pending_actions["V1-6"]["attempts"] == 2
    assert journal.contains(
        "V1-6",
        44,
        "peng",
        detection=replace(
            churned,
            frame=Path("claim-churned-again.png"),
            action_event_id=44,
        ),
        now=clock["now"] + 20.0,
    )


def test_rejected_transport_releases_next_event_without_committing_claim(
    tmp_path,
    monkeypatch,
):
    clock = {"now": 1000.0}
    monkeypatch.setattr(auto_player.time, "time", lambda: clock["now"])
    commands = tmp_path / "commands"
    commands.mkdir()
    monkeypatch.setattr(auto_player, "COMMANDS", commands)
    first = _recent_claim_detection(event_id=42)
    command = "tapactioneventfast V1-6 peng_button 42 860 431"
    command_file = commands / "1000-peng.cmd"
    journal = auto_player.BaselineExecutionJournal.load(
        tmp_path / "rejected-trace.ndjson",
        tmp_path / "rejected-metrics.json",
    )
    journal.record_queued(
        first,
        event_id=42,
        action="peng",
        command=command,
        sample=None,
        command_file=command_file,
    )
    assert journal.recent_claim_floors == {}
    (commands.parent / "command-receipts.json").write_text(
        json.dumps({
            "receipts": {
                command_file.name: {
                    "status": "rejected",
                    "completed_at_epoch": 1000.1,
                    "records": [{"command": command, "accepted": False}],
                },
            },
        }),
        encoding="utf-8",
    )
    next_event = replace(
        first,
        frame=Path("claim-next-event.png"),
        action_event_id=43,
    )
    journal.observe_detection(next_event, "peng", now=1000.2)

    assert journal.pending_actions == {}
    assert journal.recent_claim_floors == {}
    assert not journal.contains(
        "V1-6", 43, "peng", detection=next_event, now=1000.2,
    )
    records = [
        json.loads(line)
        for line in journal.trace_path.read_text(encoding="utf-8").splitlines()
    ]
    assert records[-1]["status"] == "failed"
    assert records[-1]["transport_status"] == "rejected"


def test_confirmed_claim_commits_and_persists_post_claim_discard_plan(
    tmp_path,
    monkeypatch,
):
    clock = {"now": 1000.0}
    monkeypatch.setattr(auto_player.time, "time", lambda: clock["now"])
    commands = tmp_path / "commands"
    commands.mkdir()
    monkeypatch.setattr(auto_player, "COMMANDS", commands)
    claim = replace(
        _recent_claim_detection(event_id=42),
        peng_decision={
            "take": True,
            "tile": "U10",
            "support_tiles": ["U10", "U10"],
            "post_claim_discard": "L1",
            "trusted_hand_codes": [
                "L1", "L2", "L3", "L4", "L5", "L6", "L7",
                "U1", "U2", "U3", "U10", "U10", "U10", "L10",
            ],
            "hand_quality": {
                "strategy_ready": True,
                "closed_tile_count": 14,
                "meld_tile_count": 0,
                "unknown_count": 0,
                "count_is_lower_bound": False,
            },
        },
    )
    command = "tapactioneventfast V1-6 peng_button 42 860 431"
    command_file = commands / "1000-peng.cmd"
    journal = auto_player.BaselineExecutionJournal.load(
        tmp_path / "confirmed-claim-trace.ndjson",
        tmp_path / "confirmed-claim-metrics.json",
    )
    journal.record_queued(
        claim,
        event_id=42,
        action="peng",
        command=command,
        sample=None,
        command_file=command_file,
    )
    _write_transport_receipt(
        commands,
        command_file,
        command,
        completed_at=1000.1,
    )
    discard = replace(
        claim,
        frame=Path("post-claim-discard.png"),
        has_pass=False,
        has_peng=False,
        peng_decision=None,
        can_discard=True,
        discard_point=(412, 665),
        discard_decision={"status": "recommendation", "code": "L1"},
        action_event_id=43,
    )
    journal.observe_detection(discard, "discard", now=1000.2)

    floor = journal.recent_claim_floors["V1-6"]
    assert floor["planned_post_claim_discard"] == "L1"
    restarted = auto_player.BaselineExecutionJournal.load(
        journal.trace_path,
        journal.metrics_path,
    )
    assert restarted.recent_claim_floors["V1-6"][
        "planned_post_claim_discard"
    ] == "L1"


def test_response_episode_retries_the_original_action_when_advice_drifts(
    tmp_path,
    monkeypatch,
):
    clock = {"now": 1000.0}
    monkeypatch.setattr(auto_player.time, "time", lambda: clock["now"])
    commands = tmp_path / "commands"
    commands.mkdir()
    monkeypatch.setattr(auto_player, "COMMANDS", commands)
    first = Detection(
        device="V1-6",
        frame=Path("pass-event-49.png"),
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=True,
        can_discard=False,
        discard_point=None,
        discard_decision=None,
        action_event_id=49,
        controller_epoch="controller-a",
        state_signature="response-window-a",
        is_game_table=True,
    )
    trace = tmp_path / "response-drift-trace.ndjson"
    metrics = tmp_path / "response-drift-metrics.json"
    journal = auto_player.BaselineExecutionJournal.load(trace, metrics)
    journal.record_queued(
        first,
        event_id=49,
        action="pass",
        command="tapactioneventfast V1-6 pass_button 49 1145 437",
        sample=None,
        command_file=commands / "1000-pass.cmd",
    )
    _write_transport_receipt(
        commands,
        commands / "1000-pass.cmd",
        "tapactioneventfast V1-6 pass_button 49 1145 437",
        completed_at=1000.1,
    )

    changed = replace(
        first,
        frame=Path("chi-event-51.png"),
        has_chi=True,
        chi_decision={
            "take": True,
            "offered_tile": "U3",
            "support_tiles": ["U1", "U2"],
        },
        action_event_id=51,
        state_signature="response-window-b",
    )
    assert journal.response_action_for_retry(
        changed,
        "chi",
        now=clock["now"] + 5.0,
    ) == "chi"

    clock["now"] += auto_player.BASELINE_ACTION_RETRY_SECONDS + 1.0
    assert journal.response_action_for_retry(
        changed,
        "chi",
        now=clock["now"],
    ) == "pass"
    assert not journal.contains(
        "V1-6",
        51,
        "pass",
        detection=changed,
        now=clock["now"],
    )
    journal.record_queued(
        changed,
        event_id=51,
        action="pass",
        command="tapactioneventfast V1-6 pass_button 51 1145 437",
        sample=None,
    )

    assert journal.response_action_for_retry(
        changed,
        "chi",
        now=clock["now"] + 20.0,
    ) == "chi"
    assert journal.contains(
        "V1-6",
        51,
        "chi",
        detection=changed,
        now=clock["now"] + 20.0,
    )
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    episode = payload["pending_action_state"]["V1-6"]
    assert episode["action"] == "pass"
    assert episode["attempts"] == 2


def test_consecutive_response_contexts_get_independent_attempt_budgets(
    tmp_path,
    monkeypatch,
):
    clock = {"now": 1000.0}
    monkeypatch.setattr(auto_player.time, "time", lambda: clock["now"])
    first = Detection(
        device="V1-4",
        frame=Path("right-seat-L4.png"),
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=True,
        can_discard=False,
        discard_point=None,
        discard_decision=None,
        action_event_id=144,
        controller_epoch="controller-a",
        state_signature="response-window-a",
        is_game_table=True,
        response_context_signature="4:right",
        response_progress_signature="wall-20-right",
    )
    trace = tmp_path / "consecutive-response-trace.ndjson"
    metrics = tmp_path / "consecutive-response-metrics.json"
    journal = auto_player.BaselineExecutionJournal.load(trace, metrics)
    journal.record_queued(
        first,
        event_id=144,
        action="pass",
        command="tapactioneventfast V1-4 pass_button 144 1145 437",
        sample=None,
    )

    clock["now"] += 5.0
    next_prompt = replace(
        first,
        frame=Path("left-seat-L4.png"),
        action_event_id=145,
        state_signature="response-window-b",
        response_context_signature="4:left",
        response_progress_signature="wall-18-left",
    )

    assert journal.response_action_for_retry(
        next_prompt,
        "chi",
        now=clock["now"],
    ) == "chi"
    assert not journal.contains(
        "V1-4",
        145,
        "chi",
        detection=next_prompt,
        now=clock["now"],
    )
    journal.record_queued(
        next_prompt,
        event_id=145,
        action="chi",
        command="tapactioneventfast V1-4 chi_button 145 715 431",
        sample=None,
    )

    records = [
        json.loads(line)
        for line in trace.read_text(encoding="utf-8").splitlines()
    ]
    attempts = [record for record in records if record["status"] == "queued"]
    assert [record["status"] for record in attempts] == ["queued", "queued"]
    assert [
        record["response_episode_attempt"] for record in attempts
    ] == [1, 1]
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    episode = payload["pending_action_state"]["V1-4"]
    assert episode["first_event_id"] == 145
    assert episode["response_context_signature"] == "4:left"
    assert (
        payload["devices"]["V1-4"]["last_action_confirmation"]["basis"]
        == "response_context_advanced"
    )


def test_same_response_context_splits_after_wall_progress(
    tmp_path,
    monkeypatch,
):
    clock = {"now": 1000.0}
    monkeypatch.setattr(auto_player.time, "time", lambda: clock["now"])
    first = Detection(
        device="V1-6",
        frame=Path("same-seat-first.png"),
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=True,
        can_discard=False,
        discard_point=None,
        discard_decision=None,
        action_event_id=50,
        controller_epoch="controller-a",
        state_signature="response-window-a",
        is_game_table=True,
        response_context_signature="4:right",
        response_progress_signature="wall-20",
    )
    journal = auto_player.BaselineExecutionJournal.load(
        tmp_path / "wall-progress-trace.ndjson",
        tmp_path / "wall-progress-metrics.json",
    )
    journal.record_queued(
        first,
        event_id=50,
        action="pass",
        command="tapactioneventfast V1-6 pass_button 50 1145 437",
        sample=None,
    )

    later_same_tile_and_seat = replace(
        first,
        frame=Path("same-seat-later.png"),
        action_event_id=51,
        response_progress_signature="wall-18",
    )
    assert not journal.contains(
        "V1-6",
        51,
        "pass",
        detection=later_same_tile_and_seat,
        now=clock["now"] + 2.0,
    )


def test_new_local_response_event_does_not_inherit_visual_lock():
    first = Detection(
        device="V1-6",
        frame=Path("pass-a.png"),
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=True,
        can_discard=False,
        discard_point=None,
        discard_decision=None,
        action_event_id=48,
        controller_epoch="controller-a",
        state_signature="same-looking-response",
    )
    second = replace(first, action_event_id=49)

    assert auto_player.detection_action_state(
        first, "pass",
    ) != auto_player.detection_action_state(second, "pass")


def test_same_response_event_blocks_a_changed_claim_action(tmp_path):
    journal = auto_player.BaselineExecutionJournal.load(
        tmp_path / "trace.ndjson",
        tmp_path / "metrics.json",
    )
    detection = Detection(
        device="V1-7",
        frame=Path("claim.png"),
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=True,
        can_discard=False,
        discard_point=None,
        discard_decision=None,
        action_event_id=102,
    )
    journal.record_queued(
        detection,
        event_id=102,
        action="chi",
        command="tapactioneventfast V1-7 chi_button 102 715 431",
        sample=None,
    )

    assert journal.contains("V1-7", 102, "pass")
    assert journal.contains("V1-7", 102, "peng")
    assert not journal.contains("V1-7", 103, "pass")


def test_execution_journal_separates_controller_epochs(tmp_path):
    trace = tmp_path / "trace.ndjson"
    metrics = tmp_path / "metrics.json"
    journal = auto_player.BaselineExecutionJournal.load(trace, metrics)
    detection = Detection(
        device="V1-6",
        frame=Path("claim.png"),
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=True,
        can_discard=False,
        discard_point=None,
        discard_decision=None,
        action_event_id=48,
        controller_epoch="controller-a",
    )
    journal.record_queued(
        detection,
        event_id=48,
        action="pass",
        command="tapactioneventfast V1-6 pass_button 48 1145 437",
        sample=None,
    )
    restarted = auto_player.BaselineExecutionJournal.load(trace, metrics)

    assert restarted.contains(
        "V1-6", 48, "pass", controller_epoch="controller-a",
    )
    assert not restarted.contains(
        "V1-6", 48, "pass", controller_epoch="controller-b",
    )


def test_reused_discard_event_allows_only_a_new_stable_turn_state(tmp_path):
    trace = tmp_path / "trace.ndjson"
    metrics = tmp_path / "metrics.json"
    first = Detection(
        device="V1-4",
        frame=Path("discard-turn-a.png"),
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=False,
        can_discard=True,
        discard_point=(738, 665),
        discard_decision={"code": "U10", "decision_mode": "strict"},
        action_event_id=286,
        controller_epoch="controller-a",
        discard_turn_signature="turn-a",
    )
    second = replace(
        first,
        frame=Path("discard-turn-b.png"),
        discard_point=(534, 665),
        discard_decision={"code": "U6", "decision_mode": "strict"},
        discard_turn_signature="turn-b",
    )
    third = replace(
        second,
        frame=Path("discard-turn-c.png"),
        discard_turn_signature="turn-c",
    )
    journal = auto_player.BaselineExecutionJournal.load(trace, metrics)
    journal.record_queued(
        first,
        event_id=286,
        action="discard",
        command=(
            "swipeactionfast V1-4 discard_guide 286 "
            "738 665 640 350 450"
        ),
        sample=None,
    )

    assert journal.contains(
        "V1-4", 286, "discard", detection=first, now=100.0,
    )
    key = auto_player.execution_event_key(
        "V1-4", 286, "discard", controller_epoch="controller-a",
    )
    journal.executed_event_last_at[key] = 100.0
    assert journal.contains(
        "V1-4", 286, "discard", detection=second, now=129.9,
    )
    assert not journal.contains(
        "V1-4", 286, "discard", detection=second, now=130.0,
    )

    journal.record_queued(
        second,
        event_id=286,
        action="discard",
        command=(
            "swipeactionfast V1-4 discard_guide 286 "
            "534 665 640 350 450"
        ),
        sample=None,
    )
    restarted = auto_player.BaselineExecutionJournal.load(trace, metrics)

    assert restarted.contains(
        "V1-4", 286, "discard", detection=first,
    )
    assert restarted.contains(
        "V1-4", 286, "discard", detection=second,
    )
    assert restarted.contains(
        "V1-4", 286, "discard", detection=third,
    )
    records = [
        json.loads(line)
        for line in trace.read_text(encoding="utf-8").splitlines()
    ]
    queued_records = [
        record for record in records
        if record["status"] in {"queued", "retry_queued"}
    ]
    assert queued_records[-1]["event_id_reused_with_new_action_state"] is True
    assert queued_records[-1]["prior_action_states"] == ["discard:turn-a"]
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    assert payload["devices"]["V1-4"]["reused_event_state_actions"] == 1


def test_pending_discard_event_reuse_is_rechecked_at_safety_boundary(
    tmp_path, monkeypatch,
):
    trace = tmp_path / "trace.ndjson"
    metrics = tmp_path / "metrics.json"
    first = Detection(
        device="V1-4",
        frame=Path("discard-turn-a.png"),
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=False,
        can_discard=True,
        discard_point=(738, 665),
        discard_decision={"code": "U10", "decision_mode": "strict"},
        action_event_id=286,
        controller_epoch="controller-a",
        discard_turn_signature="turn-a",
    )
    current = {
        "detection": replace(
            first,
            frame=Path("discard-turn-b.png"),
            discard_point=(534, 665),
            discard_decision={"code": "U6", "decision_mode": "strict"},
            discard_turn_signature="turn-b",
        ),
    }
    journal = auto_player.BaselineExecutionJournal.load(trace, metrics)
    journal.record_queued(
        first,
        event_id=286,
        action="discard",
        command=(
            "swipeactionfast V1-4 discard_guide 286 "
            "738 665 640 350 450"
        ),
        sample=None,
    )
    key = auto_player.execution_event_key(
        "V1-4", 286, "discard", controller_epoch="controller-a",
    )
    journal.executed_event_last_at[key] = 100.0
    clock = {"now": 110.0}
    monkeypatch.setattr(auto_player.time, "time", lambda: clock["now"])
    monkeypatch.setattr(auto_player, "command_pending", lambda: False)
    monkeypatch.setattr(
        auto_player,
        "latest_frame",
        lambda device, max_age: current["detection"].frame,
    )
    monkeypatch.setattr(
        auto_player,
        "detect",
        lambda device, path: current["detection"],
    )
    cooldown = {}
    acted_frames = set()
    action_states = {}

    result = auto_player.act_once(
        cooldown,
        acted_frames,
        action_states,
        devices=["V1-4"],
        dry_run=True,
        allow_discard=True,
        journal=journal,
    )

    assert result == "V1-4: duplicate discard event suppressed"
    assert "V1-4" not in action_states
    assert cooldown["V1-4"] == 128.75

    current["detection"] = replace(
        current["detection"],
        frame=Path("discard-turn-b-fresh.png"),
    )
    clock["now"] = 129.9
    assert auto_player.act_once(
        cooldown,
        acted_frames,
        action_states,
        devices=["V1-4"],
        dry_run=True,
        allow_discard=True,
        journal=journal,
    ) == "idle"

    clock["now"] = 130.0
    assert auto_player.act_once(
        cooldown,
        acted_frames,
        action_states,
        devices=["V1-4"],
        dry_run=True,
        allow_discard=True,
        journal=journal,
    ) == "V1-4: discard U6 from 534,665"


def test_resolve_action_event_requires_complete_matching_epoch(monkeypatch):
    detection = Detection(
        device="V1-7",
        frame=Path("discard.png"),
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=False,
        can_discard=True,
        discard_point=(861, 665),
        discard_decision={"code": "U10"},
        action_event_id=301,
        controller_epoch="controller-a",
    )
    current = {"epoch": "controller-a", "event_id": 301}
    monkeypatch.setattr(
        auto_player,
        "current_visible_event_identity",
        lambda device, actions, max_age=5.0: (
            current["epoch"], current["event_id"],
        ),
    )

    assert auto_player.resolve_action_event(
        detection, "discard", dry_run=False,
    ) == (301, None)
    assert auto_player.resolve_action_event(
        replace(detection, controller_epoch=None),
        "discard",
        dry_run=False,
    ) == (None, "recognized discard action identity is incomplete")

    current["epoch"] = "controller-b"
    assert auto_player.resolve_action_event(
        detection, "discard", dry_run=False,
    ) == (None, "discard controller epoch changed after recognition")


def _recent_claim_detection(
    *,
    epoch: str = "controller-a",
    event_id: int = 42,
) -> Detection:
    return Detection(
        device="V1-6",
        frame=Path("claim.png"),
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=True,
        can_discard=False,
        discard_point=None,
        discard_decision=None,
        has_peng=True,
        peng_decision={
            "take": True,
            "tile": "U10",
            "hand_quality": {
                "meld_tile_count": 0,
                "visible_total": 14,
            },
        },
        action_event_id=event_id,
        controller_epoch=epoch,
        state_signature="claim-window",
    )


def _journal_with_recent_claim(tmp_path, name: str):
    journal = auto_player.BaselineExecutionJournal.load(
        tmp_path / f"{name}-trace.ndjson",
        tmp_path / f"{name}-metrics.json",
    )
    detection = _recent_claim_detection()
    journal.record_queued(
        detection,
        event_id=42,
        action="peng",
        command="tapactioneventfast V1-6 peng_button 42 860 431",
        sample=None,
    )
    return journal, detection


def test_recent_claim_floor_is_epoch_event_and_time_bound(tmp_path):
    valid, _detection = _journal_with_recent_claim(tmp_path, "valid")
    pending = valid.recent_claim_floors["V1-6"]
    floor = valid.recent_claim_floor(
        "V1-6",
        "controller-a",
        43,
        now=pending["executed_at_epoch"] + 1,
    )

    assert floor["meld_tile_floor"] == 3
    assert floor["group_floor"] == 1
    assert floor["event_gap"] == 1

    wrong_epoch, _detection = _journal_with_recent_claim(
        tmp_path, "wrong-epoch",
    )
    assert wrong_epoch.recent_claim_floor(
        "V1-6", "controller-b", 43,
    ) is None

    event_gap, _detection = _journal_with_recent_claim(
        tmp_path, "event-gap",
    )
    assert event_gap.recent_claim_floor(
        "V1-6",
        "controller-a",
        42 + auto_player.RECENT_CLAIM_MAX_EVENT_GAP + 1,
    ) is None

    stale, _detection = _journal_with_recent_claim(tmp_path, "stale")
    executed_at = stale.recent_claim_floors["V1-6"]["executed_at_epoch"]
    assert stale.recent_claim_floor(
        "V1-6",
        "controller-a",
        43,
        now=executed_at + auto_player.RECENT_CLAIM_FLOOR_SECONDS + 1,
    ) is None


def test_recent_chi_claim_binds_the_following_choice_popup(tmp_path):
    journal = auto_player.BaselineExecutionJournal.load(
        tmp_path / "choice-trace.ndjson",
        tmp_path / "choice-metrics.json",
    )
    claim = replace(
        _recent_claim_detection(),
        has_peng=False,
        peng_decision=None,
        has_chi=True,
        chi_decision={
            "take": True,
            "offered_tile": "U6",
            "support_tiles": ["U5", "U7"],
            "hand_quality": {
                "meld_tile_count": 0,
                "visible_total": 14,
            },
        },
    )
    journal.record_queued(
        claim,
        event_id=42,
        action="chi",
        command="tapactioneventfast V1-6 chi_button 42 715 431",
        sample=None,
    )
    pending = journal.recent_claim_floors["V1-6"]

    context = journal.recent_claim_choice(
        "V1-6",
        "controller-a",
        43,
        now=pending["executed_at_epoch"] + 1,
    )

    assert context["claim_code"] == "U6"
    assert context["claim_support_tiles"] == ["U5", "U7"]
    assert context["claim_event_id"] == 42
    assert context["choice_event_id"] == 43
    assert context["event_gap"] == 1
    assert journal.recent_claim_choice(
        "V1-6",
        "controller-b",
        43,
    ) is None

    selected = replace(
        claim,
        has_chi=False,
        chi_decision=None,
        has_chi_choice=True,
        chi_choice_decision={
            "status": "recommendation",
            "offered_tile": "U6",
            "support_tiles": ["U4", "U5"],
            "selected_index": 1,
            "point": [678, 410],
        },
        action_event_id=43,
    )
    journal.record_queued(
        selected,
        event_id=43,
        action="chi_choice",
        command="tapchoiceeventfast V1-6 chi_choice_popup 43 678 410",
        sample=None,
    )
    rebound = journal.recent_claim_choice(
        "V1-6",
        "controller-a",
        44,
        now=pending["executed_at_epoch"] + 2,
    )

    assert rebound["claim_support_tiles"] == ["U4", "U5"]
    assert rebound["selected_choice_event_id"] == 43
    assert rebound["selected_choice_index"] == 1
    discard_floor = journal.recent_claim_floor(
        "V1-6",
        "controller-a",
        45,
        now=pending["executed_at_epoch"] + 3,
    )
    assert discard_floor["event_gap"] == 3
    assert discard_floor["selected_choice_event_id"] == 43
    assert discard_floor["selected_choice_index"] == 1


def test_recent_chi_claim_binds_verified_mandatory_bi_transaction(tmp_path):
    journal = auto_player.BaselineExecutionJournal.load(
        tmp_path / "bi-trace.ndjson",
        tmp_path / "bi-metrics.json",
    )
    pre_claim_codes = [
        "U3", "L3", "L5", "U8", "L9", "L2", "U3",
        "L4", "U5", "U7", "U8", "U9", "L10",
    ]
    claim = replace(
        _recent_claim_detection(event_id=42),
        has_peng=False,
        peng_decision=None,
        has_chi=True,
        chi_decision={
            "take": True,
            "offered_tile": "L3",
            "support_tiles": ["L2", "L4"],
            "post_claim_discard": "U8",
            "trusted_hand_codes": pre_claim_codes,
            "hand_quality": {
                "strategy_ready": True,
                "closed_tile_count": 13,
                "meld_tile_count": 0,
                "unknown_count": 0,
                "count_is_lower_bound": False,
            },
        },
    )
    journal.record_queued(
        claim,
        event_id=42,
        action="chi",
        command="tapactioneventfast V1-6 chi_button 42 715 431",
        sample=None,
    )
    choice = replace(
        claim,
        has_chi=False,
        chi_decision=None,
        has_chi_choice=True,
        chi_choice_decision={
            "status": "recommendation",
            "offered_tile": "L3",
            "support_tiles": ["L2", "L4"],
            "selected_index": 1,
            "point": [597, 410],
            "post_claim_discard": "U8",
        },
        action_event_id=43,
    )
    journal.record_queued(
        choice,
        event_id=43,
        action="chi_choice",
        command="tapchoiceeventfast V1-6 chi_choice_popup 43 597 410",
        sample=None,
    )
    bi = replace(
        choice,
        has_chi_choice=False,
        chi_choice_decision=None,
        has_bi_choice=True,
        bi_choice_decision={
            "status": "recommendation",
            "offered_tile": "L3",
            "support_tiles": ["U3", "U3"],
            # The selected popup is event-bound.  A hand-side case inference
            # may disagree while the option itself remains exact.
            "resolved_hand_support_tiles": ["U3", "L3"],
            "selected_index": 0,
            "point": [642, 150],
            "post_claim_discard": "U8",
            "prior_claim": {
                "codes": ["L3", "L2", "L4"],
                "support_tiles": ["L2", "L4"],
                "meld_type": "chi_jvhua",
            },
        },
        action_event_id=44,
    )
    journal.record_queued(
        bi,
        event_id=44,
        action="bi_choice",
        command="tapchoiceeventfast V1-6 bi_choice_popup 44 642 150",
        sample=None,
    )

    pending = journal.recent_claim_floors["V1-6"]
    floor = journal.recent_claim_floor(
        "V1-6",
        "controller-a",
        46,
        now=pending["executed_at_epoch"] + 3,
    )

    assert floor["bi_choice_verified"] is True
    assert floor["selected_choice_event_id"] == 43
    assert floor["bi_choice_event_id"] == 44
    assert floor["primary_claim_support_tiles"] == ["L2", "L4"]
    assert floor["bi_support_tiles"] == ["U3", "U3"]
    assert floor["claim_support_tiles"] == [
        "L2", "L4", "U3", "U3",
    ]
    assert floor["meld_tile_floor"] == 6
    assert floor["group_floor"] == 2
    assert floor["event_gap"] == 4
    assert auto_player._recent_claim_top_duplicate_event_chain(floor) == {
        "mode": "verified_chi_bi_choice",
        "claim_event_id": 42,
        "choice_event_id": 43,
        "bi_choice_event_id": 44,
        "discard_event_id": 46,
        "selected_choice_index": 1,
        "bi_choice_index": 0,
        "claim_to_choice_event_gap": 1,
        "choice_to_bi_event_gap": 1,
        "bi_to_discard_event_gap": 2,
        "claim_to_discard_event_gap": 4,
    }


def test_recent_claim_floor_survives_reload_and_discard_clears_it(tmp_path):
    journal, claim = _journal_with_recent_claim(tmp_path, "reload")
    restarted = auto_player.BaselineExecutionJournal.load(
        journal.trace_path,
        journal.metrics_path,
    )

    assert restarted.recent_claim_floor(
        "V1-6", "controller-a", 43,
    ) is not None

    discard = replace(
        claim,
        frame=Path("discard.png"),
        has_pass=False,
        has_peng=False,
        peng_decision=None,
        can_discard=True,
        discard_point=(650, 665),
        discard_decision={
            "code": "L1",
            "decision_mode": "baseline_recent_claim_meld_floor",
        },
        action_event_id=43,
        state_signature="discard-window",
        discard_turn_signature="discard-turn",
    )
    restarted.record_queued(
        discard,
        event_id=43,
        action="discard",
        command=(
            "swipeactionfast V1-6 discard_guide 43 "
            "650 665 640 350 450"
        ),
        sample=None,
    )

    assert "V1-6" not in restarted.recent_claim_floors
    reloaded_again = auto_player.BaselineExecutionJournal.load(
        journal.trace_path,
        journal.metrics_path,
    )
    assert "V1-6" not in reloaded_again.recent_claim_floors
    payload = json.loads(journal.metrics_path.read_text(encoding="utf-8"))
    assert payload["account_mapping"]["V1-5"] == "MAX"
    assert payload["excluded_strategy_device"] == "V1-5"
    assert payload["devices"]["V1-6"]["account"] == "Jensen"
    assert payload["devices"]["V1-6"]["strict_discards"] == 1
    assert payload["devices"]["V1-6"]["recent_claim_floor_discards"] == 1


def test_hypothesis_invariant_discard_metric_remains_partial(tmp_path):
    journal = auto_player.BaselineExecutionJournal.load(
        tmp_path / "hypothesis-trace.ndjson",
        tmp_path / "hypothesis-metrics.json",
    )
    discard = replace(
        _recent_claim_detection(),
        frame=Path("hypothesis-invariant.png"),
        has_pass=False,
        has_peng=False,
        peng_decision=None,
        can_discard=True,
        discard_point=(493, 665),
        discard_decision={
            "code": "U5",
            "decision_mode": (
                "baseline_recent_claim_hypothesis_invariant"
            ),
        },
        action_event_id=43,
        state_signature="hypothesis-discard-window",
        discard_turn_signature="hypothesis-discard-turn",
    )

    journal.record_queued(
        discard,
        event_id=43,
        action="discard",
        command=(
            "swipeactionfast V1-6 discard_guide 43 "
            "493 665 640 350 450"
        ),
        sample=None,
    )

    payload = json.loads(
        journal.metrics_path.read_text(encoding="utf-8"),
    )
    metrics = payload["devices"]["V1-6"]
    assert metrics["strict_discards"] == 0
    assert metrics["partial_observation_discards"] == 1
    assert metrics["recent_claim_hypothesis_discards"] == 1


def test_act_once_passes_recent_claim_floor_into_detection(
    monkeypatch,
    tmp_path,
):
    journal, claim = _journal_with_recent_claim(tmp_path, "act-once")
    frame = Path("post-peng-discard.png")
    observed = []
    cache = {}

    monkeypatch.setattr(auto_player, "command_pending", lambda: False)
    monkeypatch.setattr(
        auto_player,
        "latest_frame",
        lambda device, max_age: frame if device == "V1-6" else None,
    )
    monkeypatch.setattr(
        auto_player,
        "current_visible_event_identity",
        lambda device, actions, max_age=5.0: ("controller-a", 43),
    )

    def fake_detect(device, path, *, recent_claim_floor=None):
        observed.append(recent_claim_floor)
        return replace(
            claim,
            frame=path,
            has_pass=False,
            has_peng=False,
            peng_decision=None,
            action_event_id=43,
        )

    monkeypatch.setattr(auto_player, "detect", fake_detect)

    result = auto_player.act_once(
        {},
        set(),
        {},
        cache,
        devices=["V1-6"],
        journal=journal,
    )

    assert result == "idle"
    assert observed[0]["meld_tile_floor"] == 3
    assert observed[0]["discard_event_id"] == 43
    assert any("|claim=controller-a:42:43:3" in key for key in cache)


def _cycle5_pao_upgrade_frames():
    fixture_dir = (
        Path(__file__).parent / "cv_fixtures" / "20260731-recognition"
    )
    prior = auto_player.cv2.imread(str(
        fixture_dir / "cycle5-pao-upgrade-prior-event346-v1-6.png"
    ))
    current = auto_player.cv2.imread(str(
        fixture_dir / "cycle5-pao-upgrade-current-event348-v1-6.png"
    ))
    assert prior is not None
    assert current is not None
    return fixture_dir, prior, current


def _journal_with_cycle5_pao_receipt(tmp_path, name):
    fixture_dir, prior, current = _cycle5_pao_upgrade_frames()
    decision = auto_player.choose_strategy_discard(prior)
    detection = Detection(
        device="V1-6",
        frame=(
            fixture_dir / "cycle5-pao-upgrade-prior-event346-v1-6.png"
        ),
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=False,
        can_discard=True,
        discard_point=decision["point"],
        discard_decision=decision,
        action_event_id=346,
        controller_epoch="controller-a",
        discard_turn_signature="turn-346",
    )
    journal = auto_player.BaselineExecutionJournal.load(
        tmp_path / f"{name}-trace.ndjson",
        tmp_path / f"{name}-metrics.json",
    )
    journal.record_queued(
        detection,
        event_id=346,
        action="discard",
        command=(
            "swipeactionfast V1-6 discard_guide 346 "
            "494 665 640 350 450"
        ),
        sample=None,
    )
    return journal, detection, decision, current


def test_cycle5_prior_strict_frame_carries_exact_discard_receipt():
    _fixture_dir, prior, _current = _cycle5_pao_upgrade_frames()

    decision = auto_player.choose_strategy_discard(prior)
    context = decision["strict_discard_receipt"]

    assert decision["status"] == "recommendation"
    assert decision["decision_mode"] == "strict"
    assert decision["code"] == "L7"
    assert decision["point"] == (494, 665)
    assert context["schema"] == "mayou.strict-discard-receipt-context.v1"
    assert context["top_tiles"] == []
    assert [row["code"] for row in context["bottom_tiles"]] == [
        "L7", "U8", "U10",
    ]
    assert context["selected_bottom_index"] == 0
    assert context["self_column_count"] == 4
    assert [
        column["visible_slots"] for column in context["self_columns"]
    ] == [3, 3, 3, 3]


def test_cycle5_pao_upgrade_uses_only_event_bound_retained_identities(
    tmp_path,
):
    journal, _detection, _decision, current = (
        _journal_with_cycle5_pao_receipt(tmp_path, "recovery")
    )
    executed_at = journal.recent_discard_receipts[
        "V1-6"
    ]["executed_at_epoch"]
    receipt = journal.recent_pao_upgrade_receipt(
        "V1-6",
        "controller-a",
        348,
        now=executed_at + 1,
    )

    recovered = auto_player.choose_strategy_discard(
        current,
        pao_upgrade_receipt=receipt,
    )
    proof = recovered["pao_upgrade_receipt_proof"]

    assert receipt["discard_event_id"] == 346
    assert receipt["current_discard_event_id"] == 348
    assert receipt["event_gap"] == 2
    assert [row["code"] for row in receipt["retained_tiles"]] == [
        "U8", "U10",
    ]
    assert recovered["status"] == "baseline_fallback"
    assert recovered["decision_mode"] == "baseline_pao_upgrade_receipt"
    assert recovered["trusted_codes"] == ["U8", "U10"]
    assert recovered["code"] == "U10"
    assert recovered["point"] == (636, 665)
    assert proof["upgraded_column_index"] == 0
    assert proof["prior_meld_tile_count"] == 12
    assert proof["current_meld_tile_count"] == 13
    assert proof["conservation_ok"] is True
    assert [
        row["current_best_code"] for row in proof["observations"]
    ] == ["U8", "U10"]


def test_pao_upgrade_receipt_is_epoch_event_and_time_bound(tmp_path):
    valid, _detection, _decision, _current = (
        _journal_with_cycle5_pao_receipt(tmp_path, "valid")
    )
    executed_at = valid.recent_discard_receipts[
        "V1-6"
    ]["executed_at_epoch"]
    assert valid.recent_pao_upgrade_receipt(
        "V1-6", "controller-a", 348, now=executed_at + 1,
    ) is not None

    wrong_epoch, *_ = _journal_with_cycle5_pao_receipt(
        tmp_path, "wrong-epoch",
    )
    assert wrong_epoch.recent_pao_upgrade_receipt(
        "V1-6", "controller-b", 348,
    ) is None

    delayed_event, *_ = _journal_with_cycle5_pao_receipt(
        tmp_path, "event-gap",
    )
    delayed = delayed_event.recent_pao_upgrade_receipt(
        "V1-6",
        "controller-a",
        346 + auto_player.RECENT_DISCARD_RECEIPT_MAX_EVENT_GAP + 1,
    )
    assert delayed is not None
    assert delayed["legacy_event_window"] is False
    assert delayed["transaction_identity_verified"] is True
    assert delayed["transaction_key"].startswith("controller-a:346:351:")

    stale, *_ = _journal_with_cycle5_pao_receipt(tmp_path, "stale")
    stale_at = stale.recent_discard_receipts[
        "V1-6"
    ]["executed_at_epoch"]
    assert stale.recent_pao_upgrade_receipt(
        "V1-6",
        "controller-a",
        348,
        now=stale_at + auto_player.RECENT_DISCARD_RECEIPT_SECONDS + 1,
    ) is None


def test_pao_upgrade_fallback_rejects_layout_or_identity_drift(tmp_path):
    journal, _detection, _decision, current = (
        _journal_with_cycle5_pao_receipt(tmp_path, "negative")
    )
    executed_at = journal.recent_discard_receipts[
        "V1-6"
    ]["executed_at_epoch"]
    receipt = journal.recent_pao_upgrade_receipt(
        "V1-6", "controller-a", 348, now=executed_at + 1,
    )
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(current, templates)
    layouts = auto_player.detect_meld_pile_layouts(current, templates)
    discards = auto_player.detect_discard_piles(current, templates)
    strict = auto_player.choose_strategy_discard_state(
        hand, layouts, discards,
    )

    changed_layouts = deepcopy(layouts)
    changed_layouts["self"]["columns"][0]["visible_slots"] = 3
    changed_layouts["self"]["columns"][0]["slots"][-1]["state"] = "empty"
    assert auto_player.baseline_pao_upgrade_discard_fallback(
        hand, changed_layouts, discards, strict, receipt,
    ) is strict

    changed_hand = deepcopy(hand)
    changed_hand["positions"]["bottom"][1]["recognition"]["best_code"] = "L10"
    assert auto_player.baseline_pao_upgrade_discard_fallback(
        changed_hand, layouts, discards, strict, receipt,
    ) is strict


def test_degraded_discard_never_creates_a_pao_upgrade_receipt(tmp_path):
    journal, detection, decision, _current = (
        _journal_with_cycle5_pao_receipt(tmp_path, "strict-source")
    )
    degraded = replace(
        detection,
        action_event_id=350,
        discard_decision={
            **decision,
            "status": "baseline_fallback",
            "decision_mode": "baseline_partial",
            "strategy_ready": False,
        },
    )
    journal.record_queued(
        degraded,
        event_id=350,
        action="discard",
        command=(
            "swipeactionfast V1-6 discard_guide 350 "
            "494 665 640 350 450"
        ),
        sample=None,
    )

    assert "V1-6" not in journal.recent_discard_receipts


def test_act_once_passes_pao_upgrade_receipt_into_detection(
    monkeypatch,
    tmp_path,
):
    journal, detection, _decision, _current = (
        _journal_with_cycle5_pao_receipt(tmp_path, "act-once-pao")
    )
    frame = Path("post-pao-discard.png")
    observed = []
    cache = {}

    monkeypatch.setattr(auto_player, "command_pending", lambda: False)
    monkeypatch.setattr(
        auto_player,
        "latest_frame",
        lambda device, max_age: frame if device == "V1-6" else None,
    )
    monkeypatch.setattr(
        auto_player,
        "current_visible_event_identity",
        lambda device, actions, max_age=5.0: ("controller-a", 348),
    )

    def fake_detect(device, path, *, pao_upgrade_receipt=None):
        observed.append(pao_upgrade_receipt)
        return replace(
            detection,
            frame=path,
            can_discard=False,
            discard_point=None,
            discard_decision=None,
            action_event_id=348,
        )

    monkeypatch.setattr(auto_player, "detect", fake_detect)

    result = auto_player.act_once(
        {},
        set(),
        {},
        cache,
        devices=["V1-6"],
        journal=journal,
    )

    assert result == "idle"
    assert observed[0]["discard_event_id"] == 346
    assert observed[0]["current_discard_event_id"] == 348
    assert observed[0]["event_gap"] == 2
    assert any(
        "|pao-receipt=controller-a:346:348:2" in key
        for key in cache
    )


def test_unranked_choice_never_uses_a_default_click(monkeypatch):
    current = {"kind": "chi_choice"}
    base = Detection(
        device="V1-4",
        frame=Path("choice.png"),
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=False,
        can_discard=False,
        discard_point=None,
        discard_decision=None,
        has_chi_choice=True,
        chi_choice_decision={
            "status": "needs_review",
            "point": None,
            "reason": "multiple chi options are not clear enough to rank",
        },
        action_event_id=105,
    )
    written = []
    monkeypatch.setattr(auto_player, "command_pending", lambda: False)
    monkeypatch.setattr(
        auto_player, "latest_frame",
        lambda device, max_age: base.frame if device == "V1-4" else None,
    )
    monkeypatch.setattr(auto_player, "detect", lambda device, path: base)
    monkeypatch.setattr(
        auto_player,
        "write_command",
        lambda name, lines: written.append((name, lines)),
    )
    monkeypatch.setattr(auto_player, "collect_frame", lambda *args: None)
    monkeypatch.setattr(auto_player, "write_action_decision", lambda *args: None)
    action_states = {}

    result = auto_player.act_once(
        {}, set(), action_states, devices=["V1-4"],
    )
    repeated = auto_player.act_once(
        {}, set(), action_states, devices=["V1-4"],
    )

    assert result.startswith("needs-review:V1-4:chi-choice:")
    assert repeated == "idle"
    assert written == []


def test_fast_response_holds_a_profitable_peng():
    hand = "L1 L1 L2 L3 L4 L5 L6 L7 U2 U3 U4 U5 U6 U8".split()

    decision = evaluate_response_interest(hand, "L1")

    assert decision["hold"] is True
    assert decision["reason"] == "profitable peng"


def test_fast_response_can_pass_without_hu_or_improving_claim():
    hand = "L1 L2 L3 L4 L5 L6 L8 U1 U2 U3 U4 U5 U8 U10".split()

    decision = evaluate_response_interest(hand, "L10")

    assert decision == {"hold": False, "reason": "no hu or improving claim"}


def test_same_frame_is_never_acted_twice(monkeypatch):
    frame = Path("same-frame.png")
    detection = Detection(
        device="V1-4",
        frame=frame,
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=True,
        can_discard=False,
        discard_point=None,
        discard_decision=None,
    )
    monkeypatch.setattr(auto_player, "command_pending", lambda: False)
    monkeypatch.setattr(
        auto_player, "latest_frame",
        lambda device, max_age: frame if device == "V1-4" else None,
    )
    monkeypatch.setattr(auto_player, "detect", lambda device, path: detection)
    acted_frames = set()

    first = auto_player.act_once({}, acted_frames, dry_run=True)
    second = auto_player.act_once({}, acted_frames, dry_run=True)

    assert first == "V1-4: pass"
    assert second == "idle"


def test_terminal_room_state_stops_auto_player(monkeypatch):
    frame = Path("room-released.png")
    detection = Detection(
        device="V1-4",
        frame=frame,
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=True,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=False,
        can_discard=False,
        discard_point=None,
        discard_decision=None,
        stop_reason="room_released",
    )
    monkeypatch.setattr(auto_player, "command_pending", lambda: False)
    monkeypatch.setattr(
        auto_player, "latest_frame",
        lambda device, max_age: frame if device == "V1-4" else None,
    )
    monkeypatch.setattr(auto_player, "detect", lambda device, path: detection)
    monkeypatch.setattr(auto_player, "collect_frame", lambda frame, tag: None)

    result = auto_player.act_once({}, set(), {}, dry_run=True)

    assert result == "stop:V1-4:room_released"


def test_same_frame_detection_is_cached_across_polls(monkeypatch):
    frame = Path("cached-frame.png")
    detection = Detection(
        device="V1-4",
        frame=frame,
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=False,
        can_discard=False,
        discard_point=None,
        discard_decision=None,
    )
    calls = []
    monkeypatch.setattr(auto_player, "command_pending", lambda: False)
    monkeypatch.setattr(
        auto_player, "latest_frame",
        lambda device, max_age: frame if device == "V1-4" else None,
    )
    monkeypatch.setattr(
        auto_player, "detect",
        lambda device, path: calls.append(path) or detection,
    )
    cache = {}

    auto_player.act_once({}, set(), {}, cache, dry_run=True)
    auto_player.act_once({}, set(), {}, cache, dry_run=True)

    assert calls == [frame]


def test_hu_has_priority_over_pass(monkeypatch):
    frame = Path("hu-frame.png")
    detection = Detection(
        device="V1-5",
        frame=frame,
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=True,
        has_pass=True,
        can_discard=False,
        discard_point=None,
        discard_decision=None,
    )
    monkeypatch.setattr(auto_player, "command_pending", lambda: False)
    monkeypatch.setattr(
        auto_player, "latest_frame",
        lambda device, max_age: frame if device == "V1-5" else None,
    )
    monkeypatch.setattr(auto_player, "detect", lambda device, path: detection)

    assert auto_player.act_once({}, set(), dry_run=True) == "V1-5: hu"


def test_same_action_kind_requires_idle_before_repeating(monkeypatch):
    base = Detection(
        device="V1-4",
        frame=Path("frame-1.png"),
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=True,
        can_discard=False,
        discard_point=None,
        discard_decision=None,
    )
    current = {"frame": Path("frame-1.png"), "pass": True}
    monkeypatch.setattr(auto_player, "command_pending", lambda: False)
    monkeypatch.setattr(
        auto_player, "latest_frame",
        lambda device, max_age: current["frame"] if device == "V1-4" else None,
    )
    monkeypatch.setattr(
        auto_player, "detect",
        lambda device, path: replace(base, frame=path, has_pass=current["pass"]),
    )
    acted_frames = set()
    action_states = {}

    assert auto_player.act_once({}, acted_frames, action_states, dry_run=True) == "V1-4: pass"
    current["frame"] = Path("frame-2.png")
    assert auto_player.act_once({}, acted_frames, action_states, dry_run=True) == "idle"
    current.update({"frame": Path("frame-3.png"), "pass": False})
    assert auto_player.act_once({}, acted_frames, action_states, dry_run=True) == "idle"
    current.update({"frame": Path("frame-4.png"), "pass": True})
    assert auto_player.act_once({}, acted_frames, action_states, dry_run=True) == "V1-4: pass"


def test_simultaneous_passes_are_batched(monkeypatch):
    frames = {"V1-4": Path("v1-4.png"), "V1-5": Path("v1-5.png")}
    base = Detection(
        device="V1-4",
        frame=frames["V1-4"],
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=True,
        can_discard=False,
        discard_point=None,
        discard_decision=None,
    )
    monkeypatch.setattr(auto_player, "command_pending", lambda: False)
    monkeypatch.setattr(
        auto_player, "latest_frame",
        lambda device, max_age: frames.get(device),
    )
    monkeypatch.setattr(
        auto_player, "detect",
        lambda device, path: replace(base, device=device, frame=path),
    )
    action_states = {}

    result = auto_player.act_once({}, set(), action_states, dry_run=True)

    assert result == "batch: V1-4 pass, V1-5 pass"
    assert action_states == {
        "V1-4": "response:visible",
        "V1-5": "response:visible",
    }


def test_new_visual_state_can_repeat_same_action_without_idle(monkeypatch):
    base = Detection(
        device="V1-4",
        frame=Path("frame-1.png"),
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=True,
        can_discard=False,
        discard_point=None,
        discard_decision=None,
        state_signature="state-a",
    )
    current = {"frame": Path("frame-1.png"), "signature": "state-a"}
    monkeypatch.setattr(auto_player, "command_pending", lambda: False)
    monkeypatch.setattr(
        auto_player, "latest_frame",
        lambda device, max_age: current["frame"] if device == "V1-4" else None,
    )
    monkeypatch.setattr(
        auto_player, "detect",
        lambda device, path: replace(
            base, frame=path, state_signature=current["signature"]
        ),
    )
    action_states = {}

    assert auto_player.act_once({}, set(), action_states, dry_run=True) == "V1-4: pass"
    current.update({"frame": Path("frame-2.png"), "signature": "state-b"})
    assert auto_player.act_once({}, set(), action_states, dry_run=True) == "V1-4: pass"


def test_visual_state_signature_ignores_clock_region():
    first = np.zeros((720, 1280, 3), dtype=np.uint8)
    second = first.copy()
    second[40:100, 140:300] = 255

    assert visual_state_signature(first) == visual_state_signature(second)

    second[390:450, 500:650] = 255
    assert visual_state_signature(first) != visual_state_signature(second)


def test_discard_stays_locked_when_selected_tile_changes_visual_state():
    first = Detection(
        device="V1-7",
        frame=Path("discard-a.png"),
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=False,
        can_discard=True,
        discard_point=(400, 665),
        discard_decision={},
        state_signature="before-selection",
        discard_turn_signature="turn-23",
    )
    second = replace(
        first, frame=Path("discard-b.png"), state_signature="raised-tile",
    )

    assert auto_player.detection_action_state(
        first, "discard",
    ) == "discard:turn-23"
    assert auto_player.detection_action_state(
        second, "discard",
    ) == "discard:turn-23"


def test_global_event_changes_do_not_unlock_the_same_discard_turn():
    first = Detection(
        device="V1-7",
        frame=Path("discard-event-a.png"),
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=False,
        can_discard=True,
        discard_point=(400, 665),
        discard_decision={},
        state_signature="before-selection",
        discard_turn_signature="turn-a",
        action_event_id=227,
    )
    animated = replace(
        first,
        frame=Path("discard-event-b.png"),
        state_signature="raised-tile",
        action_event_id=228,
    )
    next_turn = replace(
        animated,
        frame=Path("discard-event-c.png"),
        discard_turn_signature="turn-b",
        action_event_id=229,
    )

    assert auto_player.detection_action_state(
        first, "discard",
    ) == "discard:turn-a"
    assert auto_player.detection_action_state(
        animated, "discard",
    ) == "discard:turn-a"
    assert auto_player.detection_action_state(
        next_turn, "discard",
    ) == "discard:turn-b"


def test_later_discard_turn_is_not_locked_without_an_idle_frame():
    first = Detection(
        device="V1-7",
        frame=Path("discard-a.png"),
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=False,
        can_discard=True,
        discard_point=(400, 665),
        discard_decision={},
        discard_turn_signature="turn-23",
    )
    second = replace(
        first,
        frame=Path("discard-b.png"),
        discard_turn_signature="turn-22",
    )

    assert auto_player.detection_action_state(
        first, "discard",
    ) != auto_player.detection_action_state(second, "discard")


def test_room604827_public_progress_unlocks_same_wall_discard_turn():
    fixture_dir = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260807-discard-progress-lock-room604827"
    )
    paths = [
        fixture_dir / "room604827-v1-6-discard-event2600.png",
        fixture_dir / "room604827-v1-6-next-discard-event2602.png",
    ]
    templates = auto_player.hand_reader.load_templates()
    states = []
    for path in paths:
        img = auto_player.cv2.imread(str(path))
        assert img is not None
        hand = auto_player.hand_reader.read_hand_image(img, templates)
        layouts = auto_player.detect_meld_pile_layouts(img, templates)
        discards = auto_player.detect_discard_piles(img, templates)
        decision = auto_player.choose_strategy_discard_state(
            hand, layouts, discards,
        )
        states.append({
            "wall_signature": auto_player.discard_turn_state_signature(img),
            "progress_signature": auto_player.discard_turn_state_signature(
                img,
                pile_layouts=layouts,
                discard_piles=discards,
            ),
            "decision": decision,
            "self_discard_slots": discards["self"]["detected_count"],
            "self_meld_slots": sum(
                column["visible_slots"]
                for column in layouts["self"]["columns"]
            ),
        })

    first, second = states
    assert first["wall_signature"] == second["wall_signature"]
    assert first["wall_signature"] == "3fc55ad809dd4a24"
    assert first["progress_signature"] != second["progress_signature"]
    assert (first["self_discard_slots"], first["self_meld_slots"]) == (0, 3)
    assert (second["self_discard_slots"], second["self_meld_slots"]) == (1, 4)
    assert first["decision"]["code"] == "U9"
    assert second["decision"]["code"] == "L10"
    assert second["decision"]["confidence"] >= 0.79
    assert second["decision"]["hand_quality"]["strategy_ready"] is True

    first_detection = Detection(
        device="V1-6",
        frame=paths[0],
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=False,
        can_discard=True,
        discard_point=first["decision"]["point"],
        discard_decision=first["decision"],
        discard_turn_signature=first["progress_signature"],
        action_event_id=2600,
        controller_epoch="fixture-room604827",
    )
    second_detection = replace(
        first_detection,
        frame=paths[1],
        discard_point=second["decision"]["point"],
        discard_decision=second["decision"],
        discard_turn_signature=second["progress_signature"],
        action_event_id=2602,
    )
    assert auto_player.detection_action_state(
        first_detection, "discard",
    ) != auto_player.detection_action_state(second_detection, "discard")


def test_unresolved_discard_is_rechecked_on_a_fresh_frame(monkeypatch):
    current = {"detection": Detection(
        device="V1-7",
        frame=Path("review.png"),
        has_system_settings=False,
        has_permission=False,
        has_final_score=False,
        has_welfare_popup=False,
        has_player_info_popup=False,
        has_popup_confirm=False,
        has_submit_selected=False,
        has_confirm=False,
        has_ready=False,
        has_hu=False,
        has_pass=False,
        can_discard=True,
        discard_point=None,
        discard_decision={"reason": "minimum confidence is too low"},
        action_event_id=22,
        controller_epoch="controller-a",
        discard_turn_signature="turn-22",
        state_signature="review-state",
    )}
    clock = {"now": 100.0}
    monkeypatch.setattr(auto_player.time, "time", lambda: clock["now"])
    monkeypatch.setattr(auto_player, "command_pending", lambda: False)
    monkeypatch.setattr(
        auto_player, "latest_frame",
        lambda device, max_age: (
            current["detection"].frame if device == "V1-7" else None
        ),
    )
    monkeypatch.setattr(
        auto_player,
        "detect",
        lambda device, path: current["detection"],
    )
    cooldown = {}
    acted_frames = set()
    action_states = {}

    assert auto_player.act_once(
        cooldown,
        acted_frames,
        action_states,
        devices=["V1-7"],
        dry_run=True,
    ).startswith("needs-review:V1-7:discard:")
    assert "V1-7" not in action_states

    current["detection"] = replace(
        current["detection"],
        frame=Path("review-improved.png"),
        discard_point=(500, 665),
        discard_decision={"code": "U5", "decision_mode": "strict"},
    )
    clock["now"] = 100.5
    assert auto_player.act_once(
        cooldown,
        acted_frames,
        action_states,
        devices=["V1-7"],
        dry_run=True,
    ) == "idle"

    clock["now"] = 101.25
    assert auto_player.act_once(
        cooldown,
        acted_frames,
        action_states,
        devices=["V1-7"],
        dry_run=True,
        allow_discard=True,
    ) == "V1-7: discard U5 from 500,665"


def _room438325_post_chi_u8_fixture():
    fixture_dir = (
        Path(__file__).parent
        / "cv_fixtures"
        / "20260813-post-chi-top-u8-room438325"
    )
    frame = fixture_dir / "room438325-v1-4-discard-event873.png"
    img = auto_player.cv2.imread(str(frame))
    assert img is not None
    return img, frame


def test_room438325_scoped_u8_template_restores_strict_discard():
    img, _frame = _room438325_post_chi_u8_fixture()
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(img, templates)
    observations = {
        item["position_key"]: item
        for item in hand["observations"]
    }

    assert observations["top:697:1"]["code"] == "U8"
    assert observations["top:697:1"]["confidence"] >= 0.98
    assert observations["top:697:2"]["code"] == "L8"
    assert observations["top:779:1"]["code"] == "L9"

    decision = auto_player.choose_strategy_discard(img)

    assert decision["status"] == "recommendation"
    assert decision["decision_mode"] == "strict"
    assert decision["code"] == "U7"
    assert decision["confidence"] >= 0.80
    assert decision["ranked_options"][0]["shanten_after"] == 0
    assert decision["hand_quality"]["visible_total"] == 15
    assert decision["hand_quality"]["unknown_count"] == 0
    assert decision["hand_quality"]["threshold"] == 0.65


def test_room438325_u8_template_does_not_relax_nearby_top_positions():
    img, _frame = _room438325_post_chi_u8_fixture()
    templates = auto_player.hand_reader.load_templates()
    hand = auto_player.hand_reader.read_hand_image(img, templates)
    observations = {
        item["position_key"]: item
        for item in hand["observations"]
    }

    assert observations["top:697:2"]["best_code"] == "L8"
    assert observations["top:779:1"]["best_code"] == "L9"
    assert observations["top:697:2"]["confidence"] >= 0.90
    assert observations["top:779:1"]["confidence"] >= 0.70


def _single_substitution_post_peng_state():
    top = [
        ("U2", 0.93),
        ("U3", 0.80),
        ("L3", 0.82),
        ("L1", 0.70),
        ("?", 0.68),
    ]
    bottom = [
        ("U2", 0.78),
        ("U3", 0.99),
        ("L4", 0.76),
        ("U4", 0.84),
    ]
    bottom_positions = []
    for index, ((code, confidence), x) in enumerate(
        zip(bottom, (412, 494, 575, 656), strict=True),
    ):
        bottom_positions.append({
            "x": x,
            "y": 619,
            "w": 82,
            "h": 93,
            "position_key": f"bottom:{x}",
            "recognition": {
                "best_code": code,
                "confidence": confidence,
                "runner_up_code": "U9",
                "runner_up_confidence": 0.28,
                "margin": 0.47,
                "ambiguous": False,
            },
        })
    hand = {
        "top": top,
        "bottom": bottom,
        "codes": [code for code, _confidence in top + bottom],
        "detected_count": 9,
        "positions": {
            "top": [
                {
                    "x": 417 + index * 81,
                    "y": 540,
                    "w": 72,
                    "h": 78,
                    "level": 1,
                    "position_key": f"top:{index}",
                    "recognition": {
                        "best_code": code if code != "?" else "U4",
                        "confidence": confidence,
                        "margin": 0.01 if code == "?" else 0.30,
                        "ambiguous": code == "?",
                    },
                }
                for index, (code, confidence) in enumerate(top)
            ],
            "bottom": bottom_positions,
        },
    }
    pile_layouts = {
        "self": {
            "column_count": 2,
            "tile_identity_pending": False,
            "columns": [
                {
                    "type_hint": "chi",
                    "visible_slots": 3,
                    "face_count": 3,
                    "back_count": 0,
                    "visible_tiles": [
                        {"code": "U7", "confidence": 0.80},
                        {"code": "U8", "confidence": 0.80},
                        {"code": "U9", "confidence": 0.80},
                    ],
                },
                {
                    "type_hint": "peng",
                    "visible_slots": 3,
                    "face_count": 3,
                    "back_count": 0,
                    "visible_tiles": [
                        {
                            "code": "L1",
                            "confidence": 0.90,
                            "ambiguous": False,
                        },
                        {
                            "code": "L1",
                            "confidence": 0.94,
                            "ambiguous": False,
                        },
                        {
                            "code": "L1",
                            "confidence": 0.89,
                            "ambiguous": False,
                        },
                    ],
                    "identity_resolution": {"clear_top_choice": True},
                },
            ],
        },
    }
    decision = {
        "point": None,
        "code": None,
        "status": "needs_review",
        "hand_quality": {
            "closed_tile_count": 9,
            "unknown_count": 1,
            "reasons": ["1 hand tile(s) are unknown"],
            "proven_visible_quad_count": 0,
            "inferred_occluded_quad_count": 0,
        },
    }
    previous_codes = [
        "L1", "U2", "U3", "L3", "L4", "U4",
        "L1", "U2", "U3", "L4", "U4",
    ]
    floor = {
        "claim_action": "peng",
        "claim_event_id": 24,
        "discard_event_id": 26,
        "event_gap": 2,
        "controller_epoch": "controller-a",
        "pre_claim_hand_codes": previous_codes,
        "pre_claim_hand_is_exact": True,
        "claim_code": "L1",
        "claim_support_tiles": ["L1", "L1"],
        "planned_post_claim_discard": "L4",
        "group_floor": 2,
        "meld_tile_floor": 6,
        "strict_claim_hand_receipt": {
            "schema": "mayou.strict-claim-hand-receipt.v1",
            "codes": previous_codes,
            "sample_sha256": "a" * 64,
            "rows": {
                "top": [
                    {"code": "L4", "confidence": 0.84},
                ],
                "bottom": [
                    {"code": "L4", "confidence": 0.93},
                ],
            },
        },
    }
    return hand, pile_layouts, decision, floor


def test_post_peng_exact_plan_survives_one_unrelated_ocr_substitution(
    monkeypatch,
):
    hand, pile_layouts, decision, floor = (
        _single_substitution_post_peng_state()
    )
    monkeypatch.setattr(
        auto_player,
        "pile_strategy_signals",
        lambda _layouts, _discards: {"pao_danger_tiles": []},
    )

    recovered = auto_player.baseline_recent_peng_planned_discard_fallback(
        hand,
        pile_layouts,
        {},
        decision,
        floor,
    )

    assert recovered["point"] == (616, 665)
    assert recovered["code"] == "L4"
    assert recovered["decision_mode"] == (
        "baseline_recent_peng_planned_receipt"
    )
    proof = recovered["ambiguity_recovery"]
    assert proof["unexpected_known_tile_count"] == 1
    assert proof["unexplained_missing_tile_count"] == 1
    assert proof["exact_peng_group_visible"] is True


def test_post_peng_exact_plan_rejects_pao_danger_or_two_substitutions(
    monkeypatch,
):
    hand, pile_layouts, decision, floor = (
        _single_substitution_post_peng_state()
    )
    monkeypatch.setattr(
        auto_player,
        "pile_strategy_signals",
        lambda _layouts, _discards: {"pao_danger_tiles": ["L4"]},
    )
    rejected_danger = (
        auto_player.baseline_recent_peng_planned_discard_fallback(
            hand,
            pile_layouts,
            {},
            decision,
            floor,
        )
    )
    assert rejected_danger["point"] is None

    monkeypatch.setattr(
        auto_player,
        "pile_strategy_signals",
        lambda _layouts, _discards: {"pao_danger_tiles": []},
    )
    two_bad = deepcopy(hand)
    two_bad["top"][0] = ("L2", 0.93)
    two_bad["codes"] = [
        code for code, _confidence in two_bad["top"] + two_bad["bottom"]
    ]
    rejected_substitutions = (
        auto_player.baseline_recent_peng_planned_discard_fallback(
            two_bad,
            pile_layouts,
            {},
            decision,
            floor,
        )
    )
    assert rejected_substitutions["point"] is None


def test_nonbaseline_response_receives_verified_public_evidence(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        auto_player.hand_reader,
        "read_hand_image",
        lambda *_args, **_kwargs: {"hand": "verified"},
    )
    layouts = {"self": {"columns": []}}
    monkeypatch.setattr(
        auto_player,
        "detect_meld_pile_layouts",
        lambda *_args, **_kwargs: layouts,
    )
    monkeypatch.setattr(
        auto_player,
        "detect_discard_piles",
        lambda *_args, **_kwargs: {"public": "verified"},
    )
    monkeypatch.setattr(
        auto_player,
        "pile_strategy_signals",
        lambda *_args, **_kwargs: {
            "visible_public_counts": {"L4": 2},
            "pao_danger_tiles": ["U10"],
            "visible_discard_counts": {"L4": 1},
        },
    )
    monkeypatch.setattr(
        auto_player,
        "detect_response_offered_tile",
        lambda *_args, **_kwargs: {
            "visible": True,
            "code": "L1",
            "confidence": 0.99,
        },
    )

    def capture_peng(hand, self_layout, offered_code, **kwargs):
        captured.update({
            "hand": hand,
            "self_layout": self_layout,
            "offered_code": offered_code,
            **kwargs,
        })
        return {"take": False}

    monkeypatch.setattr(
        auto_player,
        "choose_peng_response_state",
        capture_peng,
    )

    auto_player.recognize_response_decisions(
        np.zeros((720, 1280, 3), dtype=np.uint8),
        chi_visible=False,
        peng_visible=True,
        strategy_profile="baseline_value_v2",
    )

    assert captured["visible_public_counts"] == {"L4": 2}
    assert captured["pao_danger_codes"] == {"U10"}
    assert captured["visible_discard_counts"] == {"L4": 1}
    assert captured["strategy_profile"] == "baseline_value_v2"
