from __future__ import annotations

import json
from pathlib import Path

import src.state.round_ledger as round_ledger
from src.state.round_ledger import RoundLedger


def observation(
    sequence: int,
    *,
    hand: list[str] | None = None,
    public: dict[str, int] | None = None,
    unknown_public: int = 0,
    actions: dict[str, bool] | None = None,
    mode: str = "production_single_view",
    room_code: str | None = None,
    room_stage: str = "monitoring",
) -> dict:
    actions = {"game_table": True, **(actions or {})}
    tiles = [
        {"code": code, "confidence": 0.9}
        for code in (hand or [])
    ]
    result = {
        "target_device": "V1-5",
        "created_at": f"frame-{sequence}",
        "provenance": {
            "mode": mode,
            "target_device": "V1-5",
            "strategy_input_devices": ["V1-5"],
            "strategy_eligible": True,
        },
        "bridge": {"decision_sequence": sequence},
        "decision": {"status": "observing", "action": None},
        "perception": {
            "actions": actions,
            "hand": {
                "tiles": tiles,
                "count": len(tiles),
                "recognized_count": len(tiles),
                "unknown_count": 0,
                "count_is_lower_bound": False,
            },
            "quality": {"hand_min_confidence": 0.9},
            "strategy_signals": {
                "visible_public_counts": public or {},
            },
            "discard_piles": {
                "self": {
                    "unknown_count": unknown_public,
                },
            },
            "meld_pile_layouts": {},
        },
    }
    if room_code is not None:
        result["room_context"] = {
            "room_code": room_code,
            "stage": room_stage,
        }
    return result


def confirmed_ledger(tmp_path: Path) -> RoundLedger:
    ledger = RoundLedger(target="V1-5", root=tmp_path)
    hand = ["L1", "L2", "L3"]
    ledger.observe(observation(1, hand=hand))
    ledger.observe(observation(2, hand=hand))
    return ledger


def test_requires_two_matching_hands_and_persists(tmp_path: Path) -> None:
    ledger = RoundLedger(target="V1-5", root=tmp_path)
    hand = ["L1", "L2", "L3"]

    first = ledger.observe(observation(1, hand=hand))
    second = ledger.observe(observation(2, hand=hand))

    assert first["phase"] == "waiting"
    assert second["phase"] == "active"
    assert second["self_hand"]["codes"] == hand
    assert second["health"]["strategy_safe"] is True
    assert (tmp_path / "V1-5" / "live.json").is_file()
    assert (
        tmp_path / "V1-5" / "rounds" / f"{second['round_id']}.jsonl"
    ).is_file()


def test_duplicate_supported_low_confidence_hand_updates_ledger(
    tmp_path: Path,
) -> None:
    ledger = confirmed_ledger(tmp_path)
    state = observation(3, hand=["L3", "L3", "U5"])
    state["perception"]["hand"]["tiles"][1]["confidence"] = 0.62
    state["perception"]["quality"]["hand_min_confidence"] = 0.62

    first = ledger.observe(state)
    state["bridge"]["decision_sequence"] = 4
    second = ledger.observe(state)

    assert first["self_hand"]["codes"] == ["L1", "L2", "L3"]
    assert second["self_hand"]["codes"] == ["L3", "L3", "U5"]
    assert second["self_hand"]["confidence"] == 0.62
    assert second["health"]["strategy_safe"] is True


def test_unsupported_low_confidence_hand_does_not_update_ledger(
    tmp_path: Path,
) -> None:
    ledger = confirmed_ledger(tmp_path)
    state = observation(3, hand=["L3", "U5"])
    state["perception"]["hand"]["tiles"][0]["confidence"] = 0.62
    state["perception"]["quality"]["hand_min_confidence"] = 0.62

    ledger.observe(state)
    state["bridge"]["decision_sequence"] = 4
    result = ledger.observe(state)

    assert result["self_hand"]["codes"] == ["L1", "L2", "L3"]


def test_cross_view_observation_cannot_mutate_ledger(tmp_path: Path) -> None:
    ledger = RoundLedger(target="V1-5", root=tmp_path)

    result = ledger.observe(
        observation(1, hand=["L1"], mode="development_cross_view"),
    )

    assert result["phase"] == "waiting"
    assert result["self_hand"]["codes"] == []
    assert result["health"]["status"] == "source_rejected"
    assert result["health"]["strategy_safe"] is False


def test_public_counts_are_confirmed_and_monotonic(tmp_path: Path) -> None:
    ledger = confirmed_ledger(tmp_path)
    hand = ["L1", "L2", "L3"]

    ledger.observe(observation(3, hand=hand, public={"U4": 1}))
    increased = ledger.observe(
        observation(4, hand=hand, public={"U4": 1}),
    )
    ledger.observe(observation(5, hand=hand, public={}))
    decreased = ledger.observe(observation(6, hand=hand, public={}))

    assert increased["public_counts"] == {"U4": 1}
    assert decreased["public_counts"] == {"U4": 1}
    assert decreased["remaining_counts"]["U4"] == 3
    assert any(
        event["type"] == "public_tiles_confirmed"
        for event in decreased["events"]
    )


def test_public_counts_catch_up_after_intermediate_animation_is_missed(
    tmp_path: Path,
) -> None:
    ledger = confirmed_ledger(tmp_path)
    hand = ["L1", "L2", "L3"]

    ledger.observe(observation(3, hand=hand, public={"U4": 3}))
    caught_up = ledger.observe(
        observation(4, hand=hand, public={"U4": 3}),
    )
    later_miss = ledger.observe(observation(5, hand=hand, public={}))

    assert caught_up["public_counts"] == {"U4": 3}
    event = next(
        event
        for event in caught_up["events"]
        if event["type"] == "public_tiles_confirmed"
    )
    assert event["previous_count"] == 0
    assert event["count"] == 3
    assert event["delta"] == 3
    assert later_miss["public_counts"] == {"U4": 3}


def test_settings_detour_marks_gap_without_clearing_facts(
    tmp_path: Path,
) -> None:
    ledger = confirmed_ledger(tmp_path)
    before = ledger.snapshot()
    detour = observation(
        3,
        actions={"game_table": False, "system_settings": True},
    )
    detour["perception"] = None

    after = ledger.observe(detour)

    assert after["round_id"] == before["round_id"]
    assert after["self_hand"] == before["self_hand"]
    assert after["health"]["status"] == "video_gap"
    assert after["health"]["strategy_safe"] is False


def test_settlement_preserves_round_until_new_stable_deal(
    tmp_path: Path,
) -> None:
    ledger = confirmed_ledger(tmp_path)
    old = ledger.snapshot()
    settled_state = observation(
        3,
        hand=["L1", "L2", "L3"],
        actions={"round_settlement": True},
    )

    settled = ledger.observe(settled_state)
    ledger.observe(observation(4, hand=["U1", "U2"]))
    new_round = ledger.observe(observation(5, hand=["U1", "U2"]))

    assert settled["phase"] == "settled"
    assert new_round["phase"] == "active"
    assert new_round["round_id"] != old["round_id"]
    assert new_round["public_counts"] == {}
    assert (
        tmp_path / "V1-5" / "last_completed.json"
    ).is_file()


def test_settled_ledger_ignores_next_deal_public_noise_until_hand_starts(
    tmp_path: Path,
) -> None:
    ledger = confirmed_ledger(tmp_path)
    hand = ["L1", "L2", "L3"]
    ledger.observe(observation(3, hand=hand, public={"U4": 1}))
    ledger.observe(observation(4, hand=hand, public={"U4": 1}))
    ledger.observe(observation(
        5,
        hand=hand,
        actions={"round_settlement": True},
    ))
    armed = ledger.observe(observation(
        6,
        actions={"ready": True},
    ))

    noisy = ledger.observe(observation(
        7,
        public={"U4": 3, "U5": 3},
    ))

    assert armed["awaiting_next_round"] is True
    assert noisy["phase"] == "settled"
    assert noisy["public_counts"] == {"U4": 1}
    armed_index = max(
        event["index"]
        for event in noisy["events"]
        if event["type"] == "next_round_armed"
    )
    assert not any(
        event["type"] == "public_tiles_confirmed"
        for event in noisy["events"]
        if event["index"] > armed_index
    )

    ledger.observe(observation(8, hand=["U1", "U2"]))
    started = ledger.observe(observation(9, hand=["U1", "U2"]))
    assert started["phase"] == "active"
    assert started["public_counts"] == {}


def test_last_completed_never_regresses_to_older_or_active_round(
    tmp_path: Path,
) -> None:
    ledger = confirmed_ledger(tmp_path)
    first_round = ledger.snapshot()
    ledger.observe(observation(
        3,
        hand=["L1", "L2", "L3"],
        actions={"round_settlement": True},
    ))
    ledger.observe(observation(4, hand=["U1", "U2"]))
    ledger.observe(observation(5, hand=["U1", "U2"]))
    completed_path = tmp_path / "V1-5" / "last_completed.json"
    completed = json.loads(completed_path.read_text(encoding="utf-8"))
    assert completed["round_id"] == first_round["round_id"]
    assert completed["phase"] == "settled"

    active = ledger.snapshot()
    ledger._state = active
    ledger._persist(final=True)
    assert json.loads(completed_path.read_text(encoding="utf-8")) == completed

    stale = dict(completed)
    stale["round_id"] = completed["round_id"].rsplit("-", 1)[0] + "-0"
    stale["revision"] = 999
    ledger._state = stale
    ledger._persist(final=True)
    assert json.loads(completed_path.read_text(encoding="utf-8")) == completed


def test_settlement_updates_last_completed_without_successor_round(
    tmp_path: Path,
) -> None:
    ledger = confirmed_ledger(tmp_path)
    round_id = ledger.snapshot()["round_id"]

    settled = ledger.observe(observation(
        3,
        hand=["L1", "L2", "L3"],
        actions={"round_settlement": True},
    ))

    completed = json.loads(
        (tmp_path / "V1-5" / "last_completed.json").read_text(
            encoding="utf-8",
        ),
    )
    assert settled["phase"] == "settled"
    assert completed["round_id"] == round_id
    assert completed["phase"] == "settled"


def test_settlement_creates_provisional_round_without_stable_hand(
    tmp_path: Path,
) -> None:
    ledger = RoundLedger(target="V1-5", root=tmp_path)
    ledger.observe(observation(
        1,
        room_code="123456",
        actions={"game_table": False, "dealing": True},
    ))

    settled = ledger.observe(observation(
        2,
        room_code="123456",
        actions={"round_settlement": True},
    ))

    assert settled["phase"] == "settled"
    assert settled["round_id"] is not None
    started = next(
        event
        for event in settled["events"]
        if event["type"] == "round_started"
    )
    assert started["provisional"] is True
    assert started["trigger"] == "settlement_before_stable_hand"


def test_ready_arms_distinct_short_round_before_next_settlement(
    tmp_path: Path,
) -> None:
    ledger = RoundLedger(target="V1-5", root=tmp_path)
    hand = ["L1", "L2", "L3"]
    ledger.observe(observation(
        1, hand=hand, room_code="123456",
    ))
    active = ledger.observe(observation(
        2, hand=hand, room_code="123456",
    ))
    ledger.observe(observation(
        3,
        hand=hand,
        room_code="123456",
        actions={"round_settlement": True},
    ))
    armed = ledger.observe(observation(
        4,
        room_code="123456",
        actions={"ready": True},
    ))

    settled = ledger.observe(observation(
        5,
        room_code="123456",
        actions={"round_settlement": True},
    ))

    assert armed["awaiting_next_round"] is True
    assert settled["phase"] == "settled"
    assert settled["round_id"] != active["round_id"]
    assert settled["awaiting_next_round"] is False
    assert settled["events"][0]["type"] == "round_started"
    assert settled["events"][0]["provisional"] is True


def test_repeated_settlement_without_ready_does_not_split_round(
    tmp_path: Path,
) -> None:
    ledger = RoundLedger(target="V1-5", root=tmp_path)
    hand = ["L1", "L2", "L3"]
    ledger.observe(observation(
        1, hand=hand, room_code="123456",
    ))
    active = ledger.observe(observation(
        2, hand=hand, room_code="123456",
    ))
    ledger.observe(observation(
        3,
        hand=hand,
        room_code="123456",
        actions={"round_settlement": True},
    ))

    repeated = ledger.observe(observation(
        4,
        room_code="123456",
        actions={"round_settlement": True},
    ))

    assert repeated["round_id"] == active["round_id"]


def test_room_change_clears_settled_facts_before_next_hand(
    tmp_path: Path,
) -> None:
    ledger = RoundLedger(target="V1-5", root=tmp_path)
    hand = ["L1", "L2", "L3"]
    ledger.observe(observation(1, hand=hand, room_code="123456"))
    active = ledger.observe(
        observation(2, hand=hand, public={"U4": 1}, room_code="123456"),
    )
    ledger.observe(observation(
        3,
        hand=hand,
        room_code="123456",
        actions={"round_settlement": True},
    ))

    switched = ledger.observe(observation(
        4,
        room_code="654321",
        room_stage="joining",
        actions={"game_table": False},
    ))

    assert active["room_code"] == "123456"
    assert switched["room_code"] == "654321"
    assert switched["phase"] == "waiting"
    assert switched["round_id"] is None
    assert switched["self_hand"]["codes"] == []
    assert switched["public_counts"] == {}
    assert switched["events"][-1]["type"] == "room_changed"
    assert switched["events"][-1]["previous_room_code"] == "123456"


def test_room_identity_survives_new_round_start(tmp_path: Path) -> None:
    ledger = RoundLedger(target="V1-5", root=tmp_path)
    hand = ["U1", "U2", "U3"]

    ledger.observe(observation(1, room_code="654321"))
    ledger.observe(observation(2, hand=hand, room_code="654321"))
    active = ledger.observe(observation(3, hand=hand, room_code="654321"))

    assert active["phase"] == "active"
    assert active["room_code"] == "654321"
    assert active["room_stage"] == "monitoring"


def test_settled_round_accepts_one_repeated_borderline_start_tile(
    tmp_path: Path,
) -> None:
    ledger = confirmed_ledger(tmp_path)
    old_round_id = ledger.snapshot()["round_id"]
    ledger.observe(observation(
        3,
        hand=["L1", "L2", "L3"],
        actions={"round_settlement": True},
    ))
    new_hand = [
        "L1", "L1", "L2", "L2", "L3",
        "L3", "L4", "L4", "L5", "L5",
        "U1", "U2", "U3", "U4", "U5",
    ]
    result = None
    for sequence in (4, 5, 6):
        state = observation(
            sequence,
            hand=new_hand,
            actions={"discard_guide": True},
        )
        state["perception"]["hand"]["tiles"][10]["confidence"] = 0.62
        state["perception"]["quality"]["hand_min_confidence"] = 0.62
        result = ledger.observe(state)

    assert result["phase"] == "active"
    assert result["round_id"] != old_round_id
    assert result["self_hand"]["codes"] == sorted(new_hand)
    assert result["self_hand"]["confirmation_source"] == (
        "repeated_degraded_round_start"
    )
    assert result["health"]["strategy_safe"] is True


def test_settled_round_accepts_one_stable_low_confidence_start_tile(
    tmp_path: Path,
) -> None:
    ledger = confirmed_ledger(tmp_path)
    old_round_id = ledger.snapshot()["round_id"]
    ledger.observe(observation(
        3,
        hand=["L1", "L2", "L3"],
        actions={"round_settlement": True},
    ))
    new_hand = [
        "L1", "L1", "L2", "L2", "L3",
        "L3", "L4", "L4", "L5", "L5",
        "U1", "U2", "U3", "U4", "U5",
    ]
    result = None
    for sequence in (4, 5, 6, 7):
        state = observation(
            sequence,
            hand=new_hand,
            actions={"discard_guide": True},
        )
        state["perception"]["hand"]["tiles"][10]["confidence"] = 0.41
        state["perception"]["quality"]["hand_min_confidence"] = 0.41
        result = ledger.observe(state)
        assert result["phase"] == "settled"

    state = observation(
        8,
        hand=new_hand,
        actions={"discard_guide": True},
    )
    state["perception"]["hand"]["tiles"][10]["confidence"] = 0.41
    state["perception"]["quality"]["hand_min_confidence"] = 0.41
    result = ledger.observe(state)

    assert result["phase"] == "active"
    assert result["round_id"] != old_round_id
    assert result["self_hand"]["codes"] == sorted(new_hand)
    assert result["self_hand"]["confirmation_source"] == (
        "repeated_degraded_round_start"
    )


def test_settled_round_recovers_from_stable_response_with_known_meld(
    tmp_path: Path,
) -> None:
    ledger = confirmed_ledger(tmp_path)
    old_round_id = ledger.snapshot()["round_id"]
    ledger.observe(observation(
        3,
        hand=["L1", "L2", "L3"],
        actions={"round_settlement": True},
    ))
    response_hand = [
        "L3", "L5", "L5", "L7",
        "U2", "U3", "U4", "U5", "U6", "U6", "U8",
    ]
    result = None
    for sequence in (4, 5):
        state = observation(
            sequence,
            hand=response_hand,
            public={"L8": 3},
            actions={
                "action_bar": True,
                "chi_button": True,
                "pass_button": True,
            },
        )
        state["perception"]["hand"]["count_is_lower_bound"] = True
        state["perception"]["meld_pile_layouts"] = {
            "self": {
                "column_count": 1,
                "columns": [{
                    "visible_slots": 3,
                    "type_hint": "kan_or_wei",
                }],
            },
        }
        result = ledger.observe(state)

    assert result["phase"] == "active"
    assert result["round_id"] != old_round_id
    assert result["self_hand"]["codes"] == sorted(response_hand)
    assert result["self_hand"]["confirmation_source"] == (
        "stable_in_progress_response"
    )
    assert result["health"]["strategy_safe"] is True
    assert result["public_counts"] == {}


def test_settled_round_recovers_from_stable_fourteen_tile_response(
    tmp_path: Path,
) -> None:
    ledger = confirmed_ledger(tmp_path)
    old_round_id = ledger.snapshot()["round_id"]
    ledger.observe(observation(
        3,
        hand=["L1", "L2", "L3"],
        actions={"round_settlement": True},
    ))
    response_hand = [
        "L2", "L3", "L4", "L5", "L7",
        "U1", "U2", "U5", "U5", "U6", "U6", "U7", "U8", "U10",
    ]
    result = None
    for sequence in (4, 5):
        state = observation(
            sequence,
            hand=response_hand,
            actions={
                "action_bar": True,
                "chi_button": True,
                "pass_button": True,
            },
        )
        state["perception"]["hand"]["count_is_lower_bound"] = True
        result = ledger.observe(state)

    assert result["phase"] == "active"
    assert result["round_id"] != old_round_id
    assert result["self_hand"]["codes"] == sorted(response_hand)
    assert result["self_hand"]["confirmation_source"] == (
        "stable_in_progress_response"
    )
    assert result["health"]["strategy_safe"] is True


def test_degraded_round_start_rejects_two_low_confidence_tiles(
    tmp_path: Path,
) -> None:
    ledger = RoundLedger(target="V1-5", root=tmp_path)
    hand = [
        "L1", "L1", "L2", "L2", "L3",
        "L3", "L4", "L4", "L5", "L5",
        "U1", "U2", "U3", "U4", "U5",
    ]
    result = None
    for sequence in (1, 2, 3, 4):
        state = observation(
            sequence,
            hand=hand,
            actions={"discard_guide": True},
        )
        state["perception"]["hand"]["tiles"][10]["confidence"] = 0.61
        state["perception"]["hand"]["tiles"][11]["confidence"] = 0.62
        state["perception"]["quality"]["hand_min_confidence"] = 0.61
        result = ledger.observe(state)

    assert result["phase"] == "waiting"
    assert result["self_hand"]["confirmed"] is False


def test_conservation_conflict_demotes_public_identity_to_unknown(
    tmp_path: Path,
) -> None:
    ledger = RoundLedger(target="V1-5", root=tmp_path)
    hand = ["L1", "L1", "L1", "L1"]
    ledger.observe(observation(1, hand=hand, public={"L1": 1}))
    ledger.observe(
        observation(2, hand=hand, public={"L1": 1}),
    )
    result = ledger.observe(
        observation(3, hand=hand, public={"L1": 1}),
    )

    assert result["public_counts"] == {}
    assert result["rejected_public_counts"] == {"L1": 1}
    assert result["unknown_public_slots"] == 1
    assert result["visual_identity_unknown_slots"] == 0
    assert result["public_overlap_ambiguity_slots"] == 0
    assert result["conservation_conflict_unknown_slots"] == 1
    assert result["invariants"]["conservation_ok"] is True
    assert result["invariants"]["conflicts"] == {}
    assert result["health"]["status"] == "verified"
    assert result["health"]["strategy_safe"] is True
    assert result["health"]["counter_exact"] is False


def test_confirmed_four_tile_group_reduces_remaining_to_zero(
    tmp_path: Path,
) -> None:
    ledger = confirmed_ledger(tmp_path)

    def quad_state(sequence: int) -> dict:
        state = observation(
            sequence,
            hand=["L1", "L2", "L3"],
            public={"U6": 4},
        )
        state["perception"]["strategy_signals"]["public_groups"] = [{
            "key": "self:1004",
            "seat": "self",
            "x": 1004,
            "size": 4,
            "type_hint": "ti_or_pao",
            "same_tile": True,
            "identity": "U6",
            "identity_candidates": [{
                "code": "U6",
                "confidence": 0.99,
                "ambiguous": False,
            }],
        }]
        return state

    ledger.observe(quad_state(3))
    result = ledger.observe(quad_state(4))

    assert result["public_counts"]["U6"] == 4
    assert result["public_groups"]["self:1004"]["identity"] == "U6"
    assert result["remaining_counts"]["U6"] == 0
    assert result["remaining_ranges"]["U6"] == {"min": 0, "max": 0}
    assert result["unknown_public_slots"] == 0


def test_unresolved_same_tile_group_produces_candidate_ranges(
    tmp_path: Path,
) -> None:
    ledger = confirmed_ledger(tmp_path)
    state = observation(3, hand=["L1", "L2", "L3"])
    state["perception"]["strategy_signals"]["public_groups"] = [{
        "key": "left:163",
        "seat": "left",
        "x": 163,
        "size": 4,
        "type_hint": "ti_or_pao",
        "same_tile": True,
        "identity": None,
        "identity_candidates": [{
            "code": "U6",
            "ambiguous": True,
            "candidates": [
                {"code": "U6", "confidence": 0.64},
                {"code": "U9", "confidence": 0.62},
            ],
        }],
    }]
    state["perception"]["meld_pile_layouts"] = {
        "left": {
            "columns": [{
                "visible_slots": 4,
                "same_tile_group": True,
                "visible_tiles": [],
                "slots": [
                    {"state": "face"},
                    {"state": "back"},
                    {"state": "back"},
                    {"state": "back"},
                ],
            }],
        },
    }

    result = ledger.observe(state)

    assert result["unknown_public_slots"] == 4
    assert result["visual_identity_unknown_slots"] == 4
    assert result["public_overlap_ambiguity_slots"] == 0
    assert result["conservation_conflict_unknown_slots"] == 0
    assert result["remaining_ranges"]["U6"] == {"min": 0, "max": 4}
    assert result["remaining_ranges"]["U9"] == {"min": 0, "max": 4}
    assert result["remaining_ranges"]["L4"] == {"min": 4, "max": 4}
    assert result["health"]["counter_exact"] is False


def test_visual_discard_meld_overlap_is_not_double_counted(
    tmp_path: Path,
) -> None:
    ledger = confirmed_ledger(tmp_path)

    def overlap_state(sequence: int) -> dict:
        state = observation(
            sequence,
            hand=["L1", "L2", "L3"],
            public={"U4": 3},
        )
        signals = state["perception"]["strategy_signals"]
        signals.update({
            "physical_public_lower_bounds": {"U4": 3},
            "visual_public_counts": {"U4": 4},
            "overlap_ambiguities": [{
                "code": "U4",
                "discard_count": 1,
                "meld_count": 3,
                "min_public_count": 3,
                "max_public_count": 4,
            }],
            "public_groups": [{
                "key": "left:163",
                "seat": "left",
                "x": 163,
                "size": 3,
                "type_hint": "peng",
                "same_tile": True,
                "identity": "U4",
                "identity_candidates": [],
            }],
        })
        state["perception"]["discard_piles"] = {
            "right": {
                "detected_count": 1,
                "recognized_count": 1,
                "unknown_count": 0,
                "tiles": [{"code": "U4", "confidence": 0.9}],
            },
        }
        state["perception"]["meld_pile_layouts"] = {
            "left": {
                "columns": [{
                    "visible_slots": 3,
                    "visible_tiles": [{
                        "code": "U4",
                        "confidence": 0.9,
                    }],
                    "slots": [
                        {"state": "face"},
                        {"state": "back"},
                        {"state": "back"},
                    ],
                }],
            },
        }
        return state

    ledger.observe(overlap_state(3))
    result = ledger.observe(overlap_state(4))

    assert result["public_counts"]["U4"] == 3
    assert result["visual_public_counts"]["U4"] == 4
    assert result["public_count_ranges"]["U4"] == {"min": 3, "max": 4}
    assert result["remaining_counts"]["U4"] == 1
    assert result["remaining_ranges"]["U4"] == {"min": 0, "max": 1}
    assert result["unknown_public_slots"] == 1
    assert result["visual_identity_unknown_slots"] == 0
    assert result["public_overlap_ambiguity_slots"] == 1
    assert result["conservation_conflict_unknown_slots"] == 0
    assert result["health"]["counter_exact"] is False


def test_rejected_public_identity_recovers_when_hand_allows_it(
    tmp_path: Path,
) -> None:
    ledger = RoundLedger(target="V1-5", root=tmp_path)
    full_hand = ["L1", "L1", "L1", "L1"]
    reduced_hand = ["L1", "L1", "L1"]
    ledger.observe(observation(1, hand=full_hand, public={"L1": 1}))
    rejected = ledger.observe(
        observation(2, hand=full_hand, public={"L1": 1}),
    )
    ledger.observe(observation(3, hand=reduced_hand, public={"L1": 1}))
    ledger.observe(
        observation(4, hand=reduced_hand, public={"L1": 1}),
    )
    recovered = ledger.observe(
        observation(5, hand=reduced_hand, public={"L1": 1}),
    )

    assert rejected["unknown_public_slots"] == 1
    assert recovered["self_hand"]["codes"] == reduced_hand
    assert recovered["public_counts"] == {"L1": 1}
    assert recovered["rejected_public_counts"] == {}
    assert recovered["unknown_public_slots"] == 0
    assert recovered["invariants"]["conservation_ok"] is True


def test_duplicate_source_revision_is_idempotent(tmp_path: Path) -> None:
    ledger = confirmed_ledger(tmp_path)
    before = ledger.snapshot()

    after = ledger.observe(observation(2, hand=["U1"]))

    assert after == before


def test_confirmed_peng_transaction_removes_two_tiles_and_is_idempotent(
    tmp_path: Path,
) -> None:
    ledger = RoundLedger(target="V1-5", root=tmp_path)
    hand = ["L1", "U1", "U1", "U4"]
    ledger.observe(observation(1, hand=hand))
    ledger.observe(observation(2, hand=hand))
    claim = {
        "action": "peng",
        "codes": ["U1", "U1", "U1"],
        "consumed_codes": ["U1", "U1"],
        "confirmed_event_id": 50,
    }

    assert ledger.apply_confirmed_claim(
        claim,
        source_key="controller-event:50",
        claim_key="1:50",
    )
    after = ledger.snapshot()
    assert after["self_hand"]["codes"] == ["L1", "U4"]
    assert after["self_hand"]["confirmation_source"] == (
        "accepted_claim_transaction"
    )
    assert after["public_counts"]["U1"] == 3
    assert after["events"][-1]["public_delta"] == {"U1": 3}
    assert after["health"]["strategy_safe"] is True
    assert not ledger.apply_confirmed_claim(
        claim,
        source_key="controller-event:50",
        claim_key="1:50",
    )
    assert ledger.snapshot() == after


def test_confirmed_claim_rejects_impossible_hand_transition(
    tmp_path: Path,
) -> None:
    ledger = confirmed_ledger(tmp_path)

    assert not ledger.apply_confirmed_claim(
        {
            "action": "peng",
            "codes": ["U1", "U1", "U1"],
            "consumed_codes": ["U1", "U1"],
            "confirmed_event_id": 51,
        },
        source_key="controller-event:51",
        claim_key="0:51",
    )
    assert ledger.snapshot()["self_hand"]["codes"] == ["L1", "L2", "L3"]


def test_competing_claim_supersession_is_durable_and_idempotent(
    tmp_path: Path,
) -> None:
    ledger = RoundLedger(target="V1-5", root=tmp_path)
    hand = ["L1", "U4", "U6"]
    ledger.observe(observation(1, hand=hand))
    ledger.observe(observation(2, hand=hand))
    ledger.observe(observation(3, hand=hand, public={"U5": 2}))
    ledger.observe(observation(4, hand=hand, public={"U5": 2}))
    resolution = {
        "ledger_round_id": ledger.snapshot()["round_id"],
        "controller_event_id": 40,
        "controller_action_event_id": 7,
        "confirmation_controller_event_id": 42,
        "confirmation_action_event_id": 9,
        "action": "chi",
        "code": "U5",
        "competing_seats": ["top"],
        "competing_identity_hits": {"top": 2},
        "before_meld_column_counts": {
            "self": 0,
            "left": 0,
            "top": 0,
            "right": 0,
        },
        "meld_column_counts": {
            "self": 0,
            "left": 0,
            "top": 1,
            "right": 0,
        },
        "public_count_before": 0,
        "public_count_after": 2,
        "hand_codes_before": hand,
        "hand_codes": hand,
    }

    assert ledger.record_self_claim_superseded(
        resolution,
        source_key="claim-superseded:42",
        resolution_key="round:40:7:chi:U5",
    )
    after = ledger.snapshot()
    event = after["events"][-1]

    assert after["self_hand"]["codes"] == hand
    assert event["type"] == "self_claim_superseded"
    assert event["outcome"] == "superseded"
    assert event["controller_event_id"] == 40
    assert event["confirmation_controller_event_id"] == 42
    assert event["competing_seats"] == ["top"]
    assert not ledger.record_self_claim_superseded(
        resolution,
        source_key="claim-superseded:42",
        resolution_key="round:40:7:chi:U5",
    )
    assert ledger.snapshot() == after


def test_confirmed_claim_preserves_origin_and_confirmation_events(
    tmp_path: Path,
) -> None:
    ledger = RoundLedger(target="V1-5", root=tmp_path)
    hand = ["L1", "U1", "U1", "U4"]
    ledger.observe(observation(1, hand=hand))
    ledger.observe(observation(2, hand=hand))

    assert ledger.apply_confirmed_claim(
        {
            "action": "peng",
            "codes": ["U1", "U1", "U1"],
            "consumed_codes": ["U1", "U1"],
            "origin_controller_event_id": 40,
            "controller_action_event_id": 7,
            "confirmed_event_id": 42,
        },
        source_key="controller-event:42",
        claim_key="0:42",
    )
    event = ledger.snapshot()["events"][-1]

    assert event["controller_event_id"] == 40
    assert event["controller_action_event_id"] == 7
    assert event["confirmation_controller_event_id"] == 42
    assert event["code"] == "U1"


def test_confirmed_auto_meld_moves_pair_into_known_public_group(
    tmp_path: Path,
) -> None:
    ledger = RoundLedger(target="V1-5", root=tmp_path)
    hand = ["L1", "L8", "L8", "U4"]
    ledger.observe(observation(1, hand=hand))
    ledger.observe(observation(2, hand=hand))

    assert ledger.apply_confirmed_auto_meld(
        "L8",
        source_key="auto-meld-event:60",
        meld_key="round:1039:L8:kan_or_wei",
        controller_event_id=60,
    )
    after = ledger.snapshot()

    assert after["self_hand"]["codes"] == ["L1", "U4"]
    assert after["self_hand"]["confirmation_source"] == (
        "automatic_concealed_meld_transaction"
    )
    assert after["public_counts"]["L8"] == 3
    assert after["events"][-1]["type"] == "self_auto_meld_applied"
    assert not ledger.apply_confirmed_auto_meld(
        "L8",
        source_key="auto-meld-event:60",
        meld_key="round:1039:L8:kan_or_wei",
        controller_event_id=60,
    )


def test_auto_meld_does_not_double_count_a_visually_confirmed_group(
    tmp_path: Path,
) -> None:
    ledger = RoundLedger(target="V1-5", root=tmp_path)
    hand = ["L1", "L8", "L8", "U4"]
    ledger.observe(observation(1, hand=hand, public={"L8": 2}))
    ledger.observe(observation(2, hand=hand, public={"L8": 2}))
    ledger.observe(observation(3, hand=hand, public={"L8": 2}))

    assert ledger.apply_confirmed_auto_meld(
        "L8",
        source_key="auto-meld-event:61",
        meld_key="round:1040:L8:kan_or_wei",
        controller_event_id=61,
    )
    after = ledger.snapshot()

    assert after["public_counts"]["L8"] == 3
    assert after["events"][-1]["public_delta"] == {"L8": 1}
    assert after["invariants"]["conservation_ok"] is True


def test_confirmed_discard_removes_one_tile_and_is_idempotent(
    tmp_path: Path,
) -> None:
    ledger = confirmed_ledger(tmp_path)

    assert ledger.apply_confirmed_discard(
        "L2",
        source_key="discard-receipt:12",
        discard_key="round-12-L2",
        controller_event_id=12,
    )
    after = ledger.snapshot()
    assert after["self_hand"]["codes"] == ["L1", "L3"]
    assert after["self_hand"]["confirmation_source"] == (
        "confirmed_discard_transaction"
    )
    assert after["public_counts"]["L2"] == 1
    assert after["remaining_counts"]["L2"] == 3
    assert not ledger.apply_confirmed_discard(
        "L2",
        source_key="discard-receipt:12",
        discard_key="round-12-L2",
        controller_event_id=12,
    )
    assert ledger.snapshot() == after


def test_discard_uses_execution_baseline_instead_of_double_counting(
    tmp_path: Path,
) -> None:
    ledger = confirmed_ledger(tmp_path)
    ledger.observe(observation(3, hand=["L1", "L2", "L3"], public={"L2": 1}))
    ledger.observe(observation(4, hand=["L1", "L2", "L3"], public={"L2": 1}))

    assert ledger.apply_confirmed_discard(
        "L2",
        source_key="discard-receipt:13",
        discard_key="round-13-L2",
        controller_event_id=13,
        public_count_before=0,
    )

    assert ledger.snapshot()["public_counts"]["L2"] == 1


def test_known_public_identity_survives_an_unknown_video_frame(
    tmp_path: Path,
) -> None:
    ledger = confirmed_ledger(tmp_path)
    hand = ["L1", "L2", "L3"]
    ledger.observe(observation(3, hand=hand, public={"U4": 1}))
    ledger.observe(observation(4, hand=hand, public={"U4": 1}))

    result = ledger.observe(
        observation(5, hand=hand, public={}, unknown_public=1),
    )

    assert result["public_counts"] == {"U4": 1}
    assert result["observed_public_slots"] == 1
    assert result["unknown_public_slots"] == 0
    assert result["health"]["counter_exact"] is True


def test_public_conservation_transaction_replaces_impossible_hand_tile(
    tmp_path: Path,
) -> None:
    ledger = RoundLedger(target="V1-5", root=tmp_path)
    hand = ["L5", "L7", "U7"]
    ledger.observe(observation(1, hand=hand, public={"L7": 4}))
    ledger.observe(observation(2, hand=hand, public={"L7": 4}))
    ledger.observe(observation(3, hand=hand, public={"L7": 4}))

    assert ledger.apply_conservation_hand_replacement(
        "L7",
        "L1",
        source_key="public-conservation-event:20",
        reconciliation_key="round:20:L7>L1",
        controller_event_id=20,
        replacement_confidence=0.55,
        proven_public_count=4,
    )
    result = ledger.snapshot()

    assert result["self_hand"]["codes"] == ["L1", "L5", "U7"]
    assert result["self_hand"]["confirmation_source"] == (
        "public_conservation_transaction"
    )
    assert result["public_counts"]["L7"] == 4
    assert "L7" not in result["rejected_public_counts"]
    assert result["invariants"]["conservation_ok"] is True
    assert result["health"]["strategy_safe"] is True


def test_bridge_restart_recovers_confirmed_round(tmp_path: Path) -> None:
    original = confirmed_ledger(tmp_path)
    before = original.snapshot()

    recovered = RoundLedger(target="V1-5", root=tmp_path)
    after = recovered.snapshot()

    assert after["round_id"] == before["round_id"]
    assert after["self_hand"] == before["self_hand"]
    assert after["health"]["strategy_safe"] is True


def test_atomic_write_retries_temporary_windows_lock(
    tmp_path: Path,
    monkeypatch,
) -> None:
    destination = tmp_path / "live.json"
    real_replace = round_ledger.os.replace
    attempts = 0

    def flaky_replace(source: Path, target: Path) -> None:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise PermissionError("temporarily locked")
        real_replace(source, target)

    monkeypatch.setattr(round_ledger.os, "replace", flaky_replace)

    round_ledger.atomic_write_json(destination, {"status": "ok"})

    assert attempts == 3
    assert json.loads(destination.read_text(encoding="utf-8")) == {
        "status": "ok",
    }
