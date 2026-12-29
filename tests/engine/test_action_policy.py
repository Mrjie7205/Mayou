from src.engine.action_policy import (
    BASELINE_STRATEGY_PROFILE,
    SAFE_STRATEGY_PROFILE,
    VALUE_STRATEGY_PROFILE,
    VALUE_V3_STRATEGY_PROFILE,
    clear_response_draw_cache,
    choose_strategy_discard_state,
    evaluate_chi_claim,
    evaluate_peng_claim,
    rank_discard_codes,
    response_draw_cache_info,
)
from src.engine.tiles import ALL_KINDS


def test_discard_policy_uses_monotonic_ledger_public_counts() -> None:
    codes = "L1 L2 L3 L4 L5 L6 L8 U1 U2 U3 U4 U5 U8 U10 U10".split()
    top_codes = codes[:7]
    bottom_codes = codes[7:]
    hand = {
        "top": [(code, 0.9) for code in top_codes],
        "bottom": [(code, 0.9) for code in bottom_codes],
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
        ledger_public_counts={"U6": 4},
    )

    signals = decision["strategy_signals"]
    assert signals["public_count_source"] == "round_ledger"
    assert signals["frame_visible_public_counts"] == {}
    assert signals["visible_public_counts"]["U6"] == 4


def test_peng_requires_a_live_follow_up_draw_with_ledger_counts() -> None:
    hand = (
        "L1 L1 L2 L3 L4 L5 L6 L7 "
        "U2 U3 U4 U5 U6 U8"
    ).split()

    live = evaluate_peng_claim(hand, "L1", (), {})
    exhausted = evaluate_peng_claim(
        hand,
        "L1",
        (),
        {tile.code: 4 for tile in ALL_KINDS},
    )

    assert live["take"] is True
    assert live["shanten_after"] < live["shanten_before"]
    assert live["post_claim_discard"] == "U8"
    assert live["post_discard_shanten"] == 0
    assert live["remaining_improving_draws"] == 11
    assert live["claim_evidence"]["gates"] == {
        "strict_shanten_improvement": True,
        "live_draws_available": True,
    }
    assert live["claim_evidence"]["shanten_gain"] > 0
    assert exhausted["take"] is False
    assert exhausted["remaining_improving_draws"] == 0
    assert exhausted["reason"] == (
        "peng improves shanten but every follow-up draw is exhausted"
    )


def test_post_claim_discard_avoids_known_pao_danger() -> None:
    hand = (
        "L1 L1 L2 L3 L4 L5 L6 L7 "
        "U2 U3 U4 U5 U6 U8"
    ).split()

    decision = evaluate_peng_claim(
        hand,
        "L1",
        (),
        {},
        pao_danger_codes={"U8"},
    )

    assert decision["take"] is True
    assert decision["post_claim_discard"] in {"U2", "U5"}
    assert decision["post_claim_discard"] != "U8"
    assert decision["post_claim_discard_options"][0]["pao_danger"] is False
    assert decision["claim_evidence"]["pao_danger_avoided"] is True


def test_non_improving_claim_skips_expensive_draw_enumeration() -> None:
    hand = "L1 L1 L2 L3 L4 L5 L6 L7 L8 L9 L10 U2 U3 U4".split()

    peng = evaluate_peng_claim(hand, "L1", (), {})
    chi = evaluate_chi_claim(hand, "L3", (), {})

    assert peng["take"] is False
    assert peng["draw_analysis"] == "skipped_no_shanten_improvement"
    assert chi["take"] is False
    assert all(
        option["draw_analysis"] == "skipped_no_shanten_improvement"
        for option in chi["option_evaluations"]
    )


def test_response_draw_analysis_cache_reuses_identical_shape() -> None:
    hand = (
        "L1 L1 L2 L3 L4 L5 L6 L7 "
        "U2 U3 U4 U5 U6 U8"
    ).split()
    clear_response_draw_cache()

    first = evaluate_peng_claim(hand, "L1", (), {})
    second = evaluate_peng_claim(list(reversed(hand)), "L1", (), {})

    assert second["remaining_improving_draws"] == (
        first["remaining_improving_draws"]
    )
    assert response_draw_cache_info().hits >= 1


def test_baseline_profile_keeps_the_existing_discard_order() -> None:
    hand = "L1 L2 L3 L4 L5 L6 L8 U1 U2 U3 U4 U5 U8 U10".split()
    bottom = "L8 U8 U10".split()

    implicit = rank_discard_codes(hand, bottom)
    explicit = rank_discard_codes(
        hand,
        bottom,
        strategy_profile=BASELINE_STRATEGY_PROFILE,
    )

    assert explicit == implicit
    assert [item["code"] for item in explicit] == ["U10", "L8", "U8"]


def test_safe_profile_prefers_publicly_safe_tile_at_equal_shanten() -> None:
    hand = "L1 L2 L3 L4 L5 L6 L8 U1 U2 U3 U4 U5 U8 U10".split()
    bottom = "L8 U8 U10".split()

    ranked = rank_discard_codes(
        hand,
        bottom,
        strategy_profile=SAFE_STRATEGY_PROFILE,
        discard_safety_counts={"L8": 2},
        high_threat_safety_counts={"L8": 1},
    )

    assert ranked[0]["code"] == "L8"
    assert ranked[0]["high_threat_safety_seat_count"] == 1
    assert ranked[0]["strategy_profile"] == SAFE_STRATEGY_PROFILE


def test_value_profile_can_take_verified_same_shanten_peng() -> None:
    hand = (
        "U8 L3 U9 L2 L7 U6 U8 U4 U1 U5 U5 U2 L10 L8"
    ).split()

    baseline = evaluate_peng_claim(hand, "U8", (), {})
    value = evaluate_peng_claim(
        hand,
        "U8",
        (),
        {},
        strategy_profile=VALUE_STRATEGY_PROFILE,
    )

    assert baseline["take"] is False
    assert value["take"] is True
    assert value["shanten_after"] == value["shanten_before"]
    assert value["post_discard_shanten"] <= value["shanten_before"]
    assert value["remaining_improving_draws"] >= 6
    assert value["claim_evidence"]["gates"][
        "value_profile_same_shanten_claim"
    ] is True


def test_value_v3_requires_a_material_safe_live_draw_gain() -> None:
    hand = "L1 L2 L3 L4 L5 L6 L8 U1 U2 U3 U4 U5 U8 U10".split()
    bottom = "L8 U8 U10".split()

    ranked = rank_discard_codes(
        hand,
        bottom,
        strategy_profile=VALUE_V3_STRATEGY_PROFILE,
        discard_safety_counts={"L8": 1, "U8": 1, "U10": 1},
        high_threat_safety_counts={"L8": 1, "U8": 1, "U10": 1},
    )

    assert ranked[0]["code"] == "L8"
    assert ranked[0]["profile_baseline_code"] == "U10"
    assert ranked[0]["profile_live_draw_delta"] == 8
    assert ranked[0]["profile_switch_reason"] == "verified_live_draw_gain"
    assert ranked[0]["shanten_after"] == ranked[1]["shanten_after"]


def test_value_v3_rejects_same_shanten_peng_from_shanten_three() -> None:
    hand = (
        "U8 L3 U9 L2 L7 U6 U8 U4 U1 U5 U5 U2 L10 L8"
    ).split()

    decision = evaluate_peng_claim(
        hand,
        "U8",
        (),
        {},
        strategy_profile=VALUE_V3_STRATEGY_PROFILE,
    )

    assert decision["shanten_before"] == 3
    assert decision["take"] is False
    assert decision["claim_evidence"]["gates"][
        "value_profile_same_shanten_claim"
    ] is False
