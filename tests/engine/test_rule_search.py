"""Counterexamples from the strategy audit. All inputs use one public view."""

from collections import Counter
import random

import pytest

from src.engine.action_policy import (
    evaluate_chi_claim,
    evaluate_peng_claim,
    rank_discard_codes,
)
from src.engine.defense import OpponentInfo, evaluate_defense_for_seat
from src.engine.hand import Hand, Meld
from src.engine.live_strategy import (
    _opponents,
    _self_melds,
    clear_strategy_cache,
    recommend_live_discard,
)
from src.engine.monte_carlo import evaluate_attack, evaluate_all_discards
from src.engine.recommend import recommend
from src.engine.score import infer_self_draw_win_kind
from src.engine.special_hu import WinContext, classify_win
from src.engine.tiles import parse, parse_many
from src.engine.win_check import can_win, standard_can_win, waiting_tiles

READY = "L1 L2 L3 L4 L5 L6 L7 L8 U1 U2 U3 U4 U5 U6 U9".split()


def view(codes=READY, bottom=("U6", "U9")):
    def tiles(items):
        return [{"code": c, "confidence": 0.95} for c in items]

    seats = ("left", "top", "right")
    return (
        {
            "hand": {"tiles": tiles(codes), "bottom": tiles(bottom)},
            "meld_pile_layouts": {"self": {"columns": []}},
            "discard_piles": {s: {"tiles": []} for s in ("self", *seats)},
        },
        {"opponents": {s: {"groups": []} for s in seats}},
    )


def test_finishing_draws_match_independent_per_tile_checks():
    from src.engine.rule_search import _finishes
    from src.engine.tiles import ALL_KINDS, full_deck

    rng = random.Random(45297)
    for fixed, quads in ((0, 0), (1, 0), (1, 1), (2, 2), (3, 0), (4, 0), (4, 1)):
        for _ in range(50):
            h = Hand.from_tiles(
                rng.sample(full_deck(), 14 - 3 * fixed - quads),
                [Meld("ti", (), 4)] * quads
                + [Meld("unknown", (), 3)] * (fixed - quads),
            )
            counts = tuple(h.closed[t] for t in ALL_KINDS)
            actual = _finishes(counts, 5 - fixed, quads)
            assert [ALL_KINDS[i] for i in actual] == waiting_tiles(h)


def test_discard_never_returns_to_unseen_pool():
    hand = Hand.from_tiles(parse_many(READY))
    score = evaluate_attack(hand, parse("U9"), Counter())
    assert score.win_prob == pytest.approx(10 / 65)
    assert hand.closed_size() == 15


def test_only_discarded_tile_left_cannot_be_drawn_in_simulation():
    hand = Hand.from_tiles(
        parse_many("L1 L2 L3 L4 L5 L6 L7 L8 U1 U2 U3 U4 U5 U8 U9".split())
    )
    from src.engine.tiles import ALL_KINDS

    public = Counter({t: 4 - hand.closed[t] for t in ALL_KINDS})
    state = random.Random(9)
    before = state.getstate()
    result = evaluate_attack(hand, parse("U9"), public, simulations=2, rng=state)
    assert result.win_prob == 0 and state.getstate() == before


def test_kan_is_locked_even_when_received_in_closed_array():
    h = Hand.from_tiles(parse_many("L1 L1 L1 L2 L3 U1 U2 U3 U4 U5 U6 U7 U8 U1".split()))
    assert not standard_can_win(h, parse("U9"))
    assert parse("U9") not in waiting_tiles(h)
    assert "L1" not in {
        r["code"]
        for r in rank_discard_codes([t.code for t in h.closed.elements()], ["L1", "U1"])
    }
    assert not can_win(Hand.from_tiles(parse_many(["L1"] * 4 + ["U4"] * 4)))


def test_opening_hands_do_not_win_in_middle_of_round():
    h = Hand.from_tiles(parse_many("L1 L1 L3 L3 L5 L5 L7 L7 U2 U2 U6 U6 U9 U9".split()))
    assert classify_win(h, context=WinContext(turn_number=4)) is None
    assert classify_win(h, context=WinContext(turn_number=0)) == "xiao_qi_dui"


def test_alerted_final_pair_is_fifth_peng_only_with_matching_tile():
    h = Hand.from_tiles(
        parse_many(["U3", "U3"]),
        [Meld("peng", (parse(c),) * 3) for c in ["L2", "L4", "L6", "L8"]],
    )
    alert = WinContext(turn_number=5, is_baojing=True)
    assert classify_win(h, parse("U3"), alert) == "wu_fu"
    assert classify_win(h, parse("L3"), alert) is None
    assert classify_win(h, parse("U3"), WinContext(turn_number=5)) == "normal"


@pytest.mark.parametrize("requested", [[], ["L9"]])
def test_explicit_empty_or_disjoint_candidates_never_expand(requested):
    s, v = view()
    r = recommend_live_discard(s, v, candidate_codes=requested)
    assert r["best_code"] is None and r["ranked_options"] == []
    h = Hand.from_tiles(parse_many(READY))
    assert recommend(h, {}, Counter(), candidate_tiles=[]) == []
    assert evaluate_all_discards(h, Counter(), candidate_tiles=[]) == []


def test_candidate_contract_and_order_not_poisoned_by_cache():
    s, v = view()
    clear_strategy_cache()
    recommend_live_discard(s, v)
    r = recommend_live_discard(s, v, candidate_codes=["U9"])
    assert r["input_contract"]["requested_candidate_codes"] == ["U9"]
    assert r["candidate_frontier"][0]["exclusion_reason"] == "not_requested"
    s["hand"]["tiles"].reverse()
    assert recommend_live_discard(s, v)["input_contract"]["hand_codes"] == READY[::-1]


def test_public_evidence_and_real_chi_identity_are_preserved():
    s, v = view()
    s["meld_pile_layouts"]["self"]["columns"] = [
        {
            "visible_slots": 3,
            "type_hint": "chi",
            "visible_tiles": [
                {"code": c, "confidence": 0.96} for c in ("U3", "U4", "U5")
            ],
        },
        {"visible_slots": 3, "type_hint": "kan_or_wei", "back_count": 2},
    ]
    melds = _self_melds(s)
    assert melds[0] == Meld("chi_jvhua", tuple(parse_many(["U3", "U4", "U5"])))
    assert not melds[1].tiles and melds[1].size == 3
    assert infer_self_draw_win_kind(Hand.from_tiles([], melds), parse("L1")) == "normal"
    v["opponents"]["left"].update(
        passed_tiles=["U2"],
        groups=[{"type_hint": "ti", "visible_slots": 4} for _ in range(4)],
    )
    opp = _opponents(s, v)["left"]
    assert not opp.is_baojing and opp.passed_tiles == [parse("U2")]


def test_live_wait_survives_higher_speculative_two_draw_score():
    codes = READY[:-1] + ["L9"]
    s, v = view(codes, ["L2", "U5"])
    r = recommend_live_discard(s, v, visible_public_counts={"L2": 3})
    assert r["exhausted_wait_codes"] == ["L2"]
    assert r["best_code"] == "U5"
    assert not r["frontier_expanded"]


def test_missing_bottom_code_does_not_block_remaining_legal_candidate():
    s, v = view(bottom=["L10", "U9"])
    r = recommend_live_discard(s, v)
    assert r["best_code"] == "U9"
    assert r["candidate_frontier"][0]["exclusion_reason"] == "not_held"
    assert (
        rank_discard_codes(["L1"] * 3, ["L1"], strategy_profile="baseline_value_v3")
        == []
    )


def test_dead_wait_and_exposed_wei_do_not_force_the_fourth_copy():
    s, v = view()
    public = {"U9": 3, "L3": 3, "L6": 3, "L9": 4}
    v["opponents"]["left"]["groups"] = [
        dict(type_hint="wei", code="U9", confidence=0.95, visible_slots=3)
    ]
    r = recommend_live_discard(s, v, visible_public_counts=public)
    assert r["best_code"] == "U6"
    assert r["candidate_count_evaluated"] >= 2
    dangerous = next(row for row in r["ranked_options"] if row["code"] == "U9")
    assert dangerous["attack"]["live_wait_count"] == 0
    assert dangerous["risk"]["pao_loss"] == 12
    assert dangerous["ev"]["loss"] >= 12
    fast = rank_discard_codes(
        READY, ["U6", "U9"], visible_public_counts=public, pao_danger_codes={"U9"}
    )
    assert fast[0]["code"] == "U6"
    assert fast[1]["remaining_improving_draws"] == 0


def test_wei_danger_has_priority_over_ordinary_safety_heuristics():
    t = parse("U9")
    opp = OpponentInfo(melds=[("wei", (t,) * 3)], passed_tiles=[t])
    assert evaluate_defense_for_seat(t, opp, Counter({t: 3})) == 0
    opp.melds = [("peng", (t,) * 3)]
    assert evaluate_defense_for_seat(t, opp, Counter({t: 3})) > 0


def test_16_physical_tiles_have_no_fabricated_win_estimate():
    s, v = view(READY[:12], ["U1", "U2"])
    s["meld_pile_layouts"]["self"]["columns"] = [
        {"visible_slots": 4, "type_hint": "ti_or_pao"}
    ]
    r = recommend_live_discard(s, v)
    assert r["best_code"] is None and r["ranked_options"] == []
    assert r["unavailable_reason"] == "unverified_quad_turn"


def test_default_search_counts_live_improvements_and_is_seed_stable():
    codes = "L5 U8 L2 L10 U10 L9 U6 U4 U2 U3 L3 L7 L2 L6 L4".split()
    s, v = view(codes, ["L2", "L5"])
    a = recommend_live_discard(s, v, seed=41)
    b = recommend_live_discard(s, v, seed=81)
    assert a["ranked_options"] == b["ranked_options"]
    assert a["strategy_variant"] == "rules_v1"
    assert a["simulations"] == 0
    assert a["ranked_options"][0]["attack"]["improving_count"] > 0


def test_no_optional_claim_that_requires_feeding_a_run():
    codes = "L1 L1 L2 L3 L4 L5 L6 L7 U2 U3 U4 U5 U6 U8".split()
    assert not evaluate_peng_claim(codes, "L1", (), {}, pao_danger_codes=set(codes))[
        "take"
    ]
    chi = "L1 L2 L6 L6 L7 L8 L9 L10 U1 U3 U4 U5 U8 U9".split()
    assert not evaluate_chi_claim(chi, "L3", (), {}, pao_danger_codes=set(chi))["take"]


def test_two_draw_search_counts_without_replacement():
    # Exactly two possible draws. Either first draw leaves a matching live
    # second draw after throwing the odd U9. No immediate winning draw.
    from src.engine.tiles import ALL_KINDS

    codes = "L1 L2 L3 L4 L5 L6 U1 U2 U3 U4 U5 U6 L8 U9 U10".split()
    s, v = view(codes, ["U10"])
    held = Counter(codes)
    visible = {
        t.code: 4 - held[t.code] - int(t.code in ("L7", "L9")) for t in ALL_KINDS
    }
    r = recommend_live_discard(s, v, visible_public_counts=visible)
    attack = r["ranked_options"][0]["attack"]
    assert attack["live_wait_count"] == 0
    assert attack["win_probability"] == 1
    assert attack["improving_count"] == 2
    assert attack["expected_score"] == 12


def test_response_cache_preserves_known_peng_fourth_copy():
    from src.engine.action_policy import _remaining_improving_draws

    closed = parse_many("L1 L2 L3 L4 L5 L6 U1 U2 U3 U7 U7".split())
    for code in ("L8", "U8"):
        hand = Hand.from_tiles(closed, [Meld("peng", (parse(code),) * 3)])
        expected = [t.code for t in waiting_tiles(hand)]
        for visible in ({}, {code: 3}):
            assert _remaining_improving_draws(hand, visible) == (expected, 7)
        assert _remaining_improving_draws(hand, {code: 4}) == (["L7", "U7"], 6)


def test_known_wei_upgrade_completes_quad_and_pair():
    h = Hand.from_tiles(
        parse_many("L1 L2 L3 L4 L5 L6 U1 U2 U3 U7 U7".split()),
        [Meld("wei", (parse("L8"),) * 3)],
    )
    assert standard_can_win(h, parse("L8"))
    assert parse("L8") in waiting_tiles(h)


def test_discard_that_avoids_a_run_even_without_dead_wait():
    s, v = view()
    v["opponents"]["left"]["groups"] = [
        dict(type_hint="wei", code="U9", confidence=0.95, visible_slots=3)
    ]
    r = recommend_live_discard(s, v, visible_public_counts={"U9": 3})
    assert r["best_code"] == "U6"
    assert r["frontier_expanded"]


def test_option_with_no_legal_mandatory_follow_up_is_rejected():
    # U4 can make U4,U5,U6 but the held U4 then has no legal group.
    codes = "L6 U2 L7 L3 U9 L8 L10 U4 L5 U5 L9 U1 U6 U5".split()
    assert not evaluate_chi_claim(codes, "U4", (), {})["take"]


def test_chi_scores_mandatory_groups_before_choosing_discard():
    codes = "L5 U10 U2 L6 U8 L6 U3 L10 U4 L2 U7 U7 U9 U3".split()
    result = evaluate_chi_claim(codes, "U2", (), {})
    assert result["take"] and result["mandatory_groups"]
    for option in result["option_evaluations"]:
        if "U2" in option["support_tiles"]:
            # The jiao itself used the held U2, so nothing remains to put down.
            assert option["mandatory_groups"] == []
            continue
        assert option["mandatory_groups"]
        assert "U2" in option["mandatory_groups"][0]
        assert option["post_claim_discard"] != "U2"


def test_third_forced_wei_uses_three_player_special_rate():
    from src.engine.tiles import ALL_KINDS

    codes = "L2 L2 L4 L6 L8 U3 U7 U9 U10".split()
    s, v = view(codes, ["U10"])
    s["meld_pile_layouts"]["self"]["columns"] = [
        dict(
            visible_slots=3,
            type_hint=kind,
            visible_tiles=[dict(code=c, confidence=0.98)] * 3,
        )
        for kind, c in (("peng", "U1"), ("wei", "U2"))
    ]
    public = {t.code: 4 - codes.count(t.code) for t in ALL_KINDS}
    public["L2"] -= 1
    r = recommend_live_discard(s, v, visible_public_counts=public)
    attack = r["ranked_options"][0]["attack"]
    assert attack["live_wait_count"] == 0
    assert attack["forced_gain"] == 18


def test_partial_ledger_cannot_invent_an_opponent_pair():
    s, v = view("L2 L2 L4 L6 L8 U3 U3 U7 U9 U10 L9 L1".split(), ["U3"])
    s["meld_pile_layouts"]["self"]["columns"] = [
        dict(
            visible_slots=3,
            type_hint="chi",
            visible_tiles=[dict(code=c, confidence=0.98) for c in ("U1", "U2", "U3")],
        )
    ]
    r = recommend_live_discard(s, v, visible_public_counts={})
    risk = r["ranked_options"][0]["risk"]
    assert not any(risk["peng_exposure_by_seat"].values())


def test_passed_pair_cannot_claim_but_can_still_win():
    s, v = view()
    v["opponents"]["left"]["passed_tiles"] = ["U9"]
    r = recommend_live_discard(s, v)
    risk = r["ranked_options"][0]["risk"]
    assert risk["peng_exposure_by_seat"]["left"] == 0
    assert risk["peng_exposure_by_seat"]["top"] > 0
    assert r["ranked_options"][0]["defense"]["per_seat"]["left"] < 1
    exhausted = recommend_live_discard(s, v, visible_public_counts={"U9": 2})
    risks = exhausted["ranked_options"][0]["risk"]["peng_exposure_by_seat"]
    assert not any(risks.values())


def test_opponent_chi_faces_are_counted_once_per_physical_tile():
    s, v = view()
    s["meld_pile_layouts"]["left"] = {
        "columns": [
            {
                "type_hint": "chi",
                "visible_slots": 3,
                "visible_tiles": [
                    dict(code=c, confidence=0.95) for c in ("L2", "L7", "L10")
                ],
                "slots": [{"state": "face"}] * 3,
            }
        ]
    }
    v["opponents"]["left"]["groups"] = [
        dict(type_hint="chi", visible_slots=3, code="L2", confidence=0.95)
    ]
    r = recommend_live_discard(s, v)
    assert r["input_contract"]["visible_public_counts"] == {"L2": 1, "L7": 1, "L10": 1}


def test_known_self_meld_is_counted_once_even_with_incomplete_public_input():
    from src.engine.tiles import ALL_KINDS
    from src.engine.monte_carlo import remaining_tile_pool

    h = Hand.from_tiles([], [Meld("wei", (parse("U3"),) * 3)])
    for count in (0, 1, 3):
        pool = remaining_tile_pool(h, Counter({parse("U3"): count}))
        assert pool[parse("U3")] == 1
        assert sum(pool[t] for t in ALL_KINDS) == 77


def test_alerted_self_scores_only_allowed_final_tile():
    s, v = view(["U3", "U3", "U9"], ["U9"])
    s["strategy_signals"] = {"baojing_seats": ["self"]}
    s["meld_pile_layouts"]["self"]["columns"] = [
        dict(
            visible_slots=3,
            type_hint="peng",
            visible_tiles=[dict(code=c, confidence=0.98)] * 3,
        )
        for c in ("L1", "L2", "L5", "L6")
    ]
    from src.engine.tiles import ALL_KINDS

    public = {t.code: 4 for t in ALL_KINDS}
    public.update(U3=1, U9=3, L3=3)
    r = recommend_live_discard(s, v, visible_public_counts=public)
    attack = r["ranked_options"][0]["attack"]
    assert attack["waits"] == ["U3"]
    assert attack["expected_score"] == 60


def test_alarm_frontier_excludes_ordinary_winning_draws():
    s, v = view(["U3", "U3", "U4"], ["U3", "U4"])
    s["strategy_signals"] = {"baojing_seats": ["self"]}
    s["meld_pile_layouts"]["self"]["columns"] = [
        dict(
            visible_slots=3,
            type_hint="peng",
            visible_tiles=[dict(code=c, confidence=0.98)] * 3,
        )
        for c in ("L1", "L2", "L5", "L6")
    ]
    r = recommend_live_discard(s, v)
    assert r["best_code"] == "U4"
    assert r["exhausted_wait_codes"] == ["U3"]
