from src.engine.live_strategy import (
    _adaptive_simulation_budget,
    _close_ev_risk_guarded_best_code,
    _opponents,
    _self_group_tile,
    _shanten_guarded_best_code,
    clear_strategy_cache,
    recommend_live_discard,
    VALUE_AWARE_STRATEGY_VARIANT,
    VALUE_AWARE_V2_1_STRATEGY_VARIANT,
    VALUE_AWARE_V2_STRATEGY_VARIANT,
)


def _snapshot():
    codes = [
        "L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8",
        "U1", "U2", "U3", "U4", "U5", "U6", "U10",
    ]
    return {
        "hand": {
            "tiles": [{"code": code, "confidence": 0.9} for code in codes],
            "bottom": [{"code": "U10", "confidence": 0.9}],
        },
        "meld_pile_layouts": {
            "self": {"columns": []},
        },
        "discard_piles": {
            "self": {"tiles": [{"code": "L9", "confidence": 0.4}]},
            "left": {"tiles": [{"code": "L9", "confidence": 0.8}]},
            "top": {"tiles": []},
            "right": {"tiles": []},
        },
    }


def _viewer():
    return {
        "opponents": {
            "left": {
                "groups": [{
                    "type_hint": "kan",
                    "visible_slots": 3,
                    "code": "U9",
                    "confidence": 0.9,
                }],
            },
            "top": {"groups": []},
            "right": {"groups": []},
        },
    }


def test_live_strategy_only_ranks_clickable_bottom_tiles():
    result = recommend_live_discard(
        _snapshot(), _viewer(), simulations=1, seed=7,
    )

    assert result["best_code"] == "U10"
    assert [item["code"] for item in result["ranked_options"]] == ["U10"]
    assert result["ranked_options"][0]["actionable"] is True
    assert result["strategy_context"]["phase"] == "early"
    assert result["strategy_context"]["score_position"] == "unknown"
    assert result["decision_confidence"] == "single_candidate"
    assert result["advantage_over_second"] is None
    assert result["strategy_variant"] == "rules_v1"
    assert result["win_value_model"] == "two_draw_visible_v1"


def test_value_aware_strategy_is_explicit_and_cache_isolated():
    clear_strategy_cache()
    legacy = recommend_live_discard(
        _snapshot(), _viewer(), simulations=1, seed=71, strategy_variant="legacy_v1",
    )
    experimental = recommend_live_discard(
        _snapshot(),
        _viewer(),
        simulations=1,
        seed=71,
        strategy_variant=VALUE_AWARE_STRATEGY_VARIANT,
    )

    assert legacy["strategy_variant"] == "legacy_v1"
    assert legacy["cache_hit"] is False
    assert experimental["strategy_variant"] == VALUE_AWARE_STRATEGY_VARIANT
    assert experimental["win_value_model"] == (
        "transaction_visible_self_draw_v1"
    )
    assert experimental["cache_hit"] is False


def test_value_aware_v2_uses_multi_seat_risk_and_is_cache_isolated():
    clear_strategy_cache()

    result = recommend_live_discard(
        _snapshot(),
        _viewer(),
        simulations=1,
        seed=72,
        strategy_variant=VALUE_AWARE_V2_STRATEGY_VARIANT,
    )

    assert result["strategy_variant"] == VALUE_AWARE_V2_STRATEGY_VARIANT
    assert result["win_value_model"] == "transaction_visible_self_draw_v1"
    assert result["risk_aggregation"] == "sum_capped"
    assert result["close_ev_risk_guard"]["scope"] == "all_phases"
    assert result["resample_policy"]["applied"] is False


def test_value_aware_v2_1_splits_resample_and_safety_margins():
    clear_strategy_cache()

    result = recommend_live_discard(
        _snapshot(),
        _viewer(),
        simulations=1,
        seed=73,
        strategy_variant=VALUE_AWARE_V2_1_STRATEGY_VARIANT,
    )

    assert result["strategy_variant"] == VALUE_AWARE_V2_1_STRATEGY_VARIANT
    assert result["risk_aggregation"] == "sum_capped"
    assert result["close_ev_risk_guard"]["margin"] == 0.6
    assert result["close_ev_risk_guard"]["scope"] == "all_phases"
    assert result["resample_policy"]["margin"] == 0.3
    assert result["resample_policy"]["hysteresis_margin"] == 0.15


def test_v2_close_ev_guard_can_apply_before_late_phase():
    actionable = [
        {
            "code": "L5",
            "attack": {"shanten_after": 1},
            "ev": {"net": 7.0, "loss": 3.0},
            "risk": {"deal_in": 0.30},
        },
        {
            "code": "U9",
            "attack": {"shanten_after": 1},
            "ev": {"net": 6.6, "loss": 1.5},
            "risk": {"deal_in": 0.12},
        },
    ]

    best, evidence = _close_ev_risk_guarded_best_code(
        actionable,
        "L5",
        phase="early",
        risk_mode="balanced",
        all_phases=True,
    )

    assert best == "U9"
    assert evidence["applied"] is True
    assert evidence["scope"] == "all_phases"


def test_live_strategy_exposes_visible_threat_context() -> None:
    snapshot = _snapshot()
    viewer = _viewer()
    viewer["opponents"]["left"]["is_baojing"] = True

    result = recommend_live_discard(
        snapshot,
        viewer,
        simulations=1,
        seed=29,
    )

    assert result["strategy_context"]["risk_mode"] == "defense"
    assert result["strategy_context"]["baojing_seats"] == ("left",)
    assert result["ranked_options"][0]["risk"]["threat_seat"] in {
        None,
        "left",
        "top",
        "right",
    }


def test_shanten_guard_blocks_noisy_higher_shanten_ev_pick():
    actionable = [
        {"code": "U1", "attack": {"shanten_after": 3}},
        {"code": "L5", "attack": {"shanten_after": 2}},
        {"code": "L9", "attack": {"shanten_after": 2}},
    ]

    best, raw_best, applied = _shanten_guarded_best_code(actionable)

    assert best == "L5"
    assert raw_best == "U1"
    assert applied is True


def test_shanten_guard_keeps_full_ev_order_within_best_distance():
    actionable = [
        {"code": "L9", "attack": {"shanten_after": 1}},
        {"code": "L5", "attack": {"shanten_after": 1}},
    ]

    best, raw_best, applied = _shanten_guarded_best_code(actionable)

    assert best == "L9"
    assert raw_best == "L9"
    assert applied is False


def test_late_close_ev_guard_prefers_pareto_safer_same_shanten_tile():
    actionable = [
        {
            "code": "L5",
            "attack": {"shanten_after": 1},
            "ev": {"net": 7.0, "loss": 3.0},
            "risk": {"deal_in": 0.30},
        },
        {
            "code": "U9",
            "attack": {"shanten_after": 1},
            "ev": {"net": 6.6, "loss": 1.5},
            "risk": {"deal_in": 0.12},
        },
    ]

    best, evidence = _close_ev_risk_guarded_best_code(
        actionable,
        "L5",
        phase="late",
        risk_mode="balanced",
    )

    assert best == "U9"
    assert evidence["applied"] is True
    assert evidence["ev_cost"] == 0.4
    assert evidence["modelled_loss_reduction"] == 1.5


def test_close_ev_guard_never_crosses_shanten_or_large_ev_gap():
    actionable = [
        {
            "code": "L5",
            "attack": {"shanten_after": 1},
            "ev": {"net": 7.0, "loss": 3.0},
            "risk": {"deal_in": 0.30},
        },
        {
            "code": "U9",
            "attack": {"shanten_after": 2},
            "ev": {"net": 6.9, "loss": 0.5},
            "risk": {"deal_in": 0.05},
        },
        {
            "code": "U8",
            "attack": {"shanten_after": 1},
            "ev": {"net": 6.0, "loss": 0.5},
            "risk": {"deal_in": 0.05},
        },
    ]

    best, evidence = _close_ev_risk_guarded_best_code(
        actionable,
        "L5",
        phase="late",
        risk_mode="defense",
    )

    assert best == "L5"
    assert evidence["applied"] is False


def test_live_strategy_uses_only_confident_public_tiles():
    result = recommend_live_discard(
        _snapshot(), _viewer(), simulations=1, seed=7,
    )

    # One confident discard plus the three-tile concealed group are public.
    assert result["known_visible_tile_count"] == 4


def test_live_strategy_uses_ledger_as_authoritative_public_input():
    result = recommend_live_discard(
        _snapshot(),
        _viewer(),
        simulations=1,
        seed=7,
        visible_public_counts={"L9": 2},
    )

    assert result["known_visible_tile_count"] == 2
    assert result["input_contract"] == {
        "hand_codes": [
            "L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8",
            "U1", "U2", "U3", "U4", "U5", "U6", "U10",
        ],
        "bottom_codes": ["U10"],
        "requested_candidate_codes": None,
        "evaluated_candidate_codes": ["U10"],
        "visible_public_counts": {"L9": 2},
        "seed": 7,
        "requested_simulations": 1,
    }


def test_live_strategy_ignores_identity_from_backed_self_meld():
    snapshot = _snapshot()
    snapshot["meld_pile_layouts"]["self"]["columns"] = [{
        "visible_slots": 3,
        "back_count": 2,
        "type_hint": "kan_or_wei",
        "visible_tiles": [{"code": "L6", "confidence": 0.9}],
        "slots": [
            {"state": "face"},
            {"state": "back"},
            {"state": "back"},
        ],
    }]

    result = recommend_live_discard(
        snapshot, _viewer(), simulations=1, seed=7,
    )

    # The self meld still exists, but its partially covered identity is not
    # counted as a known public tile.
    assert result["known_visible_tile_count"] == 4


def test_partially_read_exposed_self_group_is_not_assumed_triplet():
    column = {
        "visible_slots": 3,
        "face_count": 3,
        "back_count": 0,
        "type_hint": "exposed_group_unknown",
        "visible_tiles": [{"code": "L6", "confidence": 0.81}],
        "slots": [
            {"state": "empty"},
            {"state": "face"},
            {"state": "face"},
            {"state": "face"},
        ],
    }

    assert _self_group_tile(column) is None


def test_live_strategy_cache_only_reuses_identical_state():
    clear_strategy_cache()

    first = recommend_live_discard(
        _snapshot(), _viewer(), simulations=1, seed=17,
    )
    second = recommend_live_discard(
        _snapshot(), _viewer(), simulations=1, seed=17,
    )
    changed = recommend_live_discard(
        _snapshot(), _viewer(), simulations=1, seed=18,
    )

    assert first["cache_hit"] is False
    assert second["cache_hit"] is True
    assert changed["cache_hit"] is False


def test_live_strategy_can_evaluate_only_prefiltered_candidates():
    snapshot = _snapshot()
    snapshot["hand"]["bottom"] = [
        {"code": "U6", "confidence": 0.9},
        {"code": "U10", "confidence": 0.9},
    ]
    clear_strategy_cache()

    result = recommend_live_discard(
        snapshot,
        _viewer(),
        simulations=1,
        seed=19,
        candidate_codes=["U6"],
    )

    assert result["best_code"] == "U6"
    assert [item["code"] for item in result["ranked_options"]] == ["U6"]
    assert result["candidate_count_before"] == 2
    assert result["candidate_count_evaluated"] == 1
    assert result["shanten_prefilter_applied"] is True


def test_live_strategy_prefilters_worse_shanten_and_reduces_single_budget():
    snapshot = _snapshot()
    snapshot["hand"]["bottom"] = [
        {"code": "U6", "confidence": 0.9},
        {"code": "U10", "confidence": 0.9},
    ]
    clear_strategy_cache()

    result = recommend_live_discard(
        snapshot,
        _viewer(),
        simulations=120,
        seed=23,
        strategy_variant="legacy_v1",
    )

    assert result["candidate_shanten"] == {"U6": 2, "U10": 0}
    assert result["minimum_candidate_shanten"] == 0
    assert result["candidate_count_before"] == 2
    assert result["candidate_count_evaluated"] == 1
    assert result["best_code"] == "U10"
    assert result["requested_simulations"] == 120
    assert result["simulations"] == 40
    assert result["simulation_policy"] == {
        "requested": 120,
        "effective": 40,
        "candidate_count": 1,
        "risk_mode": "pressure",
        "rule": "single_candidate_cap",
        "capped": True,
    }
    assert result["candidate_frontier"] == [
        {
            "code": "U6",
            "shanten_after": 2,
            "included": False,
            "exclusion_reason": "higher_shanten",
        },
        {
            "code": "U10",
            "shanten_after": 0,
            "included": True,
            "exclusion_reason": None,
        },
    ]


def test_adaptive_budget_preserves_defense_evidence() -> None:
    assert _adaptive_simulation_budget(120, 1, "defense") == (
        40,
        "single_candidate_cap",
    )
    assert _adaptive_simulation_budget(120, 2, "balanced") == (
        80,
        "two_candidate_cap",
    )
    assert _adaptive_simulation_budget(120, 3, "balanced") == (
        100,
        "balanced_multi_candidate_cap",
    )
    assert _adaptive_simulation_budget(120, 3, "defense") == (
        120,
        "defense_full_budget",
    )


def test_candidate_frontier_records_not_requested_tiles() -> None:
    snapshot = _snapshot()
    snapshot["hand"]["bottom"] = [
        {"code": "U6", "confidence": 0.9},
        {"code": "U10", "confidence": 0.9},
    ]
    clear_strategy_cache()

    result = recommend_live_discard(
        snapshot,
        _viewer(),
        simulations=1,
        seed=31,
        candidate_codes=["U6"],
    )

    frontier = {item["code"]: item for item in result["candidate_frontier"]}
    assert frontier["U6"]["included"] is True
    assert frontier["U10"]["exclusion_reason"] == "not_requested"


def test_four_exposed_peng_groups_infer_baojing_pressure():
    viewer = _viewer()
    viewer["opponents"]["left"]["groups"] = [
        {
            "type_hint": "peng",
            "visible_slots": 3,
            "code": code,
            "confidence": 0.9,
        }
        for code in ("L1", "L2", "L3", "L4")
    ]

    opponent = _opponents(_snapshot(), viewer)["left"]

    assert opponent.peng_count == 4
    assert opponent.is_baojing is True
