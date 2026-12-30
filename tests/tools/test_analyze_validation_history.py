from tools.analyze_validation_history import analyze_states, deduplicate_states


def test_history_dedup_keeps_richest_payload_per_target_frame():
    light = {
        "created_at": "2026-08-03 10:00:00",
        "target_device": "V1-5",
        "bridge": {"controller_epoch": "epoch-a"},
        "input": {"target_frame_id": 123},
        "decision": {"status": "observing"},
    }
    full = {
        **light,
        "perception": {
            "hand": {
                "count": 2,
                "recognized_count": 1,
                "unknown_count": 1,
            },
            "meld_pile_layouts": {
                "right": {
                    "columns": [{
                        "face_count": 3,
                        "visible_tiles": [{"code": "L6"}],
                    }],
                },
            },
        },
    }

    unique, accounting = deduplicate_states([light, full])
    report = analyze_states([light, full])

    assert unique == [full]
    assert accounting["duplicates_removed"] == 1
    assert report["sample_accounting"]["unique_target_frames"] == 1
    assert report["recognition_quality"]["hand"]["unknown_rate"] == 0.5
    assert report["recognition_quality"]["right_meld"][
        "semantic_unknown_rate"
    ] == 1.0
    assert report["recognition_quality"]["precision"]["value"] is None


def _state(action="discard", code="L1"):
    return {
        "created_at": "2026-07-19 18:00:00",
        "target_device": "V1-4",
        "decision": {
            "status": "recommendation",
            "action": action,
            "code": code,
            "strategy_ready": action == "discard",
            "hand_quality": {"strategy_ready": action == "discard"},
            "hand_codes": ["L1", "L2"],
        },
        "perception": {
            "quality": {"hand_recognition_coverage": 1.0},
            "hand": {
                "bottom": [{"code": "L1"}, {"code": "L2"}],
            },
            "meld_pile_layouts": {
                seat: {"column_count": 0, "columns": []}
                for seat in ("self", "left", "top", "right")
            },
            "discard_piles": {
                seat: {"tiles": []}
                for seat in ("self", "left", "top", "right")
            },
        },
        "multiview": {
            "viewers": {"V1-4": {"pao_danger_tiles": []}},
        },
        "latency_ms": {"total": 250.0},
    }


def test_audit_reports_fast_full_disagreement(monkeypatch):
    monkeypatch.setattr(
        "tools.analyze_validation_history.recommend_live_discard",
        lambda *_args, **_kwargs: {
            "best_code": "L2",
            "known_visible_tile_count": 4,
            "ranked_options": [
                {
                    "rank": 1,
                    "code": "L2",
                    "attack": {"shanten_after": 0},
                    "ev": {"net": 4.0},
                },
                {
                    "rank": 2,
                    "code": "L1",
                    "attack": {"shanten_after": 1},
                    "ev": {"net": 1.0},
                },
            ],
        },
    )

    report = analyze_states([_state()])

    audit = report["discard_audit"]
    assert audit["disagreement_count"] == 1
    assert audit["rows"][0]["ev_gap"] == 3.0


def test_audit_replays_recorded_hand_and_safe_candidates(monkeypatch):
    state = _state()
    state["decision"]["hand_codes"] = ["L1", "U3"]
    state["decision"]["strategy"] = {
        "full_code": "L1",
        "candidate_evaluation": {"candidate_codes": ["L1"]},
        "full": {
            "input_contract": {
                "hand_codes": ["L1", "U3"],
                "requested_candidate_codes": ["L1"],
                "visible_public_counts": {},
            },
        },
    }
    captured = {}

    def fake_recommend(snapshot, _viewer, **kwargs):
        captured["hand_codes"] = [
            item["code"] for item in snapshot["hand"]["tiles"]
        ]
        captured["candidate_codes"] = kwargs["candidate_codes"]
        return {
            "best_code": "L1",
            "known_visible_tile_count": 0,
            "ranked_options": [{
                "rank": 1,
                "code": "L1",
                "attack": {"shanten_after": 0},
                "ev": {"net": 2.0},
            }],
        }

    monkeypatch.setattr(
        "tools.analyze_validation_history.recommend_live_discard",
        fake_recommend,
    )

    report = analyze_states([state])
    row = report["discard_audit"]["rows"][0]

    assert captured["hand_codes"] == ["L1", "U3"]
    assert captured["candidate_codes"] == ["L1"]
    assert row["hand_reconstructed"] is True
    assert row["recorded_full_agrees"] is True
    assert report["discard_audit"]["disagreement_count"] == 0


def test_current_audit_respects_variant_and_seed_and_rejects_changed_budget():
    from src.engine.live_strategy import recommend_live_discard
    from tools.analyze_validation_history import _discard_audit

    state = _state()
    codes = "L1 L2 L3 L4 L5 L6 L7 L8 U1 U2 U3 U4 U5 U6 U10".split()
    s = state["perception"]
    s["hand"]["tiles"] = [{"code": c, "confidence": .9} for c in codes]
    s["hand"]["bottom"] = s["hand"]["tiles"][-2:]
    viewer = state["multiview"]["viewers"]["V1-4"]
    viewer["opponents"] = {seat: {"groups": []} for seat in ("left","top","right")}
    full = recommend_live_discard(s, viewer, simulations=30, seed=93,
                                   strategy_variant="legacy_v1", score_position="leading")
    state["decision"].update(code=full["best_code"],hand_codes=codes,
                             strategy=dict(full=full,full_code=full["best_code"]))
    import json
    restored = json.loads(json.dumps(state))
    assert _discard_audit(restored, simulations=30)["exact_replay"]
    exact = _discard_audit(state, simulations=30)
    assert exact["exact_replay"] and exact["replay_seed"] == 93
    assert exact["replay_variant"] == "legacy_v1"
    changed = _discard_audit(state, simulations=1)
    assert not changed["exact_replay"]
    assert changed["recorded_full_agrees"] is None
    viewer["opponents"]["left"]["passed_tiles"] = ["U10"]
    assert not _discard_audit(state, simulations=30)["exact_replay"]
    viewer["opponents"]["left"].pop("passed_tiles")
    s["hand"]["bottom"].reverse()
    assert not _discard_audit(state, simulations=30)["exact_replay"]


def test_response_pass_with_claim_candidate_is_counted():
    state = _state(action="pass", code=None)
    state["decision"]["response_candidates"] = [["peng", {"take": False}]]

    report = analyze_states([state])

    assert report["responses"]["passes_with_claim_candidates"] == 1


def test_response_replay_prefers_recorded_input_contract(monkeypatch):
    state = _state(action="chi", code="L3")
    state["decision"].update({
        "hand_codes": ["L1", "L2", "L4"],
        "ledger_public_counts": {"U4": 2},
        "response_input_contract": {
            "schema": "mayou.response-input.v1",
            "hand_codes": ["L1", "L2", "L4"],
            "offered_code": "L3",
            "meld_types": [],
            "visible_public_counts": {"U4": 1},
            "pao_danger_codes": [],
            "visible_discard_counts": {},
        },
        "response_decision": {
            "take": True,
            "offered_tile": "L3",
            "support_tiles": ["L1", "L2"],
            "meld_type": "chi_shun",
            "option_count": 1,
            "shanten_before": 2,
            "shanten_after": 1,
            "post_claim_discard": "L4",
            "post_discard_shanten": 0,
            "remaining_improving_draws": 7,
        },
    })
    captured = {}

    def fake_evaluate(
        hand_codes,
        offered_code,
        meld_types,
        visible_public_counts,
        **_kwargs,
    ):
        captured["hand_codes"] = hand_codes
        captured["offered_code"] = offered_code
        captured["meld_types"] = meld_types
        captured["visible_public_counts"] = visible_public_counts
        return dict(state["decision"]["response_decision"])

    monkeypatch.setattr(
        "tools.analyze_validation_history.evaluate_chi_claim",
        fake_evaluate,
    )

    report = analyze_states([state])

    assert captured == {
        "hand_codes": ["L1", "L2", "L4"],
        "offered_code": "L3",
        "meld_types": [],
        "visible_public_counts": {"U4": 1},
    }
    replay = report["response_replay"]
    assert replay["control_matched"] == 1
    assert replay["telemetry_matched"] == 1
    assert replay["matched"] == 1
    assert replay["input_contract_sources"] == {"recorded": 1}


def test_response_replay_splits_control_from_legacy_telemetry(
    monkeypatch,
):
    state = _state(action="chi", code="L3")
    state["decision"].update({
        "hand_codes": ["L1", "L2", "L4"],
        "ledger_public_counts": {"U4": 2},
        "response_decision": {
            "take": True,
            "offered_tile": "L3",
            "support_tiles": ["L1", "L2"],
            "meld_type": "chi_shun",
            "option_count": 1,
            "shanten_before": 2,
            "shanten_after": 1,
            "post_claim_discard": "L4",
            "post_discard_shanten": 0,
            "remaining_improving_draws": 7,
        },
    })
    replayed = dict(state["decision"]["response_decision"])
    replayed["remaining_improving_draws"] = 6
    monkeypatch.setattr(
        "tools.analyze_validation_history.evaluate_chi_claim",
        lambda *_args, **_kwargs: replayed,
    )

    report = analyze_states([state])
    replay = report["response_replay"]

    assert replay["control_matched"] == 1
    assert replay["all_control_matched"] is True
    assert replay["telemetry_matched"] == 0
    assert replay["matched"] == 0
    assert replay["input_contract_sources"] == {
        "legacy_attached_ledger": 1,
    }
    assert len(replay["control_mismatches"]) == 0
    assert len(replay["telemetry_mismatches"]) == 1
