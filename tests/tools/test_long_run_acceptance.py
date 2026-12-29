from tools.evaluate_long_run_acceptance import evaluate_acceptance


def complete_summary() -> dict:
    return {
        "run": {
            "formal_rooms_completed": 10,
            "room_manager_stage": "complete",
            "rounds_per_room": 8,
            "strategy_target_device": "V1-5",
            "strategy_target_account": "MAX",
            "account_mapping": {
                "V1-4": "Maxie",
                "V1-5": "MAX",
                "V1-6": "Jensen",
                "V1-7": "ZOE",
            },
        },
        "results": {"score_conservation": 0},
        "integrity": {
            "revision_coherence_failures": 0,
            "tile_conservation_failures": 0,
            "replayed_missing_round_ids": 0,
            "follower_exact_duplicate_executions": 0,
            "baseline_exact_duplicate_executions": 0,
            "follower_lifecycle_failures": 0,
            "follower_uncommitted_ledger_actions": 0,
            "formal_round_settlements": 80,
            "executed_discards": 120,
            "executed_discards_with_verified_ledger": 120,
        },
        "recognition": {
            "hand_unknown_percent": 1.0,
            "public_unknown_percent_latest_per_round": 20.0,
            "right_meld_unknown_percent_latest_per_round": 30.0,
            "all_meld_unknown_percent_latest_per_round": 30.0,
        },
        "latency_ms": {
            "validation_total_p95": 1800.0,
            "strategy_p95": 1100.0,
            "follower_end_to_end_p95": 2600.0,
        },
        "strategy": {
            "formal_discard_replay_samples": 200,
            "formal_discard_replay_matches": 200,
            "formal_discard_replay_accuracy": 1.0,
            "baseline_formal_discards": 500,
            "baseline_strict_discard_percent": 98.0,
        },
        "gates": {
            "discard_visual_gate": "9/9",
            "claim_response_gate": "9/9",
            "perception_regression_frames": "4/4",
            "perception_regression_errors": 0,
        },
    }


def test_complete_high_quality_run_is_accepted():
    report = evaluate_acceptance(complete_summary())

    assert report["status"] == "accepted"
    assert report["blocker_failures"] == 0
    assert report["quality_warnings"] == 0


def test_integrity_failure_blocks_acceptance():
    summary = complete_summary()
    summary["integrity"]["tile_conservation_failures"] = 1

    report = evaluate_acceptance(summary)

    assert report["status"] == "failed"
    assert report["blocker_failures"] == 1


def test_quality_miss_is_reported_without_hiding_integrity_result():
    summary = complete_summary()
    summary["latency_ms"]["strategy_p95"] = 1500.0

    report = evaluate_acceptance(summary)

    assert report["status"] == "needs_optimization"
    assert report["blocker_failures"] == 0
    assert report["quality_warnings"] == 1


def test_boundary_semantic_recognition_metrics_override_legacy_fields():
    summary = complete_summary()
    summary["recognition"].update({
        "public_unknown_percent_latest_per_round": 99.0,
        "right_meld_unknown_percent_latest_per_round": 99.0,
        "all_meld_unknown_percent_latest_per_round": 99.0,
        "public_visual_identity_unknown_percent_boundary": 20.0,
        "right_meld_semantic_unknown_percent_boundary": 40.0,
        "all_meld_semantic_unknown_percent_boundary": 35.0,
    })

    report = evaluate_acceptance(summary)
    recognition_checks = {
        item["name"]: item
        for item in report["checks"]
        if item["name"] in {
            "public_unknown_percent_latest_per_round",
            "right_meld_unknown_percent_latest_per_round",
            "all_meld_unknown_percent_latest_per_round",
        }
    }

    assert report["status"] == "accepted"
    assert all(
        item["source_key"].endswith("_boundary")
        for item in recognition_checks.values()
    )
