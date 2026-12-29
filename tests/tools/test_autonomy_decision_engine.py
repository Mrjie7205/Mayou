from tools.autonomy.decision_engine import (
    Candidate,
    DecisionAction,
    build_candidates_from_acceptance,
    decide_candidate,
)


def mature_candidate(**overrides) -> Candidate:
    values = {
        "candidate_id": "cand-mature",
        "cohort_id": "cohort-1",
        "kind": "recognition_quality",
        "description": "Repeated exact hand-label cluster.",
        "metric": "hand_unknown_percent",
        "direction": "lower",
        "current_value": 3.0,
        "target_value": 2.0,
        "observed_gap_absolute": 1.0,
        "observed_gap_relative": 0.5,
        "expected_improvement_absolute": 0.8,
        "expected_improvement_relative": 0.25,
        "independent_rooms": 3,
        "independent_episodes": 4,
        "replay_required": True,
        "replay_samples": 8,
        "replay_matches": 8,
        "root_cause_confidence": 0.9,
        "addressable_fraction": 0.8,
        "blast_radius": 0.05,
        "false_positive_cost": 0.05,
        "implementation_uncertainty": 0.05,
    }
    values.update(overrides)
    return Candidate(**values)


def test_hard_invariant_bypasses_value_thresholds():
    candidate = mature_candidate(
        candidate_id="cand-ledger",
        invariant_breach=True,
        expected_improvement_absolute=0.0,
    )

    decision = decide_candidate(candidate)

    assert decision.action is DecisionAction.FIX_NOW
    assert decision.benefit_score == 1.0


def test_gate_relaxation_always_requires_human_review():
    candidate = mature_candidate(requires_gate_relaxation=True)

    decision = decide_candidate(candidate)

    assert decision.action is DecisionAction.HUMAN_REVIEW


def test_short_run_game_result_is_rejected_as_tuning_evidence():
    candidate = mature_candidate(
        kind="game_outcome",
        independent_rooms=30,
        replay_required=False,
    )

    decision = decide_candidate(candidate)

    assert decision.action is DecisionAction.REJECT
    assert "variance" in decision.reasons[0]


def test_missing_independent_evidence_collects_more():
    candidate = mature_candidate(
        independent_rooms=1,
        independent_episodes=1,
        replay_samples=1,
        replay_matches=1,
    )

    decision = decide_candidate(candidate)

    assert decision.action is DecisionAction.COLLECT_MORE
    assert len(decision.required_evidence) == 3


def test_below_mde_candidate_is_rejected():
    candidate = mature_candidate(
        expected_improvement_absolute=0.05,
        expected_improvement_relative=0.01,
    )

    decision = decide_candidate(candidate)

    assert decision.action is DecisionAction.REJECT
    assert "minimum detectable value" in decision.reasons[0]


def test_mature_bounded_candidate_opens_experiment():
    decision = decide_candidate(mature_candidate())

    assert decision.action is DecisionAction.OPEN_EXPERIMENT
    assert decision.net_value > 0.2


def test_acceptance_warning_is_only_a_seed_without_root_cause_proof():
    report = {
        "schema": "mayou.long-run-acceptance-gate.v1",
        "status": "needs_optimization",
        "checks": [{
            "name": "strategy_p95",
            "class": "quality",
            "status": "warning",
            "actual": 1450.0,
            "expected": "<=1300.0",
        }],
    }
    summary = {"run": {"formal_rooms_completed": 3}}

    candidates = build_candidates_from_acceptance(
        report,
        summary,
        cohort_id="cohort-warning",
    )
    decision = decide_candidate(candidates[0])

    assert candidates[0].observed_gap_absolute == 150.0
    assert decision.action is DecisionAction.COLLECT_MORE


def test_acceptance_invariant_failure_becomes_fix_now():
    report = {
        "schema": "mayou.long-run-acceptance-gate.v1",
        "status": "failed",
        "checks": [{
            "name": "tile_conservation_failures",
            "class": "blocker",
            "status": "error",
            "actual": 1,
            "expected": 0,
        }],
    }

    candidate = build_candidates_from_acceptance(
        report,
        {"run": {"formal_rooms_completed": 3}},
        cohort_id="cohort-bad",
    )[0]

    assert decide_candidate(candidate).action is DecisionAction.FIX_NOW
