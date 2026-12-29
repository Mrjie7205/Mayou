"""Evidence-based decisions for Mayou optimization candidates.

The acceptance gate decides whether a cohort is correct. This module decides
whether an observed issue is mature and valuable enough to spend a revision on.
It is deliberately deterministic so every decision can be replayed later.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import hashlib
import json
from typing import Any, Mapping, Sequence


class DecisionAction(str, Enum):
    FIX_NOW = "fix_now"
    OPEN_EXPERIMENT = "open_experiment"
    COLLECT_MORE = "collect_more"
    REJECT = "reject"
    HUMAN_REVIEW = "human_review"


HARD_INVARIANT_CHECKS = frozenset({
    "canonical_account_mapping",
    "score_conservation",
    "revision_coherence_failures",
    "tile_conservation_failures",
    "replayed_missing_round_ids",
    "follower_exact_duplicate_executions",
    "baseline_exact_duplicate_executions",
    "follower_lifecycle_failures",
    "follower_uncommitted_ledger_actions",
    "executed_discards_with_verified_ledger",
    "formal_discard_replay_matches",
    "formal_discard_replay_accuracy",
    "discard_visual_gate",
    "claim_response_gate",
    "perception_regression_frames",
    "perception_regression_errors",
})

OPERATIONAL_COMPLETENESS_CHECKS = frozenset({
    "formal_rooms_completed",
    "room_manager_stage",
    "rounds_per_room",
    "strategy_target_device",
    "strategy_target_account",
    "formal_round_settlements",
    "executed_discards",
    "formal_discard_replay_samples",
    "baseline_formal_discards",
    "baseline_strict_discard_blocker",
})

HIGHER_IS_BETTER = frozenset({"baseline_strict_discard_target"})

METRIC_KINDS = {
    "hand_unknown_percent": "recognition_quality",
    "public_unknown_percent_latest_per_round": "recognition_quality",
    "right_meld_unknown_percent_latest_per_round": "recognition_quality",
    "all_meld_unknown_percent_latest_per_round": "recognition_quality",
    "validation_total_p95": "latency",
    "strategy_p95": "latency",
    "follower_end_to_end_p95": "latency",
    "baseline_strict_discard_target": "strategy_quality",
}

DEFAULT_POLICY: dict[str, Any] = {
    "evidence": {
        "minimum_independent_rooms": 2,
        "minimum_independent_episodes": 3,
        "minimum_replay_samples": 5,
        "minimum_replay_match_rate": 0.8,
        "minimum_root_cause_confidence": 0.75,
        "minimum_addressable_fraction": 0.35,
        "game_outcome_minimum_rooms": 100,
    },
    "risk": {
        "maximum_auto_blast_radius": 0.35,
        "maximum_auto_false_positive_cost": 0.35,
        "minimum_net_value": 0.20,
    },
    "metric_rules": {
        "hand_unknown_percent": {
            "minimum_absolute_improvement": 0.5,
            "minimum_relative_improvement": 0.10,
        },
        "public_unknown_percent_latest_per_round": {
            "minimum_absolute_improvement": 1.0,
            "minimum_relative_improvement": 0.05,
        },
        "right_meld_unknown_percent_latest_per_round": {
            "minimum_absolute_improvement": 1.0,
            "minimum_relative_improvement": 0.05,
        },
        "all_meld_unknown_percent_latest_per_round": {
            "minimum_absolute_improvement": 1.0,
            "minimum_relative_improvement": 0.05,
        },
        "validation_total_p95": {
            "minimum_absolute_improvement": 100.0,
            "minimum_relative_improvement": 0.05,
        },
        "strategy_p95": {
            "minimum_absolute_improvement": 100.0,
            "minimum_relative_improvement": 0.05,
        },
        "follower_end_to_end_p95": {
            "minimum_absolute_improvement": 150.0,
            "minimum_relative_improvement": 0.05,
        },
        "baseline_strict_discard_target": {
            "minimum_absolute_improvement": 0.3,
            "minimum_relative_improvement": 0.003,
        },
        "default": {
            "minimum_absolute_improvement": 0.5,
            "minimum_relative_improvement": 0.05,
        },
    },
}


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        previous = merged.get(key)
        if isinstance(previous, Mapping) and isinstance(value, Mapping):
            merged[key] = _deep_merge(previous, value)
        else:
            merged[key] = value
    return merged


def resolve_policy(policy: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return _deep_merge(DEFAULT_POLICY, policy or {})


def _number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _expected_number(value: Any) -> float | None:
    direct = _number(value)
    if direct is not None:
        return direct
    if not isinstance(value, str):
        return None
    rendered = value.strip()
    for prefix in (">=", "<=", ">", "<"):
        if rendered.startswith(prefix):
            rendered = rendered[len(prefix):].strip()
            break
    try:
        return float(rendered)
    except ValueError:
        return None


def _candidate_id(cohort_id: str, check_name: str) -> str:
    digest = hashlib.sha256(f"{cohort_id}:{check_name}".encode("utf-8")).hexdigest()
    return f"cand-{digest[:16]}"


@dataclass
class Candidate:
    candidate_id: str
    cohort_id: str
    kind: str
    description: str
    source_check: str | None = None
    invariant_breach: bool = False
    operational_incomplete: bool = False
    requires_gate_relaxation: bool = False
    metric: str | None = None
    direction: str | None = None
    current_value: float | None = None
    target_value: float | None = None
    observed_gap_absolute: float = 0.0
    observed_gap_relative: float = 0.0
    expected_improvement_absolute: float = 0.0
    expected_improvement_relative: float = 0.0
    independent_rooms: int = 0
    independent_episodes: int = 0
    replay_required: bool = True
    replay_samples: int = 0
    replay_matches: int = 0
    root_cause_confidence: float = 0.0
    addressable_fraction: float = 0.0
    blast_radius: float = 0.0
    false_positive_cost: float = 0.0
    implementation_uncertainty: float = 0.0
    evidence_paths: list[str] = field(default_factory=list)
    proposed_files: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Candidate":
        allowed = cls.__dataclass_fields__.keys()
        return cls(**{key: payload[key] for key in allowed if key in payload})


@dataclass
class Decision:
    candidate_id: str
    action: DecisionAction
    benefit_score: float
    confidence_score: float
    risk_score: float
    net_value: float
    reasons: list[str] = field(default_factory=list)
    required_evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["action"] = self.action.value
        return payload


def _quality_gap(
    actual: float | None,
    target: float | None,
    direction: str,
) -> tuple[float, float]:
    if actual is None or target is None:
        return 0.0, 0.0
    absolute = (
        max(0.0, target - actual)
        if direction == "higher"
        else max(0.0, actual - target)
    )
    relative = absolute / max(abs(target), 1e-9)
    return absolute, relative


def build_candidates_from_acceptance(
    report: Mapping[str, Any],
    summary: Mapping[str, Any],
    *,
    cohort_id: str,
    evidence_paths: Sequence[str] = (),
) -> list[Candidate]:
    """Turn failed checks into candidate seeds without inventing root cause proof."""
    run = summary.get("run") or {}
    completed_rooms = int(run.get("formal_rooms_completed") or 0)
    candidates: list[Candidate] = []
    for check in report.get("checks") or []:
        status = check.get("status")
        if status not in {"error", "warning"}:
            continue
        name = str(check.get("name") or "unknown_check")
        check_class = str(check.get("class") or "")
        invariant = check_class == "blocker" and name in HARD_INVARIANT_CHECKS
        operational = (
            check_class == "blocker"
            and name in OPERATIONAL_COMPLETENESS_CHECKS
        )
        kind = (
            "correctness"
            if check_class == "blocker"
            else METRIC_KINDS.get(name, "quality")
        )
        direction = "higher" if name in HIGHER_IS_BETTER else "lower"
        actual = _number(check.get("actual"))
        target = _expected_number(check.get("expected"))
        gap_absolute, gap_relative = _quality_gap(actual, target, direction)
        candidates.append(Candidate(
            candidate_id=_candidate_id(cohort_id, name),
            cohort_id=cohort_id,
            kind=kind,
            description=(
                f"Acceptance check {name} reported {status}: "
                f"actual={check.get('actual')!r}, expected={check.get('expected')!r}."
            ),
            source_check=name,
            invariant_breach=invariant,
            operational_incomplete=operational or (
                check_class == "blocker" and not invariant
            ),
            metric=name if check_class == "quality" else None,
            direction=direction if check_class == "quality" else None,
            current_value=actual,
            target_value=target,
            observed_gap_absolute=gap_absolute,
            observed_gap_relative=gap_relative,
            expected_improvement_absolute=gap_absolute,
            expected_improvement_relative=gap_relative,
            independent_rooms=completed_rooms,
            independent_episodes=1,
            evidence_paths=list(evidence_paths),
            metadata={"acceptance_check": dict(check)},
        ))
    return candidates


def _bounded(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def decide_candidate(
    candidate: Candidate | Mapping[str, Any],
    policy: Mapping[str, Any] | None = None,
) -> Decision:
    """Return a deterministic, audit-friendly decision for one candidate."""
    if not isinstance(candidate, Candidate):
        candidate = Candidate.from_dict(candidate)
    resolved = resolve_policy(policy)
    evidence = resolved["evidence"]
    risk_policy = resolved["risk"]
    reasons: list[str] = []
    required: list[str] = []

    risk_score = _bounded(
        0.40 * candidate.false_positive_cost
        + 0.35 * candidate.blast_radius
        + 0.25 * candidate.implementation_uncertainty
    )

    if candidate.requires_gate_relaxation:
        reasons.append("The proposal requires weakening a confidence, ledger, conservation, or action gate.")
        return Decision(
            candidate.candidate_id,
            DecisionAction.HUMAN_REVIEW,
            0.0,
            0.0,
            risk_score,
            -risk_score,
            reasons,
        )

    if candidate.invariant_breach:
        reasons.append("A correctness invariant failed; revision value thresholds do not override safety.")
        return Decision(
            candidate.candidate_id,
            DecisionAction.FIX_NOW,
            1.0,
            1.0,
            risk_score,
            1.0 - risk_score,
            reasons,
        )

    if candidate.operational_incomplete:
        reasons.append("The cohort is incomplete or operationally invalid, so it cannot support a code change.")
        required.append("Complete a fresh, revision-coherent cohort and rerun acceptance.")
        return Decision(
            candidate.candidate_id,
            DecisionAction.COLLECT_MORE,
            0.0,
            0.0,
            risk_score,
            -risk_score,
            reasons,
            required,
        )

    if candidate.kind == "game_outcome" and candidate.independent_rooms < int(
        evidence["game_outcome_minimum_rooms"]
    ):
        reasons.append("Short-run score and rank variance are not optimization evidence.")
        return Decision(
            candidate.candidate_id,
            DecisionAction.REJECT,
            0.0,
            0.0,
            risk_score,
            -risk_score,
            reasons,
        )

    minimum_rooms = int(evidence["minimum_independent_rooms"])
    minimum_episodes = int(evidence["minimum_independent_episodes"])
    minimum_replays = int(evidence["minimum_replay_samples"])
    if candidate.independent_rooms < minimum_rooms:
        required.append(f"Observe at least {minimum_rooms} independent rooms.")
    if candidate.independent_episodes < minimum_episodes:
        required.append(f"Isolate at least {minimum_episodes} independent episodes of the same cluster.")
    if candidate.replay_required and candidate.replay_samples < minimum_replays:
        required.append(f"Replay at least {minimum_replays} positive and negative-control samples.")
    if required:
        reasons.append("The evidence floor for an automatic experiment has not been met.")
        return Decision(
            candidate.candidate_id,
            DecisionAction.COLLECT_MORE,
            0.0,
            0.0,
            risk_score,
            -risk_score,
            reasons,
            required,
        )

    if candidate.replay_required:
        replay_rate = candidate.replay_matches / max(candidate.replay_samples, 1)
        if replay_rate < float(evidence["minimum_replay_match_rate"]):
            reasons.append("The issue cluster does not reproduce consistently enough in replay.")
            return Decision(
                candidate.candidate_id,
                DecisionAction.REJECT,
                0.0,
                replay_rate,
                risk_score,
                -risk_score,
                reasons,
            )

    if candidate.root_cause_confidence < float(
        evidence["minimum_root_cause_confidence"]
    ):
        reasons.append("Root cause confidence is below the automatic experiment floor.")
        required.append("Provide a falsifiable root cause with counterexamples.")
        return Decision(
            candidate.candidate_id,
            DecisionAction.COLLECT_MORE,
            0.0,
            candidate.root_cause_confidence,
            risk_score,
            -risk_score,
            reasons,
            required,
        )

    if candidate.addressable_fraction < float(
        evidence["minimum_addressable_fraction"]
    ):
        reasons.append("The proposed mechanism explains too little of the observed error mass.")
        return Decision(
            candidate.candidate_id,
            DecisionAction.REJECT,
            0.0,
            candidate.root_cause_confidence,
            risk_score,
            -risk_score,
            reasons,
        )

    metric_rules = resolved["metric_rules"]
    metric_rule = metric_rules.get(candidate.metric or "", metric_rules["default"])
    absolute_floor = float(metric_rule["minimum_absolute_improvement"])
    relative_floor = float(metric_rule["minimum_relative_improvement"])
    absolute_ratio = candidate.expected_improvement_absolute / max(absolute_floor, 1e-9)
    relative_ratio = candidate.expected_improvement_relative / max(relative_floor, 1e-9)
    materiality_ratio = max(absolute_ratio, relative_ratio)
    if materiality_ratio < 1.0:
        reasons.append("Expected improvement is below the metric's minimum detectable value.")
        return Decision(
            candidate.candidate_id,
            DecisionAction.REJECT,
            _bounded(materiality_ratio / 2.0),
            candidate.root_cause_confidence,
            risk_score,
            -risk_score,
            reasons,
        )

    if (
        candidate.blast_radius > float(risk_policy["maximum_auto_blast_radius"])
        or candidate.false_positive_cost
        > float(risk_policy["maximum_auto_false_positive_cost"])
    ):
        reasons.append("The automatic patch risk envelope is exceeded.")
        return Decision(
            candidate.candidate_id,
            DecisionAction.HUMAN_REVIEW,
            _bounded(materiality_ratio / 2.0),
            candidate.root_cause_confidence,
            risk_score,
            -risk_score,
            reasons,
        )

    replay_confidence = (
        candidate.replay_matches / max(candidate.replay_samples, 1)
        if candidate.replay_required
        else 1.0
    )
    confidence = _bounded(
        0.50 * candidate.root_cause_confidence
        + 0.25 * replay_confidence
        + 0.25 * min(1.0, candidate.independent_episodes / max(minimum_episodes, 1))
    )
    benefit = _bounded(materiality_ratio / 2.0) * _bounded(
        candidate.addressable_fraction
    )
    net_value = benefit * confidence - risk_score
    if net_value < float(risk_policy["minimum_net_value"]):
        reasons.append("Risk-adjusted expected value is below the experiment threshold.")
        return Decision(
            candidate.candidate_id,
            DecisionAction.REJECT,
            benefit,
            confidence,
            risk_score,
            net_value,
            reasons,
        )

    reasons.append("Evidence, materiality, and risk-adjusted value support a bounded experiment.")
    return Decision(
        candidate.candidate_id,
        DecisionAction.OPEN_EXPERIMENT,
        benefit,
        confidence,
        risk_score,
        net_value,
        reasons,
    )


def decision_fingerprint(candidate: Candidate, decision: Decision) -> str:
    payload = {
        "candidate": candidate.to_dict(),
        "decision": decision.to_dict(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
