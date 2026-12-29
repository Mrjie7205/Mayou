import json
from pathlib import Path

import pytest

from tools.autonomy.campaign_orchestrator import (
    CampaignLease,
    CampaignOrchestrator,
    CommandResult,
    LeaseBusyError,
    atomic_write_json,
)
from tools.autonomy.decision_engine import Candidate


class FakeRunner:
    def __init__(self, outcomes=None):
        self.outcomes = list(outcomes or [])
        self.calls = []

    def run(
        self,
        command_id,
        argv,
        *,
        cwd,
        timeout_seconds,
        log_dir,
    ):
        self.calls.append((command_id, list(argv)))
        passed = self.outcomes.pop(0) if self.outcomes else True
        log_dir.mkdir(parents=True, exist_ok=True)
        stdout = log_dir / f"{command_id}.stdout.log"
        stderr = log_dir / f"{command_id}.stderr.log"
        stdout.write_text("ok\n" if passed else "failed\n", encoding="utf-8")
        stderr.write_text("", encoding="utf-8")
        return CommandResult(
            command_id=command_id,
            argv=list(argv),
            returncode=0 if passed else 1,
            duration_seconds=0.01,
            timed_out=False,
            stdout_path=str(stdout),
            stderr_path=str(stderr),
        )


def write_json(path: Path, payload: dict) -> Path:
    atomic_write_json(path, payload)
    return path


def make_policy(root: Path, *, convergence_windows=2) -> Path:
    return write_json(root / "policy-source.json", {
        "schema": "mayou.autonomous-optimization-policy.v1",
        "campaign": {
            "convergence_windows": convergence_windows,
            "confirmation_cohorts": 1,
            "lease_seconds": 60,
        },
        "decision": {},
        "safety": {
            "allowed_change_roots": ["src", "tests"],
            "protected_files": ["control.py"],
            "fixture_required_for_kinds": ["recognition_quality"],
        },
        "testing": {
            "allowed_executables": ["python", "python.exe"],
            "mandatory_commands": [{
                "id": "mandatory",
                "argv": ["${PYTHON}", "-c", "print('mandatory')"],
                "timeout_seconds": 30,
            }],
        },
    })


def make_orchestrator(tmp_path: Path, runner=None, *, convergence_windows=2):
    (tmp_path / "control.py").write_text("CONTROL = True\n", encoding="utf-8")
    policy = make_policy(tmp_path, convergence_windows=convergence_windows)
    campaign = tmp_path / "campaign"
    CampaignOrchestrator.initialize(
        campaign,
        policy_path=policy,
        baseline_revision="final697",
        root=tmp_path,
    )
    return CampaignOrchestrator(campaign, root=tmp_path, runner=runner)


def acceptance_bundle(tmp_path: Path, name: str, checks=None, status="accepted"):
    summary = write_json(tmp_path / f"{name}-summary.json", {
        "schema": "mayou.long-run-acceptance-summary.v2",
        "run": {"formal_rooms_completed": 3},
    })
    report = write_json(tmp_path / f"{name}-report.json", {
        "schema": "mayou.long-run-acceptance-gate.v1",
        "status": status,
        "checks": checks or [],
    })
    return summary, report


def mature_candidate(cohort_id: str) -> Candidate:
    return Candidate(
        candidate_id="cand-exact-cluster",
        cohort_id=cohort_id,
        kind="recognition_quality",
        description="Exact recurring visual cluster.",
        metric="hand_unknown_percent",
        direction="lower",
        current_value=3.0,
        target_value=2.0,
        observed_gap_absolute=1.0,
        observed_gap_relative=0.5,
        expected_improvement_absolute=0.8,
        expected_improvement_relative=0.25,
        independent_rooms=3,
        independent_episodes=4,
        replay_samples=8,
        replay_matches=8,
        root_cause_confidence=0.9,
        addressable_fraction=0.8,
        blast_radius=0.05,
        false_positive_cost=0.05,
        implementation_uncertainty=0.05,
    )


def seed_actionable_candidate(orchestrator, tmp_path):
    summary, report = acceptance_bundle(tmp_path, "baseline")
    orchestrator.ingest_cohort(
        cohort_id="cohort-1",
        revision="final697",
        summary_path=summary,
        report_path=report,
    )
    candidate_path = write_json(
        tmp_path / "candidate.json",
        mature_candidate("cohort-1").to_dict(),
    )
    orchestrator.submit_candidate(candidate_path)


def prepare_patch_files(tmp_path: Path):
    source = tmp_path / "src" / "worker.py"
    test = tmp_path / "tests" / "test_worker.py"
    fixture = tmp_path / "tests" / "fixture.png"
    source.parent.mkdir(parents=True, exist_ok=True)
    test.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("VALUE = 'before'\n", encoding="utf-8")
    test.write_text("def test_before():\n    assert True\n", encoding="utf-8")
    fixture.write_bytes(b"real-frame-fixture")
    return source, test, fixture


def begin_and_submit_patch(orchestrator, tmp_path, source, test, fixture):
    plan = write_json(tmp_path / "repair-plan.json", {
        "schema": "mayou.autonomous-repair-plan.v1",
        "candidate_id": "cand-exact-cluster",
        "proposed_revision": "final698",
        "changed_files": ["src/worker.py", "tests/test_worker.py"],
    })
    orchestrator.begin_repair(plan)
    source.write_text("VALUE = 'after'\n", encoding="utf-8")
    test.write_text("def test_after():\n    assert True\n", encoding="utf-8")
    result = write_json(tmp_path / "repair-result.json", {
        "schema": "mayou.autonomous-repair-result.v1",
        "candidate_id": "cand-exact-cluster",
        "revision": "final698",
        "changed_files": ["src/worker.py", "tests/test_worker.py"],
        "fixture_paths": ["tests/fixture.png"],
        "test_paths": ["tests/test_worker.py"],
        "targeted_commands": [{
            "id": "targeted",
            "argv": ["${PYTHON}", "-m", "pytest", "-q", "tests/test_worker.py"],
            "timeout_seconds": 30,
        }],
    })
    orchestrator.submit_repair(result)


def test_lease_is_exclusive_and_released(tmp_path):
    path = tmp_path / "lease.json"
    first = CampaignLease(path, seconds=60).acquire()

    with pytest.raises(LeaseBusyError):
        CampaignLease(path, seconds=60).acquire()

    first.release()
    CampaignLease(path, seconds=60).acquire().release()


def test_accepted_cohorts_enter_maintenance_after_convergence(tmp_path):
    orchestrator = make_orchestrator(tmp_path, convergence_windows=2)
    for index in (1, 2):
        summary, report = acceptance_bundle(tmp_path, f"accepted-{index}")
        orchestrator.ingest_cohort(
            cohort_id=f"cohort-{index}",
            revision="final697",
            summary_path=summary,
            report_path=report,
        )

    state = orchestrator.load_state()

    assert state["status"] == "maintenance"
    assert state["consecutive_no_change_cohorts"] == 2


def test_pause_freezes_actions_and_records_reason(tmp_path):
    orchestrator = make_orchestrator(tmp_path)

    state = orchestrator.pause("superseded during bootstrap")

    assert state["status"] == "paused"
    assert state["actions_frozen"] is True
    assert state["paused_from"] == "observing"
    assert state["pause_reason"] == "superseded during bootstrap"


def test_cross_revision_cohort_is_rejected(tmp_path):
    orchestrator = make_orchestrator(tmp_path)
    summary, report = acceptance_bundle(tmp_path, "wrong-revision")

    with pytest.raises(ValueError, match="does not match expected"):
        orchestrator.ingest_cohort(
            cohort_id="cohort-wrong",
            revision="final696",
            summary_path=summary,
            report_path=report,
        )


def test_canary_cannot_be_ingested_before_offline_gate(tmp_path):
    orchestrator = make_orchestrator(tmp_path)
    summary, report = acceptance_bundle(tmp_path, "premature-canary")

    with pytest.raises(ValueError, match="Cannot ingest a canary"):
        orchestrator.ingest_cohort(
            cohort_id="cohort-premature",
            revision="final697",
            summary_path=summary,
            report_path=report,
            phase="canary",
        )


def test_reserved_live_cohort_is_authoritative_until_ingested(tmp_path):
    orchestrator = make_orchestrator(tmp_path)

    orchestrator.reserve_live_cohort(
        cohort_id="live-1",
        revision="final697",
        phase="observe",
        run_dir="runtime/long_run_live_1",
    )
    state = orchestrator.update_live_cohort(
        cohort_id="live-1",
        stage="monitoring",
        completed_rooms=0,
        room_code="123456",
        evidence_dir="runtime/long_run_live_1/room-evidence/123456-start",
        process_manifest="runtime/long_run_live_1/processes-started.json",
    )

    assert state["status"] == "cohort_running"
    assert state["active_cohort"]["rooms"] == [{
        "room_code": "123456",
        "evidence_dir": "runtime/long_run_live_1/room-evidence/123456-start",
        "first_seen_at": state["active_cohort"]["rooms"][0]["first_seen_at"],
    }]

    with pytest.raises(ValueError, match="before 3 rooms"):
        orchestrator.update_live_cohort(
            cohort_id="live-1",
            stage="complete",
            completed_rooms=2,
        )

    orchestrator.update_live_cohort(
        cohort_id="live-1",
        stage="complete",
        completed_rooms=3,
    )
    summary, report = acceptance_bundle(tmp_path, "live-1")
    final_state = orchestrator.ingest_cohort(
        cohort_id="live-1",
        revision="final697",
        summary_path=summary,
        report_path=report,
        phase="observe",
        run_dir="runtime/long_run_live_1",
    )

    assert final_state["active_cohort"] is None
    assert final_state["status"] == "observing"
    assert final_state["cohorts"][0]["cohort_id"] == "live-1"


def test_warning_seed_waits_for_root_cause_evidence(tmp_path):
    orchestrator = make_orchestrator(tmp_path)
    summary, report = acceptance_bundle(
        tmp_path,
        "warning",
        status="needs_optimization",
        checks=[{
            "name": "strategy_p95",
            "class": "quality",
            "status": "warning",
            "actual": 1450.0,
            "expected": "<=1300.0",
        }],
    )

    orchestrator.ingest_cohort(
        cohort_id="cohort-warning",
        revision="final697",
        summary_path=summary,
        report_path=report,
    )

    assert orchestrator.load_state()["status"] == "awaiting_evidence"


def test_passing_patch_promotes_only_after_canary_and_confirmation(tmp_path):
    runner = FakeRunner()
    orchestrator = make_orchestrator(tmp_path, runner=runner)
    source, test, fixture = prepare_patch_files(tmp_path)
    seed_actionable_candidate(orchestrator, tmp_path)
    begin_and_submit_patch(orchestrator, tmp_path, source, test, fixture)

    report = orchestrator.run_test_ladder()

    assert report["passed"] is True
    assert orchestrator.load_state()["status"] == "canary_ready"
    assert [call[0] for call in runner.calls] == ["targeted", "mandatory"]

    canary_summary, canary_report = acceptance_bundle(tmp_path, "canary")
    orchestrator.ingest_cohort(
        cohort_id="cohort-canary",
        revision="final698",
        summary_path=canary_summary,
        report_path=canary_report,
        phase="canary",
    )
    assert orchestrator.load_state()["status"] == "confirmation_ready"
    assert orchestrator.load_state()["active_revision"] == "final697"

    confirmation_summary, confirmation_report = acceptance_bundle(
        tmp_path,
        "confirmation",
    )
    orchestrator.ingest_cohort(
        cohort_id="cohort-confirmation",
        revision="final698",
        summary_path=confirmation_summary,
        report_path=confirmation_report,
        phase="confirmation",
    )
    state = orchestrator.load_state()
    assert state["status"] == "observing"
    assert state["active_revision"] == "final698"
    assert state["active_candidate_id"] is None


def test_real_subprocess_smoke_reaches_canary_ready(tmp_path):
    orchestrator = make_orchestrator(tmp_path)
    source, test, fixture = prepare_patch_files(tmp_path)
    seed_actionable_candidate(orchestrator, tmp_path)
    begin_and_submit_patch(orchestrator, tmp_path, source, test, fixture)

    report = orchestrator.run_test_ladder()

    assert report["passed"] is True
    assert [item["command_id"] for item in report["commands"]] == [
        "targeted",
        "mandatory",
    ]
    assert orchestrator.load_state()["status"] == "canary_ready"


def test_failed_test_ladder_restores_only_claimed_files(tmp_path):
    runner = FakeRunner(outcomes=[False])
    orchestrator = make_orchestrator(tmp_path, runner=runner)
    source, test, fixture = prepare_patch_files(tmp_path)
    original_source = source.read_text(encoding="utf-8")
    original_test = test.read_text(encoding="utf-8")
    seed_actionable_candidate(orchestrator, tmp_path)
    begin_and_submit_patch(orchestrator, tmp_path, source, test, fixture)

    report = orchestrator.run_test_ladder()

    assert report["passed"] is False
    assert report["rollback"]["restored"] is True
    assert source.read_text(encoding="utf-8") == original_source
    assert test.read_text(encoding="utf-8") == original_test
    assert fixture.read_bytes() == b"real-frame-fixture"
    assert orchestrator.load_state()["status"] == "repair_queued"


def test_protected_file_change_blocks_gate_and_preserves_conflict(tmp_path):
    runner = FakeRunner()
    orchestrator = make_orchestrator(tmp_path, runner=runner)
    source, test, fixture = prepare_patch_files(tmp_path)
    seed_actionable_candidate(orchestrator, tmp_path)
    begin_and_submit_patch(orchestrator, tmp_path, source, test, fixture)
    (tmp_path / "control.py").write_text("CONTROL = False\n", encoding="utf-8")

    report = orchestrator.run_test_ladder()

    assert report["passed"] is False
    assert report["protected_file_changes"] == ["control.py"]
    assert runner.calls == []
    assert orchestrator.load_state()["status"] == "human_review"
    assert (tmp_path / "control.py").read_text(encoding="utf-8") == "CONTROL = False\n"
