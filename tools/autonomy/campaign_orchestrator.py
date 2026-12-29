#!/usr/bin/env python3
"""Durable orchestration for Mayou's observe-repair-test-promote loop."""
from __future__ import annotations

import argparse
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping, Protocol, Sequence
import uuid

MODULE_ROOT = Path(__file__).resolve().parents[2]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from tools.autonomy.decision_engine import (
    Candidate,
    Decision,
    DecisionAction,
    build_candidates_from_acceptance,
    decide_candidate,
    decision_fingerprint,
)


ROOT = MODULE_ROOT
STATE_SCHEMA = "mayou.autonomous-optimization-campaign.v1"
POLICY_SCHEMA = "mayou.autonomous-optimization-policy.v1"
REPAIR_PLAN_SCHEMA = "mayou.autonomous-repair-plan.v1"
REPAIR_RESULT_SCHEMA = "mayou.autonomous-repair-result.v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for attempt in range(6):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.05 * (attempt + 1))


def append_json_line(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def file_hash(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative_text(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


class LeaseBusyError(RuntimeError):
    pass


class CampaignLease(AbstractContextManager["CampaignLease"]):
    """A short exclusive lease that can be reclaimed after process death."""

    def __init__(self, path: Path, *, seconds: float = 3600.0):
        self.path = path
        self.seconds = seconds
        self.token = uuid.uuid4().hex
        self.acquired = False

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": "mayou.autonomous-campaign-lease.v1",
            "token": self.token,
            "pid": os.getpid(),
            "host": os.environ.get("COMPUTERNAME") or "unknown",
            "acquired_at": utc_now(),
            "expires_epoch": time.time() + self.seconds,
        }

    def acquire(self) -> "CampaignLease":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _attempt in range(2):
            try:
                descriptor = os.open(
                    self.path,
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                )
            except FileExistsError:
                try:
                    existing = read_json(self.path)
                except (OSError, ValueError, json.JSONDecodeError):
                    existing = {}
                if float(existing.get("expires_epoch") or 0.0) >= time.time():
                    raise LeaseBusyError(
                        f"Campaign lease is held by pid={existing.get('pid')}"
                    )
                try:
                    self.path.unlink()
                except FileNotFoundError:
                    pass
                continue
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(self._payload(), handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            self.acquired = True
            return self
        raise LeaseBusyError("Unable to acquire campaign lease")

    def release(self) -> None:
        if not self.acquired:
            return
        try:
            existing = read_json(self.path)
        except (FileNotFoundError, ValueError, json.JSONDecodeError):
            existing = {}
        if existing.get("token") == self.token:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
        self.acquired = False

    def __enter__(self) -> "CampaignLease":
        return self.acquire()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.release()


@dataclass
class CommandResult:
    command_id: str
    argv: list[str]
    returncode: int
    duration_seconds: float
    timed_out: bool
    stdout_path: str
    stderr_path: str

    @property
    def passed(self) -> bool:
        return self.returncode == 0 and not self.timed_out


class CommandRunner(Protocol):
    def run(
        self,
        command_id: str,
        argv: Sequence[str],
        *,
        cwd: Path,
        timeout_seconds: float,
        log_dir: Path,
    ) -> CommandResult:
        ...


class SubprocessCommandRunner:
    def run(
        self,
        command_id: str,
        argv: Sequence[str],
        *,
        cwd: Path,
        timeout_seconds: float,
        log_dir: Path,
    ) -> CommandResult:
        log_dir.mkdir(parents=True, exist_ok=True)
        stdout_path = log_dir / f"{command_id}.stdout.log"
        stderr_path = log_dir / f"{command_id}.stderr.log"
        started = time.monotonic()
        timed_out = False
        returncode = 124
        with stdout_path.open("w", encoding="utf-8") as stdout_handle:
            with stderr_path.open("w", encoding="utf-8") as stderr_handle:
                try:
                    completed = subprocess.run(
                        list(argv),
                        cwd=cwd,
                        stdout=stdout_handle,
                        stderr=stderr_handle,
                        text=True,
                        timeout=timeout_seconds,
                        check=False,
                        shell=False,
                    )
                    returncode = completed.returncode
                except subprocess.TimeoutExpired:
                    timed_out = True
        return CommandResult(
            command_id=command_id,
            argv=list(argv),
            returncode=returncode,
            duration_seconds=round(time.monotonic() - started, 3),
            timed_out=timed_out,
            stdout_path=str(stdout_path),
            stderr_path=str(stderr_path),
        )


class CampaignOrchestrator:
    def __init__(
        self,
        campaign_dir: Path,
        *,
        root: Path = ROOT,
        runner: CommandRunner | None = None,
    ):
        self.root = root.resolve()
        self.campaign_dir = campaign_dir.resolve()
        self.state_path = self.campaign_dir / "campaign-state.json"
        self.policy_path = self.campaign_dir / "policy.json"
        self.events_path = self.campaign_dir / "events.ndjson"
        self.lease_path = self.campaign_dir / "campaign.lease.json"
        self.heartbeat_path = self.campaign_dir / "heartbeat.json"
        self.runner = runner or SubprocessCommandRunner()
        self.policy = read_json(self.policy_path) if self.policy_path.exists() else {}

    @classmethod
    def initialize(
        cls,
        campaign_dir: Path,
        *,
        policy_path: Path,
        baseline_revision: str,
        source_campaign_state: Path | None = None,
        root: Path = ROOT,
    ) -> "CampaignOrchestrator":
        campaign_dir = campaign_dir.resolve()
        state_path = campaign_dir / "campaign-state.json"
        if state_path.exists():
            raise FileExistsError(f"Campaign already exists: {campaign_dir}")
        policy = read_json(policy_path)
        if policy.get("schema") != POLICY_SCHEMA:
            raise ValueError(f"Unsupported policy schema: {policy.get('schema')!r}")
        campaign_dir.mkdir(parents=True, exist_ok=False)
        atomic_write_json(campaign_dir / "policy.json", policy)
        if source_campaign_state:
            snapshot = campaign_dir / "source-campaign-state.json"
            shutil.copy2(source_campaign_state, snapshot)

        protected_hashes: dict[str, str | None] = {}
        for relative in policy.get("safety", {}).get("protected_files", []):
            protected_hashes[str(relative)] = file_hash(root / str(relative))
        now = utc_now()
        state = {
            "schema": STATE_SCHEMA,
            "campaign_id": campaign_dir.name,
            "created_at": now,
            "updated_at": now,
            "status": "observing",
            "baseline_revision": baseline_revision,
            "active_revision": baseline_revision,
            "candidate_revision": None,
            "actions_frozen": False,
            "active_candidate_id": None,
            "active_repair_plan": None,
            "active_repair_result": None,
            "active_cohort": None,
            "cohorts": [],
            "candidates": [],
            "revisions": [{
                "revision": baseline_revision,
                "status": "baseline",
                "activated_at": now,
            }],
            "consecutive_no_change_cohorts": 0,
            "confirmation_cohorts_passed": 0,
            "protected_hashes": protected_hashes,
            "source_campaign_state": (
                str(campaign_dir / "source-campaign-state.json")
                if source_campaign_state
                else None
            ),
            "last_error": None,
        }
        atomic_write_json(state_path, state)
        orchestrator = cls(campaign_dir, root=root)
        orchestrator._event("campaign_initialized", {
            "baseline_revision": baseline_revision,
            "policy_source": str(policy_path),
        })
        orchestrator._write_heartbeat(state, "initialized")
        return orchestrator

    def lease(self) -> CampaignLease:
        seconds = float(self.policy.get("campaign", {}).get(
            "lease_seconds", 3600.0,
        ))
        return CampaignLease(self.lease_path, seconds=seconds)

    def load_state(self) -> dict[str, Any]:
        state = read_json(self.state_path)
        if state.get("schema") != STATE_SCHEMA:
            raise ValueError(f"Unsupported campaign schema: {state.get('schema')!r}")
        return state

    def _save_state(self, state: dict[str, Any]) -> None:
        state["updated_at"] = utc_now()
        atomic_write_json(self.state_path, state)

    def _event(self, event: str, details: Mapping[str, Any]) -> None:
        append_json_line(self.events_path, {
            "at": utc_now(),
            "event": event,
            "details": dict(details),
        })

    def _transition(
        self,
        state: dict[str, Any],
        new_status: str,
        reason: str,
    ) -> None:
        previous = state.get("status")
        state["status"] = new_status
        state["last_transition"] = {
            "at": utc_now(),
            "from": previous,
            "to": new_status,
            "reason": reason,
        }
        self._event("state_transition", state["last_transition"])

    def _write_heartbeat(self, state: Mapping[str, Any], note: str) -> None:
        atomic_write_json(self.heartbeat_path, {
            "schema": "mayou.autonomous-campaign-heartbeat.v1",
            "at": utc_now(),
            "campaign_id": state.get("campaign_id"),
            "status": state.get("status"),
            "active_revision": state.get("active_revision"),
            "candidate_revision": state.get("candidate_revision"),
            "active_candidate_id": state.get("active_candidate_id"),
            "actions_frozen": state.get("actions_frozen"),
            "note": note,
        })

    def _decision_policy(self) -> Mapping[str, Any]:
        return self.policy.get("decision") or {}

    def _candidate_record(
        self,
        candidate: Candidate,
        decision: Decision,
    ) -> dict[str, Any]:
        return {
            "candidate": candidate.to_dict(),
            "decision": decision.to_dict(),
            "decision_fingerprint": decision_fingerprint(candidate, decision),
            "recorded_at": utc_now(),
            "lifecycle": "seeded",
        }

    def _queue_repair(
        self,
        state: dict[str, Any],
        record: dict[str, Any],
    ) -> None:
        candidate = record["candidate"]
        candidate_id = candidate["candidate_id"]
        candidate_dir = self.campaign_dir / "candidates" / candidate_id
        candidate_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(candidate_dir / "decision.json", record)
        request = {
            "schema": "mayou.autonomous-repair-request.v1",
            "campaign_id": state["campaign_id"],
            "candidate": candidate,
            "decision": record["decision"],
            "contract": {
                "first_step": "Submit a repair plan before editing files.",
                "must_preserve": [
                    "confidence thresholds",
                    "tile conservation",
                    "round ledger integrity",
                    "action state guards",
                    "single-owner device routing",
                ],
                "must_add": [
                    "real evidence fixture when applicable",
                    "positive regression",
                    "negative controls",
                    "targeted replay command",
                ],
                "forbidden": [
                    "tuning from three-room score or rank",
                    "cross-revision room reuse",
                    "gate relaxation without human review",
                ],
            },
            "created_at": utc_now(),
        }
        atomic_write_json(candidate_dir / "repair-request.json", request)
        atomic_write_json(self.campaign_dir / "repair-request.json", request)
        record["lifecycle"] = "repair_queued"
        state["active_candidate_id"] = candidate_id
        state["actions_frozen"] = bool(candidate.get("invariant_breach"))
        self._transition(state, "repair_queued", f"candidate {candidate_id} selected")

    def _select_record(
        self,
        records: Sequence[dict[str, Any]],
    ) -> dict[str, Any] | None:
        priorities = {
            DecisionAction.FIX_NOW.value: 0,
            DecisionAction.OPEN_EXPERIMENT.value: 1,
        }
        actionable = [
            item for item in records
            if item["decision"]["action"] in priorities
        ]
        if not actionable:
            return None
        return min(
            actionable,
            key=lambda item: (
                priorities[item["decision"]["action"]],
                -float(item["decision"].get("net_value") or 0.0),
                item["candidate"]["candidate_id"],
            ),
        )

    def ingest_cohort(
        self,
        *,
        cohort_id: str,
        revision: str,
        summary_path: Path,
        report_path: Path,
        phase: str = "observe",
        run_dir: str | None = None,
    ) -> dict[str, Any]:
        if phase not in {"observe", "canary", "confirmation"}:
            raise ValueError(f"Unsupported cohort phase: {phase}")
        state = self.load_state()
        allowed_states = {
            "observe": {"observing", "awaiting_evidence", "maintenance"},
            "canary": {"canary_ready"},
            "confirmation": {"confirmation_ready"},
        }
        active_cohort = state.get("active_cohort")
        if active_cohort:
            if state.get("status") != "cohort_complete":
                raise ValueError(
                    f"Cannot ingest an active cohort from state "
                    f"{state.get('status')!r}"
                )
            for field, actual in (
                ("cohort_id", cohort_id),
                ("phase", phase),
                ("revision", revision),
            ):
                if active_cohort.get(field) != actual:
                    raise ValueError(
                        f"Ingested cohort {field} does not match the reservation"
                    )
        elif state.get("status") not in allowed_states[phase]:
            raise ValueError(
                f"Cannot ingest a {phase} cohort from state "
                f"{state.get('status')!r}"
            )
        if any(item["cohort_id"] == cohort_id for item in state["cohorts"]):
            raise ValueError(f"Cohort already ingested: {cohort_id}")
        expected_revision = (
            state.get("candidate_revision")
            if phase in {"canary", "confirmation"}
            else state.get("active_revision")
        )
        if revision != expected_revision:
            raise ValueError(
                f"Cohort revision {revision!r} does not match expected "
                f"revision {expected_revision!r} for phase {phase}"
            )
        summary = read_json(summary_path)
        report = read_json(report_path)
        if not str(report.get("schema", "")).startswith(
            "mayou.long-run-acceptance-gate."
        ):
            raise ValueError("Cohort report is not a Mayou acceptance gate")

        destination = self.campaign_dir / "cohorts" / cohort_id
        destination.mkdir(parents=True, exist_ok=False)
        summary_copy = destination / "acceptance-summary.json"
        report_copy = destination / "acceptance-report.json"
        shutil.copy2(summary_path, summary_copy)
        shutil.copy2(report_path, report_copy)
        candidates = build_candidates_from_acceptance(
            report,
            summary,
            cohort_id=cohort_id,
            evidence_paths=[str(summary_copy), str(report_copy)],
        )
        records = [
            self._candidate_record(
                candidate,
                decide_candidate(candidate, self._decision_policy()),
            )
            for candidate in candidates
        ]
        atomic_write_json(destination / "decisions.json", {
            "schema": "mayou.autonomous-cohort-decisions.v1",
            "cohort_id": cohort_id,
            "records": records,
        })
        cohort = {
            "cohort_id": cohort_id,
            "phase": phase,
            "revision": revision,
            "run_dir": run_dir,
            "ingested_at": utc_now(),
            "acceptance_status": report.get("status"),
            "summary": str(summary_copy),
            "report": str(report_copy),
            "candidate_ids": [item.candidate_id for item in candidates],
        }
        state["cohorts"].append(cohort)
        state["active_cohort"] = None
        state["candidates"].extend(records)
        selected = self._select_record(records)

        if phase == "observe":
            if selected:
                state["consecutive_no_change_cohorts"] = 0
                self._queue_repair(state, selected)
            elif any(
                item["decision"]["action"] == DecisionAction.HUMAN_REVIEW.value
                for item in records
            ):
                state["actions_frozen"] = True
                self._transition(state, "human_review", "candidate exceeded automatic risk envelope")
            elif any(
                item["decision"]["action"] == DecisionAction.COLLECT_MORE.value
                for item in records
            ):
                self._transition(state, "awaiting_evidence", "candidate seeds need independent evidence")
            else:
                state["consecutive_no_change_cohorts"] += 1
                convergence = int(self.policy.get("campaign", {}).get(
                    "convergence_windows", 3,
                ))
                new_status = (
                    "maintenance"
                    if state["consecutive_no_change_cohorts"] >= convergence
                    else "observing"
                )
                self._transition(state, new_status, "cohort produced no worthwhile candidate")
        else:
            self._handle_candidate_cohort(state, cohort, report)

        self._save_state(state)
        self._write_heartbeat(state, f"ingested cohort {cohort_id}")
        self._event("cohort_ingested", cohort)
        return state

    def reserve_live_cohort(
        self,
        *,
        cohort_id: str,
        revision: str,
        phase: str,
        run_dir: str,
    ) -> dict[str, Any]:
        if phase not in {"observe", "canary", "confirmation"}:
            raise ValueError(f"Unsupported cohort phase: {phase}")
        state = self.load_state()
        allowed_states = {
            "observe": {"observing", "awaiting_evidence", "maintenance"},
            "canary": {"canary_ready"},
            "confirmation": {"confirmation_ready"},
        }
        if state.get("status") not in allowed_states[phase]:
            raise ValueError(
                f"Cannot reserve a {phase} cohort from state "
                f"{state.get('status')!r}"
            )
        if state.get("active_cohort"):
            raise ValueError("A campaign may have only one active live cohort")
        if any(item["cohort_id"] == cohort_id for item in state["cohorts"]):
            raise ValueError(f"Cohort already exists: {cohort_id}")
        expected_revision = (
            state.get("candidate_revision")
            if phase in {"canary", "confirmation"}
            else state.get("active_revision")
        )
        if revision != expected_revision:
            raise ValueError(
                f"Reserved revision {revision!r} does not match expected "
                f"revision {expected_revision!r}"
            )
        state["active_cohort"] = {
            "cohort_id": cohort_id,
            "phase": phase,
            "revision": revision,
            "run_dir": run_dir,
            "stage": "reserved",
            "reserved_at": utc_now(),
            "updated_at": utc_now(),
            "completed_rooms": 0,
            "rooms": [],
            "process_manifest": None,
            "note": None,
        }
        self._transition(state, "cohort_starting", f"cohort {cohort_id} reserved")
        self._save_state(state)
        self._write_heartbeat(state, f"cohort {cohort_id} reserved")
        self._event("live_cohort_reserved", dict(state["active_cohort"]))
        return state

    def update_live_cohort(
        self,
        *,
        cohort_id: str,
        stage: str,
        completed_rooms: int | None = None,
        room_code: str | None = None,
        evidence_dir: str | None = None,
        process_manifest: str | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        if stage not in {"starting", "monitoring", "complete", "failed"}:
            raise ValueError(f"Unsupported live cohort stage: {stage}")
        state = self.load_state()
        cohort = state.get("active_cohort")
        if not cohort or cohort.get("cohort_id") != cohort_id:
            raise ValueError(f"No active reservation for cohort {cohort_id}")
        current_completed = int(cohort.get("completed_rooms") or 0)
        if completed_rooms is not None:
            if completed_rooms < current_completed:
                raise ValueError("completed_rooms cannot decrease")
            maximum = int(self.policy.get("campaign", {}).get(
                "rooms_per_cohort", 3,
            ))
            if completed_rooms > maximum:
                raise ValueError("completed_rooms exceeds the cohort room budget")
            cohort["completed_rooms"] = completed_rooms
        if room_code:
            rooms = cohort.setdefault("rooms", [])
            existing = next(
                (item for item in rooms if item["room_code"] == room_code),
                None,
            )
            if existing:
                if evidence_dir:
                    existing["evidence_dir"] = evidence_dir
            else:
                rooms.append({
                    "room_code": room_code,
                    "evidence_dir": evidence_dir,
                    "first_seen_at": utc_now(),
                })
        if process_manifest:
            cohort["process_manifest"] = process_manifest
        if note:
            cohort["note"] = note
        cohort["stage"] = stage
        cohort["updated_at"] = utc_now()
        if stage == "monitoring":
            self._transition(state, "cohort_running", f"cohort {cohort_id} is monitoring")
        elif stage == "complete":
            expected_rooms = int(self.policy.get("campaign", {}).get(
                "rooms_per_cohort", 3,
            ))
            if int(cohort.get("completed_rooms") or 0) < expected_rooms:
                raise ValueError(
                    f"Cannot complete a cohort before {expected_rooms} rooms"
                )
            self._transition(state, "cohort_complete", f"cohort {cohort_id} completed")
        elif stage == "failed":
            state["actions_frozen"] = True
            self._transition(state, "live_incident", f"cohort {cohort_id} failed")
        self._save_state(state)
        self._write_heartbeat(state, f"cohort {cohort_id} stage={stage}")
        self._event("live_cohort_updated", {
            "cohort_id": cohort_id,
            "stage": stage,
            "completed_rooms": cohort.get("completed_rooms"),
            "room_code": room_code,
            "evidence_dir": evidence_dir,
            "note": note,
        })
        return state

    def _handle_candidate_cohort(
        self,
        state: dict[str, Any],
        cohort: Mapping[str, Any],
        report: Mapping[str, Any],
    ) -> None:
        if report.get("status") != "accepted":
            state["actions_frozen"] = True
            self._transition(
                state,
                "rollback_required",
                f"{cohort['phase']} cohort did not pass acceptance",
            )
            return
        if cohort["phase"] == "canary":
            state["confirmation_cohorts_passed"] = 0
            required = int(self.policy.get("campaign", {}).get(
                "confirmation_cohorts", 1,
            ))
            if required <= 0:
                self._promote(state)
            else:
                self._transition(state, "confirmation_ready", "canary passed all gates")
            return
        state["confirmation_cohorts_passed"] += 1
        required = int(self.policy.get("campaign", {}).get(
            "confirmation_cohorts", 1,
        ))
        if state["confirmation_cohorts_passed"] >= required:
            self._promote(state)
        else:
            self._transition(state, "confirmation_ready", "more confirmation cohorts are required")

    def _promote(self, state: dict[str, Any]) -> None:
        revision = state.get("candidate_revision")
        candidate_id = state.get("active_candidate_id")
        if not revision or not candidate_id:
            raise ValueError("Cannot promote without an active candidate revision")
        for record in state["candidates"]:
            if record["candidate"]["candidate_id"] == candidate_id:
                record["lifecycle"] = "promoted"
                record["promoted_at"] = utc_now()
        state["active_revision"] = revision
        state["revisions"].append({
            "revision": revision,
            "candidate_id": candidate_id,
            "status": "active",
            "activated_at": utc_now(),
        })
        state["candidate_revision"] = None
        state["active_candidate_id"] = None
        state["active_repair_plan"] = None
        state["active_repair_result"] = None
        state["actions_frozen"] = False
        state["confirmation_cohorts_passed"] = 0
        state["consecutive_no_change_cohorts"] = 0
        self._transition(state, "observing", f"revision {revision} promoted")

    def submit_candidate(self, candidate_path: Path) -> dict[str, Any]:
        state = self.load_state()
        if state.get("status") not in {
            "observing", "awaiting_evidence", "maintenance",
        }:
            raise ValueError(
                f"Cannot submit a candidate from state {state.get('status')!r}"
            )
        if state.get("active_candidate_id"):
            raise ValueError("A campaign may have only one active candidate")
        candidate = Candidate.from_dict(read_json(candidate_path))
        if not any(
            item["cohort_id"] == candidate.cohort_id
            for item in state["cohorts"]
        ):
            raise ValueError(f"Unknown candidate cohort: {candidate.cohort_id}")
        if any(
            item["candidate"]["candidate_id"] == candidate.candidate_id
            for item in state["candidates"]
        ):
            raise ValueError(f"Candidate already exists: {candidate.candidate_id}")
        decision = decide_candidate(candidate, self._decision_policy())
        record = self._candidate_record(candidate, decision)
        record["lifecycle"] = "analyzed"
        state["candidates"].append(record)
        candidate_dir = self.campaign_dir / "candidates" / candidate.candidate_id
        candidate_dir.mkdir(parents=True, exist_ok=False)
        atomic_write_json(candidate_dir / "candidate.json", candidate.to_dict())
        atomic_write_json(candidate_dir / "decision.json", record)
        if decision.action in {DecisionAction.FIX_NOW, DecisionAction.OPEN_EXPERIMENT}:
            self._queue_repair(state, record)
        elif decision.action is DecisionAction.HUMAN_REVIEW:
            state["actions_frozen"] = True
            self._transition(state, "human_review", "external candidate exceeded automatic risk envelope")
        elif decision.action is DecisionAction.COLLECT_MORE:
            self._transition(state, "awaiting_evidence", "external candidate needs more evidence")
        self._save_state(state)
        self._write_heartbeat(state, f"candidate {candidate.candidate_id} analyzed")
        self._event("candidate_submitted", {
            "candidate_id": candidate.candidate_id,
            "decision": decision.action.value,
        })
        return state

    def _safe_relative_path(self, rendered: str) -> str:
        normalized = rendered.replace("\\", "/")
        pure = PurePosixPath(normalized)
        if pure.is_absolute() or ".." in pure.parts or not pure.parts:
            raise ValueError(f"Unsafe repository path: {rendered!r}")
        return pure.as_posix()

    def _validate_change_paths(self, paths: Sequence[str]) -> list[str]:
        safety = self.policy.get("safety") or {}
        allowed = [
            self._safe_relative_path(item).rstrip("/")
            for item in safety.get("allowed_change_roots", [])
        ]
        protected = {
            self._safe_relative_path(item)
            for item in safety.get("protected_files", [])
        }
        normalized: list[str] = []
        for rendered in paths:
            relative = self._safe_relative_path(rendered)
            if relative in protected:
                raise ValueError(f"Protected file requires human review: {relative}")
            if not any(
                relative == prefix or relative.startswith(f"{prefix}/")
                for prefix in allowed
            ):
                raise ValueError(f"Path is outside automatic repair scope: {relative}")
            normalized.append(relative)
        if not normalized:
            raise ValueError("A repair plan must name at least one changed file")
        if len(normalized) != len(set(normalized)):
            raise ValueError("A repair plan cannot contain duplicate paths")
        return normalized

    def begin_repair(self, plan_path: Path) -> dict[str, Any]:
        state = self.load_state()
        if state.get("status") != "repair_queued":
            raise ValueError(f"Cannot begin repair from state {state.get('status')!r}")
        plan = read_json(plan_path)
        if plan.get("schema") != REPAIR_PLAN_SCHEMA:
            raise ValueError("Unsupported repair plan schema")
        if plan.get("candidate_id") != state.get("active_candidate_id"):
            raise ValueError("Repair plan candidate does not match the active candidate")
        revision = str(plan.get("proposed_revision") or "")
        if not revision or revision == state.get("active_revision"):
            raise ValueError("Repair plan must use a new revision")
        changed_files = self._validate_change_paths(plan.get("changed_files") or [])
        plan["changed_files"] = changed_files
        candidate_dir = self.campaign_dir / "candidates" / state["active_candidate_id"]
        backup_dir = candidate_dir / "pre-patch"
        hashes: dict[str, str | None] = {}
        for relative in changed_files:
            source = self.root / relative
            hashes[relative] = file_hash(source)
            if source.is_file():
                backup = backup_dir / relative
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, backup)
        plan["captured_at"] = utc_now()
        plan["pre_patch_hashes"] = hashes
        stored_plan = candidate_dir / "repair-plan.json"
        atomic_write_json(stored_plan, plan)
        state["candidate_revision"] = revision
        state["active_repair_plan"] = str(stored_plan)
        self._transition(state, "repairing", f"repair plan captured for {revision}")
        self._save_state(state)
        self._write_heartbeat(state, "repair plan captured; worker may edit scoped files")
        self._event("repair_begun", {
            "candidate_id": state["active_candidate_id"],
            "revision": revision,
            "changed_files": changed_files,
        })
        return state

    def submit_repair(self, result_path: Path) -> dict[str, Any]:
        state = self.load_state()
        if state.get("status") != "repairing":
            raise ValueError(f"Cannot submit repair from state {state.get('status')!r}")
        result = read_json(result_path)
        if result.get("schema") != REPAIR_RESULT_SCHEMA:
            raise ValueError("Unsupported repair result schema")
        if result.get("candidate_id") != state.get("active_candidate_id"):
            raise ValueError("Repair result candidate does not match the active candidate")
        if result.get("revision") != state.get("candidate_revision"):
            raise ValueError("Repair result revision does not match the planned revision")
        plan = read_json(Path(state["active_repair_plan"]))
        result_files = self._validate_change_paths(result.get("changed_files") or [])
        if result_files != plan["changed_files"]:
            raise ValueError("Repair result changed_files must exactly match the repair plan")
        after_hashes = {
            relative: file_hash(self.root / relative)
            for relative in result_files
        }
        if all(
            after_hashes[path] == plan["pre_patch_hashes"][path]
            for path in result_files
        ):
            raise ValueError("Repair result did not change any planned file")

        fixtures = [
            self._safe_relative_path(item)
            for item in result.get("fixture_paths") or []
        ]
        tests = [
            self._safe_relative_path(item)
            for item in result.get("test_paths") or []
        ]
        active_record = next(
            item for item in state["candidates"]
            if item["candidate"]["candidate_id"] == state["active_candidate_id"]
        )
        fixture_kinds = set(self.policy.get("safety", {}).get(
            "fixture_required_for_kinds", [],
        ))
        if active_record["candidate"]["kind"] in fixture_kinds and not fixtures:
            raise ValueError("This candidate kind requires at least one evidence fixture")
        for relative in fixtures + tests:
            if not (self.root / relative).is_file():
                raise ValueError(f"Declared fixture or test does not exist: {relative}")
        if not tests:
            raise ValueError("Repair result must declare at least one targeted test file")
        if not any(relative in result_files for relative in tests):
            raise ValueError("At least one declared targeted test must be changed by the repair")
        targeted = result.get("targeted_commands") or []
        if not targeted:
            raise ValueError("Repair result must include at least one targeted command")
        self._validate_commands(targeted)
        result["after_hashes"] = after_hashes
        result["submitted_at"] = utc_now()
        candidate_dir = self.campaign_dir / "candidates" / state["active_candidate_id"]
        stored_result = candidate_dir / "repair-result.json"
        atomic_write_json(stored_result, result)
        state["active_repair_result"] = str(stored_result)
        active_record["lifecycle"] = "testing"
        self._transition(state, "testing", "repair submitted for deterministic test ladder")
        self._save_state(state)
        self._write_heartbeat(state, "repair submitted; offline gate pending")
        self._event("repair_submitted", {
            "candidate_id": state["active_candidate_id"],
            "revision": state["candidate_revision"],
            "after_hashes": after_hashes,
        })
        return state

    def _expand_argv(self, argv: Sequence[str], state: Mapping[str, Any]) -> list[str]:
        substitutions = {
            "${PYTHON}": sys.executable,
            "${ROOT}": str(self.root),
            "${CAMPAIGN_DIR}": str(self.campaign_dir),
            "${CANDIDATE_ID}": str(state.get("active_candidate_id") or ""),
            "${REVISION}": str(state.get("candidate_revision") or ""),
        }
        return [substitutions.get(str(item), str(item)) for item in argv]

    def _validate_commands(self, commands: Sequence[Mapping[str, Any]]) -> None:
        seen: set[str] = set()
        for command in commands:
            command_id = str(command.get("id") or "")
            argv = command.get("argv")
            if not command_id or command_id in seen:
                raise ValueError("Test commands require unique non-empty ids")
            if not isinstance(argv, list) or not argv or not all(
                isinstance(item, str) and item for item in argv
            ):
                raise ValueError(f"Test command {command_id!r} has invalid argv")
            timeout = command.get("timeout_seconds", 600)
            if not isinstance(timeout, (int, float)) or timeout <= 0:
                raise ValueError(f"Test command {command_id!r} has invalid timeout")
            seen.add(command_id)

    def _protected_changes(self, state: Mapping[str, Any]) -> list[str]:
        changed: list[str] = []
        for relative, expected in state.get("protected_hashes", {}).items():
            if file_hash(self.root / relative) != expected:
                changed.append(relative)
        return changed

    def run_test_ladder(self) -> dict[str, Any]:
        state = self.load_state()
        if state.get("status") != "testing":
            raise ValueError(f"Cannot run tests from state {state.get('status')!r}")
        result_manifest = read_json(Path(state["active_repair_result"]))
        commands = list(result_manifest.get("targeted_commands") or [])
        commands.extend(self.policy.get("testing", {}).get("mandatory_commands", []))
        self._validate_commands(commands)
        protected_changes = self._protected_changes(state)
        gate_dir = (
            self.campaign_dir
            / "candidates"
            / state["active_candidate_id"]
            / "offline-gate"
        )
        gate_started_at = utc_now()
        results: list[CommandResult] = []
        if not protected_changes:
            for command in commands:
                argv = self._expand_argv(command["argv"], state)
                executable = Path(argv[0]).name.lower()
                allowed = {
                    item.lower()
                    for item in self.policy.get("testing", {}).get(
                        "allowed_executables", ["python", "python.exe"],
                    )
                }
                allowed.add(Path(sys.executable).name.lower())
                if executable not in allowed:
                    raise ValueError(f"Executable is not allowed in test ladder: {argv[0]}")
                command_result = self.runner.run(
                    command["id"],
                    argv,
                    cwd=self.root,
                    timeout_seconds=float(command.get("timeout_seconds", 600)),
                    log_dir=gate_dir / "logs",
                )
                results.append(command_result)
                if not command_result.passed:
                    break
        passed = not protected_changes and bool(results) and all(
            item.passed for item in results
        ) and len(results) == len(commands)
        report = {
            "schema": "mayou.autonomous-offline-gate.v1",
            "candidate_id": state["active_candidate_id"],
            "revision": state["candidate_revision"],
            "started_at": gate_started_at,
            "completed_at": utc_now(),
            "passed": passed,
            "protected_file_changes": protected_changes,
            "commands": [asdict(item) | {"passed": item.passed} for item in results],
            "expected_command_count": len(commands),
        }
        atomic_write_json(gate_dir / "offline-gate.json", report)
        active_record = next(
            item for item in state["candidates"]
            if item["candidate"]["candidate_id"] == state["active_candidate_id"]
        )
        if passed:
            active_record["lifecycle"] = "offline_passed"
            self._transition(state, "canary_ready", "all offline gates passed")
        else:
            active_record["lifecycle"] = "offline_failed"
            state["actions_frozen"] = True
            rollback = self._rollback_patch(state)
            report["rollback"] = rollback
            atomic_write_json(gate_dir / "offline-gate.json", report)
            if protected_changes:
                self._transition(
                    state,
                    "human_review",
                    "protected control-plane files changed outside the repair plan",
                )
            else:
                self._transition(
                    state,
                    "repair_queued" if rollback["restored"] else "rollback_blocked",
                    "offline gate failed and patch rollback was attempted",
                )
        self._save_state(state)
        self._write_heartbeat(state, "offline gate complete")
        self._event("offline_gate_completed", {
            "candidate_id": state["active_candidate_id"],
            "passed": passed,
            "protected_changes": protected_changes,
        })
        return report

    def _rollback_patch(self, state: Mapping[str, Any]) -> dict[str, Any]:
        plan = read_json(Path(str(state["active_repair_plan"])))
        result = read_json(Path(str(state["active_repair_result"])))
        candidate_dir = self.campaign_dir / "candidates" / str(
            state["active_candidate_id"]
        )
        conflicts = [
            relative for relative, expected in result["after_hashes"].items()
            if file_hash(self.root / relative) != expected
        ]
        if conflicts:
            rollback = {
                "restored": False,
                "conflicts": conflicts,
                "reason": "Files changed after repair submission.",
            }
            atomic_write_json(candidate_dir / "rollback.json", rollback)
            return rollback
        restored: list[str] = []
        for relative, previous_hash in plan["pre_patch_hashes"].items():
            destination = self.root / relative
            if previous_hash is None:
                if destination.exists():
                    destination.unlink()
            else:
                backup = candidate_dir / "pre-patch" / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(backup, destination)
            restored.append(relative)
        rollback = {
            "restored": True,
            "conflicts": [],
            "restored_files": restored,
            "completed_at": utc_now(),
        }
        atomic_write_json(candidate_dir / "rollback.json", rollback)
        return rollback

    def tick(self) -> dict[str, Any]:
        state = self.load_state()
        note = "idle"
        if state.get("status") == "testing":
            self.run_test_ladder()
            state = self.load_state()
            note = "ran offline test ladder"
        self._write_heartbeat(state, note)
        return state

    def pause(self, reason: str) -> dict[str, Any]:
        state = self.load_state()
        if state.get("status") == "paused":
            return state
        state["paused_from"] = state.get("status")
        state["pause_reason"] = reason
        state["paused_at"] = utc_now()
        state["actions_frozen"] = True
        self._transition(state, "paused", reason)
        self._save_state(state)
        self._write_heartbeat(state, f"paused: {reason}")
        return state


def _path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser("init")
    init_parser.add_argument("--campaign-dir", required=True)
    init_parser.add_argument("--policy", required=True)
    init_parser.add_argument("--baseline-revision", required=True)
    init_parser.add_argument("--source-campaign-state")

    for name in ("status", "tick", "run-tests"):
        child = subparsers.add_parser(name)
        child.add_argument("--campaign-dir", required=True)

    pause = subparsers.add_parser("pause")
    pause.add_argument("--campaign-dir", required=True)
    pause.add_argument("--reason", required=True)

    ingest = subparsers.add_parser("ingest")
    ingest.add_argument("--campaign-dir", required=True)
    ingest.add_argument("--cohort-id", required=True)
    ingest.add_argument("--revision", required=True)
    ingest.add_argument("--summary", required=True)
    ingest.add_argument("--report", required=True)
    ingest.add_argument("--phase", choices=("observe", "canary", "confirmation"), default="observe")
    ingest.add_argument("--run-dir")

    reserve = subparsers.add_parser("reserve-cohort")
    reserve.add_argument("--campaign-dir", required=True)
    reserve.add_argument("--cohort-id", required=True)
    reserve.add_argument("--revision", required=True)
    reserve.add_argument("--phase", choices=("observe", "canary", "confirmation"), required=True)
    reserve.add_argument("--run-dir", required=True)

    live_stage = subparsers.add_parser("cohort-stage")
    live_stage.add_argument("--campaign-dir", required=True)
    live_stage.add_argument("--cohort-id", required=True)
    live_stage.add_argument("--stage", choices=("starting", "monitoring", "complete", "failed"), required=True)
    live_stage.add_argument("--completed-rooms", type=int)
    live_stage.add_argument("--room-code")
    live_stage.add_argument("--evidence-dir")
    live_stage.add_argument("--process-manifest")
    live_stage.add_argument("--note")

    candidate = subparsers.add_parser("candidate")
    candidate.add_argument("--campaign-dir", required=True)
    candidate.add_argument("--file", required=True)

    plan = subparsers.add_parser("plan-repair")
    plan.add_argument("--campaign-dir", required=True)
    plan.add_argument("--file", required=True)

    repair = subparsers.add_parser("submit-repair")
    repair.add_argument("--campaign-dir", required=True)
    repair.add_argument("--file", required=True)

    run = subparsers.add_parser("run")
    run.add_argument("--campaign-dir", required=True)
    run.add_argument("--poll", type=float, default=30.0)
    run.add_argument("--max-ticks", type=int, default=0)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "init":
        orchestrator = CampaignOrchestrator.initialize(
            _path(args.campaign_dir),
            policy_path=_path(args.policy),
            baseline_revision=args.baseline_revision,
            source_campaign_state=(
                _path(args.source_campaign_state)
                if args.source_campaign_state
                else None
            ),
        )
        print(json.dumps(orchestrator.load_state(), ensure_ascii=False, indent=2))
        return 0

    orchestrator = CampaignOrchestrator(_path(args.campaign_dir))
    if args.command == "status":
        print(json.dumps(orchestrator.load_state(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "run":
        ticks = 0
        while args.max_ticks <= 0 or ticks < args.max_ticks:
            with orchestrator.lease():
                orchestrator.tick()
            ticks += 1
            if args.max_ticks <= 0 or ticks < args.max_ticks:
                time.sleep(max(0.1, args.poll))
        return 0

    with orchestrator.lease():
        if args.command == "tick":
            payload = orchestrator.tick()
        elif args.command == "run-tests":
            payload = orchestrator.run_test_ladder()
        elif args.command == "ingest":
            payload = orchestrator.ingest_cohort(
                cohort_id=args.cohort_id,
                revision=args.revision,
                summary_path=_path(args.summary),
                report_path=_path(args.report),
                phase=args.phase,
                run_dir=args.run_dir,
            )
        elif args.command == "candidate":
            payload = orchestrator.submit_candidate(_path(args.file))
        elif args.command == "reserve-cohort":
            payload = orchestrator.reserve_live_cohort(
                cohort_id=args.cohort_id,
                revision=args.revision,
                phase=args.phase,
                run_dir=args.run_dir,
            )
        elif args.command == "cohort-stage":
            payload = orchestrator.update_live_cohort(
                cohort_id=args.cohort_id,
                stage=args.stage,
                completed_rooms=args.completed_rooms,
                room_code=args.room_code,
                evidence_dir=args.evidence_dir,
                process_manifest=args.process_manifest,
                note=args.note,
            )
        elif args.command == "plan-repair":
            payload = orchestrator.begin_repair(_path(args.file))
        elif args.command == "submit-repair":
            payload = orchestrator.submit_repair(_path(args.file))
        elif args.command == "pause":
            payload = orchestrator.pause(args.reason)
        else:
            raise AssertionError(args.command)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
