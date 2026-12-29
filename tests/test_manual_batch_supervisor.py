import json
from pathlib import Path
import subprocess

import pytest

import tools.adb.manual_batch_supervisor as supervisor
from src.state.operation_mode import read_operation_mode
from tools.adb.manual_batch_supervisor import (
    acquire_supervisor_lock,
    archive_room_evidence,
    atomic_write,
    capture_contract_issues,
    corroborated_watchdog_anomalies,
    critical_issues,
    formal_room_contract_issues,
    live_batch_process_contract_issues,
    execution_state_is_stale_for_current_round,
    retire_stale_execution_state,
    read_json,
    recoverable_runtime_issues,
    release_supervisor_lock,
    room_verification_issues,
)


def test_baojing_modal_is_archived_as_a_verified_in_room_view(
    tmp_path: Path,
    monkeypatch,
) -> None:
    frame = tmp_path / "V1-7.png"
    frame.write_bytes(b"frame")
    for name in (
        "live-state.json", "validation-live.json", "room-manager.json",
    ):
        path = tmp_path / name
        path.write_text("{}", encoding="utf-8")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    for name in ("run-config.json", "source-manifest.json", "processes-started.json"):
        (run_dir / name).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(supervisor, "LIVE_STATE", tmp_path / "live-state.json")
    monkeypatch.setattr(
        supervisor, "VALIDATION_STATE", tmp_path / "validation-live.json",
    )
    monkeypatch.setattr(supervisor, "ROOM_STATE", tmp_path / "room-manager.json")
    live = {
        "devices": {
            "V1-7": {
                "frame": str(frame),
                "actions": {"game_table": False, "baojing_confirm": True},
            },
        },
    }

    target = archive_room_evidence(
        run_dir=run_dir,
        room_code="635419",
        suffix="start",
        live_state=live,
        room_state={},
    )
    manifest = json.loads(
        (target / "verification-manifest.json").read_text(encoding="utf-8")
    )

    assert manifest["verified_devices"] == ["V1-7"]


def test_complete_room_manager_evidence_is_not_downgraded_by_transient_state(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    target = run_dir / "room-evidence" / "177475-start"
    target.mkdir(parents=True)
    manifest_path = target / "verification-manifest.json"
    original = {
        "room_code": "177475",
        "account_mapping": supervisor.DEVICE_ACCOUNTS,
        "verified_devices": sorted(supervisor.DEVICE_NAMES),
        "four_views_archived": True,
        "created_at": "room-manager",
    }
    manifest_path.write_text(json.dumps(original), encoding="utf-8")

    archived = archive_room_evidence(
        run_dir=run_dir,
        room_code="177475",
        suffix="start",
        live_state={"devices": {"V1-6": {"actions": {}}}},
        room_state={},
    )

    assert archived == target
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == original


def test_final_evidence_uses_room_manager_consensus_frames(
    tmp_path: Path,
    monkeypatch,
) -> None:
    for name in (
        "live-state.json", "validation-live.json", "room-manager.json",
    ):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    for name in ("run-config.json", "source-manifest.json", "processes-started.json"):
        (run_dir / name).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(supervisor, "LIVE_STATE", tmp_path / "live-state.json")
    monkeypatch.setattr(
        supervisor, "VALIDATION_STATE", tmp_path / "validation-live.json",
    )
    monkeypatch.setattr(supervisor, "ROOM_STATE", tmp_path / "room-manager.json")
    final_frames = {}
    for device in supervisor.DEVICE_NAMES:
        frame = tmp_path / f"final-{device}.png"
        frame.write_bytes(device.encode("ascii"))
        final_frames[device] = str(frame)

    target = archive_room_evidence(
        run_dir=run_dir,
        room_code="438325",
        suffix="final",
        live_state={
            "devices": {
                device: {
                    "frame": final_frames[device],
                    "actions": {"final_score": False},
                }
                for device in supervisor.DEVICE_NAMES
            },
        },
        room_state={
            "room_code": "438325",
            "final_detected_devices": list(supervisor.DEVICE_NAMES),
            "final_frame_paths": final_frames,
        },
    )
    manifest = json.loads(
        (target / "verification-manifest.json").read_text(encoding="utf-8")
    )

    assert manifest["verified_devices"] == sorted(supervisor.DEVICE_NAMES)
    assert manifest["four_views_archived"] is True
    assert room_verification_issues(manifest, room_code="438325") == []


def test_complete_final_evidence_is_not_downgraded_by_transient_state(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    target = run_dir / "room-evidence" / "438325-final"
    target.mkdir(parents=True)
    manifest_path = target / "verification-manifest.json"
    original = {
        "room_code": "438325",
        "account_mapping": supervisor.DEVICE_ACCOUNTS,
        "verified_devices": sorted(supervisor.DEVICE_NAMES),
        "four_views_archived": True,
        "created_at": "room-manager",
    }
    manifest_path.write_text(json.dumps(original), encoding="utf-8")

    archived = archive_room_evidence(
        run_dir=run_dir,
        room_code="438325",
        suffix="final",
        live_state={"devices": {"V1-6": {"actions": {}}}},
        room_state={},
    )

    assert archived == target
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == original


def test_partial_room_verification_manifest_fails_closed() -> None:
    issues = room_verification_issues(
        {
            "room_code": "177475",
            "account_mapping": supervisor.DEVICE_ACCOUNTS,
            "verified_devices": ["V1-4", "V1-5", "V1-7"],
            "four_views_archived": True,
        },
        room_code="177475",
    )

    assert issues == ["verified devices incomplete (3/4)"]


def test_runtime_services_uses_only_the_run_manifest(monkeypatch, tmp_path):
    atomic_write(tmp_path / "processes-started.json", {
        "processes": {
            "auto_player": {
                "pid": 42,
                "command": "python tools\\adb\\auto_player.py",
            },
            "panel_follower": {
                "pid": 43,
                "command": "python tools\\adb\\panel_follower.py",
            },
        },
    })
    monkeypatch.setattr(supervisor, "_pid_alive", lambda pid: pid == 42)
    monkeypatch.setattr(
        supervisor.subprocess,
        "run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("runtime supervision must not invoke WMI/CIM")
        ),
    )

    services, rows = supervisor.runtime_services(tmp_path)

    assert services["auto_player"] == [42]
    assert services["panel_follower"] == []
    auto_row = next(row for row in rows if row["service"] == "auto_player")
    follower_row = next(
        row for row in rows if row["service"] == "panel_follower"
    )
    assert auto_row["alive"] is True
    assert follower_row["alive"] is False
    assert {row["source"] for row in rows} == {"processes-started.json"}


def test_stop_action_services_skips_dead_pids_and_bounds_taskkill(monkeypatch):
    calls = []
    monkeypatch.setattr(supervisor, "_pid_alive", lambda pid: pid == 42)

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(supervisor.subprocess, "run", fake_run)

    stopped = supervisor.stop_action_services({
        name: ([41, 42] if name == "auto_player" else [])
        for name in supervisor.SERVICE_PATTERNS
    })

    assert stopped == [42]
    assert len(calls) == 1
    assert calls[0][0] == ["taskkill", "/PID", "42", "/T", "/F"]
    assert calls[0][1]["timeout"] == 5.0


def _live_state():
    devices = {
        device: {
            "available": True,
            "stale": False,
            "thread_alive": True,
            "fallback_active": False,
        }
        for device in ("V1-4", "V1-5", "V1-6", "V1-7")
    }
    return {
        "capture": {
            "backend": "persistent_h264_pyav",
            "equal_conditions": True,
            "all_available": True,
            "devices": devices,
        },
        "devices": {
            device: {"actions": {"game_table": True}}
            for device in devices
        },
    }


def test_capture_contract_accepts_four_equal_fresh_streams():
    assert capture_contract_issues(_live_state()) == []


def test_capture_contract_rejects_one_stale_stream():
    state = _live_state()
    state["capture"]["devices"]["V1-6"]["stale"] = True

    assert capture_contract_issues(state) == ["V1-6 capture stale"]


def test_restarting_suppresses_only_bounded_capture_transients():
    issues = [
        "capture all_available is not true",
        "V1-7 capture unavailable",
        "V1-7 capture stale",
        "V1-6 wrong page: lobby",
        "V1-7 capture worker stopped",
        "V1-7 capture fallback active",
        "execution failed: rejected",
    ]

    retained, suppressed = supervisor.suppress_room_transition_transients(
        issues,
        room_stage="restarting",
        stage_age=12.0,
    )

    assert retained == issues[4:]
    assert suppressed == issues[:4]


def test_restarting_capture_grace_expires_and_never_applies_in_game():
    issues = ["V1-7 capture unavailable", "V1-6 wrong page: lobby"]

    assert supervisor.suppress_room_transition_transients(
        issues,
        room_stage="restarting",
        stage_age=91.0,
    ) == (issues, [])
    assert supervisor.suppress_room_transition_transients(
        issues,
        room_stage="monitoring",
        stage_age=2.0,
    ) == (issues, [])


def test_only_transport_and_execution_lag_use_fail_closed_recovery_hold():
    assert recoverable_runtime_issues([
        "capture all_available is not true",
        "V1-7 capture stale",
        "V1-7 capture worker stopped",
    ]) is True
    assert recoverable_runtime_issues([
        "execution queued pending 41s",
        "execution visual_confirmed stuck 42s: discard",
    ]) is True
    assert recoverable_runtime_issues([
        "V1-7 action stuck 41s: discard_guide",
    ]) is False
    assert recoverable_runtime_issues([
        "round ledger conservation failed",
    ]) is False


def test_cleanup_suppresses_only_unknown_page_transition_warning():
    issues = [
        "V1-4 unrecognized page outside game table",
        "round ledger conservation failed",
    ]

    retained, suppressed = supervisor.suppress_room_transition_transients(
        issues,
        room_stage="cleanup",
        stage_age=8.0,
    )

    assert retained == ["round ledger conservation failed"]
    assert suppressed == ["V1-4 unrecognized page outside game table"]


def test_read_json_accepts_windows_utf8_bom(tmp_path):
    path = tmp_path / "processes-started.json"
    path.write_text('{"processes": {}}', encoding="utf-8-sig")

    assert read_json(path) == {"processes": {}}


def test_read_json_retries_atomic_replace_gap(monkeypatch, tmp_path):
    path = tmp_path / "room-manager.json"
    path.write_text('{"stage": "monitoring"}', encoding="utf-8")
    original_read_text = type(path).read_text
    attempts = 0

    def flaky_read_text(self, *args, **kwargs):
        nonlocal attempts
        if self == path and attempts < 2:
            attempts += 1
            raise FileNotFoundError(path)
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(type(path), "read_text", flaky_read_text)
    monkeypatch.setattr(supervisor.time, "sleep", lambda _seconds: None)

    assert read_json(path) == {"stage": "monitoring"}
    assert attempts == 2


def test_pending_command_files_do_not_scan_completed_history(
    monkeypatch, tmp_path,
):
    commands = tmp_path / "commands"
    done = commands / "done"
    done.mkdir(parents=True)
    pending = commands / "pending.cmd"
    completed = done / "2000123456789000000-action.cmd.out"
    for path in (pending, completed):
        path.write_text("ok", encoding="utf-8")
    monkeypatch.setattr(supervisor, "COMMANDS", commands)

    selected = supervisor._pending_command_files()

    assert selected == [pending]


def test_formal_room_contract_must_match_supervisor_run(tmp_path):
    valid = {
        "max_rooms": 10,
        "formal_evidence": True,
        "run_dir": str(tmp_path),
    }

    assert formal_room_contract_issues(
        valid,
        target_rooms=10,
        run_dir=tmp_path,
    ) == []
    invalid = dict(valid, formal_evidence=False, run_dir=tmp_path / "other")
    assert formal_room_contract_issues(
        invalid,
        target_rooms=10,
        run_dir=tmp_path,
    ) == [
        "formal room evidence gate disabled",
        "room manager run_dir does not match supervisor",
    ]


def _process_manifest(*, allow_discard: bool = True) -> dict:
    discard_flag = " --allow-discard" if allow_discard else ""
    return {
        "processes": {
            "auto_player": {
                "command": (
                    "python tools\\adb\\auto_player.py --seconds 86400"
                    f"{discard_flag} --operation-mode observe --devices "
                    "V1-4 V1-6 V1-7"
                ),
            },
            "panel_follower": {
                "command": (
                    "python tools\\adb\\panel_follower.py --target V1-5 "
                    "--peer-trace runtime\\batch\\baseline-trace.ndjson "
                    "--receipts-dir runtime\\batch\\execution-receipts "
                    "--execution-state runtime\\batch\\execution-state.json"
                ),
            },
            "validation_bridge": {
                "command": (
                    "python tools\\run_validation_bridge.py --target V1-5 "
                    "--execution-receipts-dir "
                    "runtime\\batch\\execution-receipts "
                    "--execution-state runtime\\batch\\execution-state.json"
                ),
            },
            "room_manager": {
                "command": (
                    "python tools\\adb\\room_manager.py --max-rooms 5 "
                    "--formal-evidence"
                ),
            },
        },
    }


def test_live_batch_process_contract_accepts_complete_action_ownership():
    assert live_batch_process_contract_issues(
        _process_manifest(),
        target_rooms=5,
    ) == []


def test_live_batch_process_contract_rejects_missing_discard_permission():
    assert live_batch_process_contract_issues(
        _process_manifest(allow_discard=False),
        target_rooms=5,
    ) == ["auto_player live batch is missing --allow-discard"]


def test_live_batch_process_contract_rejects_split_execution_state():
    manifest = _process_manifest()
    manifest["processes"]["validation_bridge"]["command"] = (
        "python tools\\run_validation_bridge.py --target V1-5 "
        "--execution-receipts-dir runtime\\other\\execution-receipts "
        "--execution-state runtime\\other\\execution-state.json"
    )

    assert live_batch_process_contract_issues(
        manifest,
        target_rooms=5,
    ) == [
        "validation_bridge execution receipts must match panel_follower",
        "validation_bridge execution state must match panel_follower",
    ]


def test_startup_barrier_requires_live_services_and_new_healthy_watchdog(
    tmp_path: Path,
    monkeypatch,
) -> None:
    manifest = _process_manifest()
    atomic_write(tmp_path / "processes-started.json", manifest)
    live_path = tmp_path / "live-state.json"
    validation_path = tmp_path / "validation.json"
    room_path = tmp_path / "room-manager.json"
    watchdog_path = tmp_path / "watchdog.json"
    atomic_write(live_path, _live_state())
    atomic_write(validation_path, {})
    atomic_write(room_path, {"stage": "monitoring"})
    atomic_write(watchdog_path, {"status": "healthy"})
    monkeypatch.setattr(supervisor, "LIVE_STATE", live_path)
    monkeypatch.setattr(supervisor, "VALIDATION_STATE", validation_path)
    monkeypatch.setattr(supervisor, "ROOM_STATE", room_path)
    monkeypatch.setattr(supervisor, "WATCHDOG_STATE", watchdog_path)
    services = {
        name: [100 + index]
        for index, name in enumerate(supervisor.SERVICE_PATTERNS)
    }
    monkeypatch.setattr(
        supervisor,
        "runtime_services",
        lambda _run_dir: (services, []),
    )
    now = supervisor.time.time()

    assert supervisor.startup_readiness_issues(
        tmp_path,
        target_rooms=5,
        now=now,
        max_state_age=15.0,
    ) == []

    atomic_write(watchdog_path, {"status": "warning"})
    services["auto_player"] = []
    issues = supervisor.startup_readiness_issues(
        tmp_path,
        target_rooms=5,
        now=supervisor.time.time(),
        max_state_age=15.0,
    )
    assert "startup service not ready: auto_player" in issues
    assert "startup watchdog is not healthy: warning" in issues

    generation_issues = supervisor.startup_readiness_issues(
        tmp_path,
        target_rooms=5,
        now=supervisor.time.time(),
        max_state_age=15.0,
        require_healthy_watchdog=False,
    )
    assert "startup service not ready: auto_player" in generation_issues
    assert not any(
        "watchdog is not healthy" in issue for issue in generation_issues
    )


def test_stale_execution_state_requires_two_conflicting_round_ids(tmp_path):
    execution = {
        "schema": "mayou.execution-state.v1",
        "target_device": "V1-5",
        "stage": "visual_confirmed",
        "ledger_round_id": "room-a-round-1",
        "controller_epoch": "controller-a",
        "controller_action_event_id": 7,
    }
    current = {
        "ledger": {"round_id": "room-a-round-2"},
        "bridge": {
            "controller_epoch": "controller-a",
            "target_action_event_id": 8,
        },
    }
    assert execution_state_is_stale_for_current_round(execution, current)
    assert not execution_state_is_stale_for_current_round(
        execution, {"ledger": {}},
    )
    assert not execution_state_is_stale_for_current_round(
        execution, {
            **current,
            "ledger": {"round_id": "room-a-round-1"},
        },
    )
    assert not execution_state_is_stale_for_current_round(
        execution, {
            **current,
            "bridge": {
                "controller_epoch": "controller-b",
                "target_action_event_id": 8,
            },
        },
    )
    assert not execution_state_is_stale_for_current_round(
        execution, {
            **current,
            "bridge": {
                "controller_epoch": "controller-a",
                "target_action_event_id": 7,
            },
        },
    )

    path = tmp_path / "execution-state.json"
    atomic_write(path, execution)
    retired = retire_stale_execution_state(
        path, execution, current, now=100.0,
    )

    assert retired["stage"] == "idle"
    assert retired["completion_basis"] == "stale_round_retired"
    archives = list(tmp_path.glob("execution-state-stale-*.json"))
    assert len(archives) == 1
    archive = archives[0]
    assert read_json(archive)["current_ledger_round_id"] == "room-a-round-2"
    assert read_json(archive)["current_controller_action_event_id"] == 8


def test_critical_issues_reject_failed_conservation_and_pending_execution():
    issues = critical_issues(
        live_state=_live_state(),
        validation={"ledger": {"invariants": {"conservation_ok": False}}},
        execution={
            "stage": "queued",
            "updated_at_epoch": 50.0,
        },
        now=100.0,
        execution_timeout=35.0,
    )

    assert issues == [
        "execution queued pending 50s",
        "round ledger conservation failed",
    ]


def test_critical_issues_reject_room_release():
    state = _live_state()
    state["devices"]["V1-4"]["actions"]["room_released"] = True

    assert critical_issues(
        live_state=state,
        validation={},
        execution={},
        now=100.0,
        execution_timeout=35.0,
    ) == ["V1-4 room released"]


def test_watchdog_service_false_positive_requires_local_corroboration():
    anomalies = [
        "service stopped: baseline_player",
        "service stopped: room_manager",
        "V1-6 action stuck 40s: pass_button",
    ]
    services = {
        "auto_player": [101],
        "room_manager": [],
    }

    assert corroborated_watchdog_anomalies(anomalies, services) == [
        "service stopped: room_manager",
        "V1-6 action stuck 40s: pass_button",
    ]


def test_stale_action_warning_is_suppressed_after_live_action_advances():
    anomaly = "V1-7 action stuck 42s: discard_guide"
    live_state = {
        "devices": {
            "V1-7": {
                "action_event_id": 2211,
                "active_actions": [],
                "actions": {"game_table": True, "discard_guide": False},
            },
        },
    }

    assert corroborated_watchdog_anomalies(
        [anomaly],
        {},
        live_state=live_state,
    ) == []


def test_stale_wrong_page_warning_requires_current_live_corroboration():
    anomaly = "V1-4 wrong page: system_settings"
    live_state = {
        "devices": {
            "V1-4": {
                "actions": {
                    "game_table": True,
                    "system_settings": True,
                },
            },
        },
    }

    assert corroborated_watchdog_anomalies(
        [anomaly],
        {},
        live_state=live_state,
    ) == []


def test_action_warning_remains_when_latest_live_state_still_has_action():
    anomaly = "V1-7 action stuck 42s: discard_guide"
    live_state = {
        "devices": {
            "V1-7": {
                "action_event_id": 2210,
                "active_actions": ["discard_guide"],
                "actions": {"game_table": True, "discard_guide": True},
            },
        },
    }

    assert corroborated_watchdog_anomalies(
        [anomaly],
        {},
        live_state=live_state,
    ) == [anomaly]


def test_fresh_pending_discard_owns_target_action_timeout():
    anomalies = [
        "V1-5 action stuck 37s: discard_guide",
        "V1-6 action stuck 37s: discard_guide",
    ]
    execution = {
        "stage": "queued",
        "target_device": "V1-5",
        "action": "discard",
        "updated_at_epoch": 96.0,
    }

    assert corroborated_watchdog_anomalies(
        anomalies,
        {},
        execution=execution,
        now=100.0,
        execution_timeout=35.0,
    ) == ["V1-6 action stuck 37s: discard_guide"]


def test_stale_or_completed_discard_does_not_mask_stuck_action():
    anomaly = "V1-5 action stuck 72s: discard_guide"
    stale = {
        "stage": "visual_confirmed",
        "target_device": "V1-5",
        "action": "discard",
        "updated_at_epoch": 50.0,
    }
    completed = dict(stale, stage="completed", updated_at_epoch=99.0)

    assert corroborated_watchdog_anomalies(
        [anomaly],
        {},
        execution=stale,
        now=100.0,
        execution_timeout=35.0,
    ) == [anomaly]
    assert corroborated_watchdog_anomalies(
        [anomaly],
        {},
        execution=completed,
        now=100.0,
        execution_timeout=35.0,
    ) == [anomaly]


def test_stale_execution_warning_is_suppressed_after_execution_advances():
    anomalies = [
        "execution queued stuck 40s: choose_chi_option",
        "stale validation_state: 35s",
    ]
    execution = {
        "stage": "queued",
        "action": "discard",
        "updated_at_epoch": 99.0,
    }

    assert corroborated_watchdog_anomalies(
        anomalies,
        {},
        execution=execution,
        state_ages={"validation_state": 2.0},
        now=100.0,
        execution_timeout=35.0,
        stale_seconds=35.0,
    ) == []


def test_live_execution_and_stale_state_warnings_remain_corroborated():
    anomalies = [
        "execution queued stuck 40s: choose_chi_option",
        "stale validation_state: 40s",
    ]
    execution = {
        "stage": "queued",
        "action": "choose_chi_option",
        "updated_at_epoch": 50.0,
    }

    assert corroborated_watchdog_anomalies(
        anomalies,
        {},
        execution=execution,
        state_ages={"validation_state": 40.0},
        now=100.0,
        execution_timeout=35.0,
        stale_seconds=35.0,
    ) == anomalies


def test_atomic_write_retries_windows_sharing_violation(
    tmp_path: Path,
    monkeypatch,
) -> None:
    target = tmp_path / "state.json"
    real_replace = supervisor.os.replace
    attempts = 0

    def flaky_replace(source, destination):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise PermissionError("sharing violation")
        return real_replace(source, destination)

    monkeypatch.setattr(supervisor.os, "replace", flaky_replace)
    monkeypatch.setattr(supervisor.time, "sleep", lambda _seconds: None)

    atomic_write(target, {"status": "monitoring"})

    assert attempts == 3
    assert json.loads(target.read_text(encoding="utf-8")) == {
        "status": "monitoring",
    }
    assert list(tmp_path.glob("*.tmp")) == []


def test_duplicate_supervisor_cannot_acquire_the_same_run(
    tmp_path: Path,
) -> None:
    lock = acquire_supervisor_lock(tmp_path)
    try:
        with pytest.raises(supervisor.SupervisorAlreadyRunning):
            acquire_supervisor_lock(tmp_path)
    finally:
        release_supervisor_lock(lock)


def test_unhandled_supervisor_error_freezes_and_records_crash(
    tmp_path: Path,
    monkeypatch,
) -> None:
    operation_mode = tmp_path / "operation-mode.json"
    watch_state = tmp_path / "manual-batch-watch.json"
    commands = tmp_path / "commands"
    room_state = tmp_path / "room-manager.json"
    live_state = tmp_path / "live-state.json"
    monkeypatch.setattr(supervisor, "OPERATION_MODE", operation_mode)
    monkeypatch.setattr(supervisor, "WATCH_STATE", watch_state)
    monkeypatch.setattr(supervisor, "COMMANDS", commands)
    monkeypatch.setattr(supervisor, "ROOM_STATE", room_state)
    monkeypatch.setattr(supervisor, "LIVE_STATE", live_state)
    atomic_write(tmp_path / "processes-started.json", {
        "processes": {"auto_player": {"pid": 123}},
    })
    monkeypatch.setattr(supervisor, "_pid_alive", lambda pid: pid == 123)
    incident = tmp_path / "incidents" / "crash"

    def fake_archive(**_kwargs):
        incident.mkdir(parents=True, exist_ok=True)
        return incident

    monkeypatch.setattr(supervisor, "archive_evidence", fake_archive)
    monkeypatch.setattr(supervisor, "stop_action_services", lambda _services: [123])

    result = supervisor.fail_closed_supervisor(
        tmp_path,
        RuntimeError("synthetic supervisor failure"),
    )

    assert result == 3
    assert read_operation_mode(operation_mode)["actions_frozen"] is True
    crash = json.loads(
        (tmp_path / "batch-supervisor-crash.json").read_text(encoding="utf-8")
    )
    assert crash["status"] == "frozen"
    assert crash["stopped_processes"] == [123]
    watch = json.loads(watch_state.read_text(encoding="utf-8"))
    assert watch["status"] == "paused"
    assert watch["actions_frozen"] is True


def test_crash_fallback_stops_manifest_action_pids_when_cim_is_down(
    tmp_path: Path,
    monkeypatch,
) -> None:
    operation_mode = tmp_path / "operation-mode.json"
    watch_state = tmp_path / "manual-batch-watch.json"
    commands = tmp_path / "commands"
    room_state = tmp_path / "room-manager.json"
    live_state = tmp_path / "live-state.json"
    monkeypatch.setattr(supervisor, "OPERATION_MODE", operation_mode)
    monkeypatch.setattr(supervisor, "WATCH_STATE", watch_state)
    monkeypatch.setattr(supervisor, "COMMANDS", commands)
    monkeypatch.setattr(supervisor, "ROOM_STATE", room_state)
    monkeypatch.setattr(supervisor, "LIVE_STATE", live_state)
    atomic_write(tmp_path / "processes-started.json", {
        "processes": {
            "panel_follower": {"pid": 17268},
            "auto_player": {"pid": 13776},
            "room_manager": {"pid": 1628},
            "watchdog": {"pid": 5036},
            "controller": {"pid": 4756},
        },
    })
    incident = tmp_path / "incidents" / "crash"
    monkeypatch.setattr(
        supervisor,
        "archive_evidence",
        lambda **_kwargs: (
            incident.mkdir(parents=True, exist_ok=True) or incident
        ),
    )
    stopped = []
    monkeypatch.setattr(
        supervisor,
        "stop_action_services",
        lambda services: stopped.extend(
            pid
            for name in supervisor.ACTION_SERVICES
            for pid in services[name]
        ) or list(stopped),
    )

    assert supervisor.fail_closed_supervisor(
        tmp_path,
        RuntimeError("synthetic CIM outage"),
    ) == 3

    assert set(stopped) == {17268, 13776, 1628, 5036}
    assert read_operation_mode(operation_mode)["actions_frozen"] is True
