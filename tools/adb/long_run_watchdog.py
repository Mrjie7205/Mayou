#!/usr/bin/env python3
"""Low-cost long-run health monitor for an active Mayou room."""
from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass, field
import heapq
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "runtime"
LIVE_STATE = RUNTIME / "live_state.json"
ROOM_STATE = RUNTIME / "room_manager.json"
VALIDATION_STATE = RUNTIME / "validation" / "live.json"
WATCHDOG_STATE = RUNTIME / "long_run_watchdog.json"
INCIDENTS = RUNTIME / "watchdog" / "incidents"
COMMANDS = RUNTIME / "commands"

REQUIRED_SERVICES = {
    "controller": "controller",
    "room_manager": "room_manager",
    "validation_bridge": "validation_bridge",
    "panel_follower": "panel_follower",
    "baseline_player": "auto_player",
    "frontend": "frontend",
}
CRITICAL_ACTIONS = {
    "android_home",
    "login_page",
    "lobby",
    "permission_dialog",
    "player_info_popup",
    "room_not_found_popup",
    "room_released",
    "system_settings",
}
ACTIONABLE_ACTIONS = {
    "action_bar",
    "baojing_confirm",
    "bi_choice_popup",
    "chi_button",
    "chi_choice_popup",
    "confirm_button",
    "discard_guide",
    "hu_button",
    "pass_button",
    "peng_button",
    "ready",
    "round_reveal_confirm",
    "submit_selected",
}
ROOM_STAGE_TIMEOUTS = {
    "cleanup": 30.0,
    "restarting": 180.0,
    "creating": 180.0,
    "joining": 180.0,
    # Room verification archives all four views before monitoring.  It is a
    # normal bounded stage, not an unknown-stage incident.
    "verifying": 180.0,
}
VALID_ROOM_STAGES = {"monitoring", "complete", *ROOM_STAGE_TIMEOUTS}
PENDING_EXECUTION_STAGES = {"queued", "visual_confirmed"}
INCIDENT_COMMAND_FILE_LIMIT = 24
INCIDENT_LOG_FILE_LIMIT = 24
JSON_READ_RETRIES = 3


@dataclass
class WatchMemory:
    event_id: Any = None
    event_changed_at: float = 0.0
    action_signatures: dict[
        str, tuple[tuple[str, ...], Any, float]
    ] = field(
        default_factory=dict,
    )
    anomaly_signature: tuple[str, ...] = ()
    anomaly_count: int = 0
    anomaly_last_seen_at: float = 0.0
    incident_signature: tuple[str, ...] = ()
    incident_dir: str | None = None
    room_stage: str | None = None
    room_stage_changed_at: float = 0.0


_DYNAMIC_SECONDS = re.compile(r"\b\d+(?:\.\d+)?s\b")


def canonical_anomaly_signature(anomalies: list[str]) -> tuple[str, ...]:
    return tuple(_DYNAMIC_SECONDS.sub("<seconds>", item) for item in anomalies)


def update_anomaly_memory(
    memory: WatchMemory,
    anomalies: list[str],
    *,
    now: float,
    reset_seconds: float,
) -> tuple[str, ...]:
    signature = canonical_anomaly_signature(anomalies)
    if signature:
        still_same_incident = (
            signature == memory.anomaly_signature
            and now - memory.anomaly_last_seen_at <= reset_seconds
        )
        if not still_same_incident:
            memory.incident_signature = ()
            memory.incident_dir = None
        memory.anomaly_count = memory.anomaly_count + 1 if still_same_incident else 1
        memory.anomaly_signature = signature
        memory.anomaly_last_seen_at = now
    elif (
        memory.anomaly_last_seen_at == 0.0
        or now - memory.anomaly_last_seen_at > reset_seconds
    ):
        memory.anomaly_signature = ()
        memory.anomaly_count = 0
        memory.incident_signature = ()
        memory.incident_dir = None
    return signature


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_json_or_empty(path: Path) -> dict[str, Any]:
    for attempt in range(JSON_READ_RETRIES):
        try:
            return read_json(path)
        except (OSError, json.JSONDecodeError):
            if attempt + 1 < JSON_READ_RETRIES:
                time.sleep(0.02)
    return {}


def file_age(path: Path, now: float) -> float:
    try:
        return max(0.0, now - path.stat().st_mtime)
    except OSError:
        return float("inf")


def _empty_services() -> dict[str, list[int]]:
    return {name: [] for name in REQUIRED_SERVICES}


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        process_query_limited_information = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(
            process_query_limited_information,
            False,
            pid,
        )
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if not ctypes.windll.kernel32.GetExitCodeProcess(
                handle,
                ctypes.byref(exit_code),
            ):
                return False
            return exit_code.value == 259
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def discover_services(
    run_dir: Path | None,
) -> tuple[dict[str, list[int]], str | None]:
    """Read run-owned PIDs without WMI/CIM or command-line enumeration."""
    if run_dir is None:
        return _empty_services(), "run directory is unavailable"
    manifest_path = run_dir / "processes-started.json"
    manifest = read_json_or_empty(manifest_path).get("processes") or {}
    if not isinstance(manifest, dict):
        return _empty_services(), "process manifest has no process mapping"
    services = _empty_services()
    for public_name, manifest_name in REQUIRED_SERVICES.items():
        try:
            pid = int((manifest.get(manifest_name) or {}).get("pid") or 0)
        except (AttributeError, TypeError, ValueError):
            pid = 0
        if _pid_alive(pid):
            services[public_name].append(pid)
    return services, None


def _update_trackers(
    memory: WatchMemory,
    live_state: dict[str, Any],
    now: float,
) -> None:
    event_id = live_state.get("event_id")
    event_changed = event_id != memory.event_id
    if event_changed:
        memory.event_id = event_id
        memory.event_changed_at = now
    elif memory.event_changed_at == 0.0:
        memory.event_changed_at = now

    devices = live_state.get("devices") or {}
    current_devices = set(devices)
    for device, state in devices.items():
        active = tuple(sorted(
            action for action in (state.get("active_actions") or [])
            if action in ACTIONABLE_ACTIONS
        ))
        action_event_id = state.get("action_event_id", event_id)
        previous = memory.action_signatures.get(device)
        if previous is None or previous[0] != active or (
            active and previous[1] != action_event_id
        ):
            memory.action_signatures[device] = (
                active, action_event_id, now,
            )
    for device in set(memory.action_signatures) - current_devices:
        memory.action_signatures.pop(device, None)


def detect_anomalies(
    *,
    live_state: dict[str, Any],
    room_state: dict[str, Any],
    services: dict[str, list[int]],
    service_error: str | None,
    ages: dict[str, float],
    memory: WatchMemory,
    now: float,
    stale_seconds: float,
    action_timeout: float,
    no_progress_seconds: float,
    execution_state: dict[str, Any] | None = None,
    execution_timeout: float = 35.0,
) -> list[str]:
    _update_trackers(memory, live_state, now)
    anomalies: list[str] = []
    stage = room_state.get("stage")
    if stage != memory.room_stage:
        memory.room_stage = stage
        memory.room_stage_changed_at = now
    elif memory.room_stage_changed_at == 0.0:
        memory.room_stage_changed_at = now
    if service_error:
        anomalies.append(f"service discovery failed: {service_error}")
    for service, pids in services.items():
        if stage == "complete" and service == "room_manager":
            continue
        if not pids:
            anomalies.append(f"service stopped: {service}")
        elif len(pids) > 1:
            anomalies.append(
                f"duplicate service: {service} ({len(pids)} processes)"
            )
    for name in (
        "live_state",
        "room_state",
        "validation_state",
        "follower_metrics",
        "baseline_metrics",
    ):
        if name not in ages:
            continue
        if stage == "complete" and name == "room_state":
            continue
        if stage == "complete" and name.endswith("_metrics"):
            continue
        age = ages.get(name, float("inf"))
        if age > stale_seconds:
            anomalies.append(f"stale {name}: {age:.0f}s")

    if stage == "complete":
        return sorted(set(anomalies))
    if stage not in VALID_ROOM_STAGES:
        anomalies.append(f"unexpected room stage: {stage or 'missing'}")
    stage_timeout = ROOM_STAGE_TIMEOUTS.get(stage)
    if (
        stage_timeout is not None
        and now - memory.room_stage_changed_at > stage_timeout
    ):
        anomalies.append(
            f"room stage {stage} stuck "
            f"{now - memory.room_stage_changed_at:.0f}s"
        )

    for device, state in (live_state.get("devices") or {}).items():
        urgency = state.get("urgency")
        if urgency == "unavailable":
            anomalies.append(f"{device} capture unavailable")
            continue
        if urgency == "error":
            anomalies.append(f"{device} perception error")
            continue
        if stage != "monitoring":
            continue
        actions = state.get("actions") or {}
        critical = sorted(
            action
            for action in CRITICAL_ACTIONS
            if actions.get(action)
            and not (
                action == "system_settings"
                and actions.get("game_table") is True
            )
        )
        if critical:
            anomalies.append(f"{device} wrong page: {','.join(critical)}")
        if not actions.get("game_table") and not any(actions.values()):
            anomalies.append(f"{device} unrecognized page outside game table")
        active, _action_event_id, since = memory.action_signatures.get(
            device, ((), None, now),
        )
        if active and now - since > action_timeout:
            anomalies.append(
                f"{device} action stuck {now - since:.0f}s: {','.join(active)}"
            )

    if (
        stage == "monitoring"
        and memory.event_changed_at
        and now - memory.event_changed_at > no_progress_seconds
    ):
        anomalies.append(
            f"no game-state progress for {now - memory.event_changed_at:.0f}s"
        )
    execution = execution_state or {}
    execution_stage = str(execution.get("stage") or "")
    if stage == "monitoring" and execution_stage == "failed":
        reason = str(execution.get("failure_reason") or "unknown")
        anomalies.append(f"execution failed: {reason}")
    if stage == "monitoring" and execution_stage in PENDING_EXECUTION_STAGES:
        updated_at = execution.get("updated_at_epoch")
        if isinstance(updated_at, (int, float)):
            execution_age = max(0.0, now - float(updated_at))
            if execution_age > execution_timeout:
                action = str(execution.get("action") or "unknown")
                anomalies.append(
                    f"execution {execution_stage} stuck "
                    f"{execution_age:.0f}s: {action}"
                )
    return sorted(set(anomalies))


def _copy_if_present(source: Path, destination: Path) -> None:
    if source.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def _write_json_snapshot(destination: Path, payload: dict[str, Any]) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _recent_command_files(limit: int = INCIDENT_COMMAND_FILE_LIMIT) -> list[Path]:
    selected: list[tuple[int, str, str]] = []
    for folder in (COMMANDS, COMMANDS / "done"):
        try:
            names = os.listdir(folder)
        except OSError:
            continue
        for name in names:
            prefix, separator, remainder = name.partition("-")
            if (
                not separator
                or not prefix.isdigit()
                or not (
                    remainder.endswith(".cmd")
                    or remainder.endswith(".cmd.out")
                    or remainder.endswith(".cmd.err")
                )
            ):
                continue
            item = (int(prefix), name, str(folder / name))
            if len(selected) < limit:
                heapq.heappush(selected, item)
            elif item > selected[0]:
                heapq.heapreplace(selected, item)
    return [Path(item[2]) for item in sorted(selected)]


def _recent_log_files(
    run_dir: Path,
    limit: int = INCIDENT_LOG_FILE_LIMIT,
) -> list[Path]:
    by_name: dict[str, tuple[float, Path]] = {}
    for log_root in (run_dir, run_dir / "logs"):
        for log_path in log_root.glob("*.log"):
            try:
                modified = log_path.stat().st_mtime
            except (FileNotFoundError, OSError):
                continue
            current = by_name.get(log_path.name)
            if current is None or modified > current[0]:
                by_name[log_path.name] = (modified, log_path)
    recent = sorted(by_name.values(), reverse=True)[:limit]
    return [path for _modified, path in reversed(recent)]


def save_incident(
    *,
    live_state: dict[str, Any],
    anomalies: list[str],
    payload: dict[str, Any],
    evidence_paths: dict[str, Path] | None = None,
    state_snapshots: dict[str, dict[str, Any]] | None = None,
    run_dir: Path | None = None,
) -> Path:
    target = INCIDENTS / time.strftime("%Y%m%d-%H%M%S")
    target.mkdir(parents=True, exist_ok=True)
    for device, state in (live_state.get("devices") or {}).items():
        frame = Path(str(state.get("frame") or ""))
        if frame.is_file():
            shutil.copy2(frame, target / f"{device}.png")
    snapshot_sources = {
        "live_state.json": LIVE_STATE,
        "room_manager.json": ROOM_STATE,
        "validation.json": VALIDATION_STATE,
    }
    snapshots = state_snapshots or {}
    for name, source in snapshot_sources.items():
        if name in snapshots:
            _write_json_snapshot(target / name, snapshots[name])
        else:
            _copy_if_present(source, target / name)
    for name, path in (evidence_paths or {}).items():
        if name in snapshots:
            _write_json_snapshot(target / name, snapshots[name])
        else:
            _copy_if_present(path, target / name)
    command_files = _recent_command_files()
    for path in command_files:
        _copy_if_present(
            path,
            target / "commands" / path.parent.name / path.name,
        )
    log_files: list[Path] = []
    if run_dir is not None and run_dir.exists():
        log_files = _recent_log_files(run_dir)
        for log_path in log_files:
            _copy_if_present(log_path, target / "logs" / log_path.name)
    incident = {
        "schema": "mayou.watchdog-incident.v1",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "anomalies": anomalies,
        "watchdog": payload,
        "evidence": {
            "state_snapshot_names": sorted(snapshots),
            "command_files_copied": len(command_files),
            "command_file_limit": INCIDENT_COMMAND_FILE_LIMIT,
            "log_files_copied": len(log_files),
            "log_file_limit": INCIDENT_LOG_FILE_LIMIT,
        },
    }
    (target / "incident.json").write_text(
        json.dumps(incident, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return target


def atomic_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for attempt in range(20):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05 * (attempt + 1))


def run_watchdog(args: argparse.Namespace) -> int:
    follower_metrics = Path(args.follower_metrics)
    baseline_metrics = Path(args.baseline_metrics)
    execution_state_path = Path(args.execution_state)
    run_dir = Path(args.run_dir) if args.run_dir else None
    if not follower_metrics.is_absolute():
        follower_metrics = ROOT / follower_metrics
    if not baseline_metrics.is_absolute():
        baseline_metrics = ROOT / baseline_metrics
    if not execution_state_path.is_absolute():
        execution_state_path = ROOT / execution_state_path
    if run_dir is not None and not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    memory = WatchMemory(event_changed_at=time.time())
    started = time.time()
    last_report: tuple[str, tuple[str, ...]] | None = None
    while time.time() - started < args.seconds:
        now = time.time()
        live_state = read_json_or_empty(LIVE_STATE)
        room_state = read_json_or_empty(ROOM_STATE)
        validation_state = read_json_or_empty(VALIDATION_STATE)
        follower_state = read_json_or_empty(follower_metrics)
        baseline_state = read_json_or_empty(baseline_metrics)
        execution_state = read_json_or_empty(execution_state_path)
        discovery_dir = run_dir
        if discovery_dir is None and room_state.get("run_dir"):
            discovery_dir = Path(str(room_state["run_dir"]))
            if not discovery_dir.is_absolute():
                discovery_dir = ROOT / discovery_dir
        services, service_error = discover_services(discovery_dir)
        ages = {
            "live_state": file_age(LIVE_STATE, now),
            "room_state": file_age(ROOM_STATE, now),
            "validation_state": file_age(VALIDATION_STATE, now),
            "follower_metrics": file_age(follower_metrics, now),
            "baseline_metrics": file_age(baseline_metrics, now),
            "execution_state": file_age(execution_state_path, now),
        }
        anomalies = detect_anomalies(
            live_state=live_state,
            room_state=room_state,
            services=services,
            service_error=service_error,
            ages=ages,
            memory=memory,
            now=now,
            stale_seconds=args.stale_seconds,
            action_timeout=args.action_timeout,
            no_progress_seconds=args.no_progress_seconds,
            execution_state=execution_state,
            execution_timeout=args.execution_timeout,
        )
        signature = update_anomaly_memory(
            memory,
            anomalies,
            now=now,
            reset_seconds=args.anomaly_reset_seconds,
        )

        stage = room_state.get("stage")
        if stage == "complete" and not anomalies:
            status = "complete"
        elif anomalies and memory.anomaly_count >= args.repeat_count:
            status = "needs_ai"
        elif anomalies:
            status = "warning"
        else:
            status = "healthy"
        payload = {
            "schema": "mayou.long-run-watchdog.v1",
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "status": status,
            "room_code": room_state.get("room_code"),
            "room_stage": stage,
            "event_id": live_state.get("event_id"),
            "ages_seconds": {
                key: None if value == float("inf") else round(value, 1)
                for key, value in ages.items()
            },
            "services": services,
            "anomaly_repeat_count": memory.anomaly_count if anomalies else 0,
            "anomalies": anomalies,
            "incident_dir": memory.incident_dir if status == "needs_ai" else None,
            "execution": {
                key: execution_state.get(key)
                for key in (
                    "stage",
                    "action",
                    "code",
                    "controller_event_id",
                    "state_revision",
                    "ledger_round_id",
                )
                if execution_state.get(key) is not None
            },
        }
        if status == "needs_ai" and signature != memory.incident_signature:
            payload["incident_capture_pending"] = True
            atomic_write(WATCHDOG_STATE, payload)
            incident_started = time.monotonic()
            incident_dir = save_incident(
                live_state=live_state,
                anomalies=anomalies,
                payload=payload,
                evidence_paths={
                    "follower-metrics.json": follower_metrics,
                    "baseline-player-metrics.json": baseline_metrics,
                    "execution-state.json": execution_state_path,
                },
                state_snapshots={
                    "live_state.json": live_state,
                    "room_manager.json": room_state,
                    "validation.json": validation_state,
                    "follower-metrics.json": follower_state,
                    "baseline-player-metrics.json": baseline_state,
                    "execution-state.json": execution_state,
                },
                run_dir=run_dir,
            )
            memory.incident_dir = str(incident_dir)
            payload["incident_dir"] = memory.incident_dir
            payload["incident_capture_pending"] = False
            payload["incident_capture_seconds"] = round(
                time.monotonic() - incident_started,
                3,
            )
            memory.incident_signature = signature
        atomic_write(WATCHDOG_STATE, payload)
        report = (status, signature)
        if report != last_report:
            print(
                f"{time.strftime('%H:%M:%S')} {status} "
                f"{' | '.join(anomalies) if anomalies else 'all checks passed'}",
                flush=True,
            )
            last_report = report
        if status == "complete" and args.stop_on_complete:
            return 0
        time.sleep(args.poll)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=43200.0)
    parser.add_argument("--poll", type=float, default=10.0)
    parser.add_argument("--stale-seconds", type=float, default=35.0)
    parser.add_argument("--action-timeout", type=float, default=35.0)
    parser.add_argument("--no-progress-seconds", type=float, default=120.0)
    parser.add_argument("--execution-timeout", type=float, default=35.0)
    parser.add_argument("--repeat-count", type=int, default=3)
    parser.add_argument("--anomaly-reset-seconds", type=float, default=600.0)
    parser.add_argument("--stop-on-complete", action="store_true")
    parser.add_argument(
        "--follower-metrics",
        default="runtime/validation/follower-metrics.json",
    )
    parser.add_argument(
        "--baseline-metrics",
        default="runtime/baseline-player-metrics.json",
    )
    parser.add_argument(
        "--execution-state",
        default="runtime/validation/execution-state.json",
    )
    parser.add_argument("--run-dir")
    args = parser.parse_args()
    if min(
        args.seconds,
        args.poll,
        args.stale_seconds,
        args.action_timeout,
        args.no_progress_seconds,
        args.execution_timeout,
        args.repeat_count,
        args.anomaly_reset_seconds,
    ) <= 0:
        parser.error("watchdog timing and repeat values must be positive")
    return run_watchdog(args)


if __name__ == "__main__":
    raise SystemExit(main())
