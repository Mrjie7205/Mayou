"""Local five-second safety supervisor for a manual validation batch."""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime
import heapq
from itertools import chain
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time
from typing import Any
from uuid import uuid4

from src.runtime_identity import DEVICE_ACCOUNTS
from src.state.operation_mode import read_operation_mode, set_operation_mode
from tools.adb.process_flags import NO_WINDOW


ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "runtime"
LIVE_STATE = RUNTIME / "live_state.json"
VALIDATION_STATE = RUNTIME / "validation" / "live.json"
ROOM_STATE = RUNTIME / "room_manager.json"
WATCHDOG_STATE = RUNTIME / "long_run_watchdog.json"
WATCH_STATE = RUNTIME / "manual-batch-watch.json"
OPERATION_MODE = RUNTIME / "operation-mode.json"
COMMANDS = RUNTIME / "commands"
DEVICE_NAMES = tuple(DEVICE_ACCOUNTS)
BASELINE_ACTION_DEVICES = ("V1-4", "V1-6", "V1-7")
PENDING_EXECUTION_STAGES = {"queued", "visual_confirmed"}
ACTION_SERVICES = {"room_manager", "panel_follower", "auto_player", "watchdog"}
ATOMIC_WRITE_RETRIES = 20
JSON_READ_RETRIES = 3
DEFAULT_ACTION_LEASE_SECONDS = 15.0
DEFAULT_RECOVERY_GRACE_SECONDS = 20.0
ROOM_TRANSITION_GRACE_SECONDS = 90.0
ROOM_EVIDENCE_GRACE_SECONDS = 15.0
SERVICE_PATTERNS = {
    "controller": ("tools\\adb\\controller.py", "tools.adb.controller"),
    "validation_bridge": (
        "tools\\run_validation_bridge.py",
        "tools.run_validation_bridge",
    ),
    "panel_follower": (
        "tools\\adb\\panel_follower.py",
        "tools.adb.panel_follower",
    ),
    "auto_player": (
        "tools\\adb\\auto_player.py",
        "tools.adb.auto_player",
    ),
    "room_manager": (
        "tools\\adb\\room_manager.py",
        "tools.adb.room_manager",
    ),
    "watchdog": (
        "tools\\adb\\long_run_watchdog.py",
        "tools.adb.long_run_watchdog",
    ),
    "frontend": ("-m src.main",),
}
WATCHDOG_SERVICE_NAMES = {
    "baseline_player": "auto_player",
    "controller": "controller",
    "frontend": "frontend",
    "panel_follower": "panel_follower",
    "room_manager": "room_manager",
    "validation_bridge": "validation_bridge",
}


def read_json(path: Path) -> dict[str, Any]:
    for attempt in range(JSON_READ_RETRIES):
        try:
            return json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError, TypeError):
            if attempt + 1 < JSON_READ_RETRIES:
                time.sleep(0.02)
    return {}


def atomic_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.{uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(ATOMIC_WRITE_RETRIES):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt + 1 >= ATOMIC_WRITE_RETRIES:
                    raise
                time.sleep(min(0.02 * (attempt + 1), 0.20))
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


class SupervisorAlreadyRunning(RuntimeError):
    pass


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
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def acquire_supervisor_lock(run_dir: Path) -> Path:
    lock_path = run_dir / "batch-supervisor.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    for _attempt in range(2):
        try:
            descriptor = os.open(
                lock_path,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            )
        except FileExistsError:
            owner = read_json(lock_path)
            if _pid_alive(int(owner.get("pid") or 0)):
                raise SupervisorAlreadyRunning(
                    f"supervisor already owns {lock_path}",
                )
            try:
                lock_path.unlink()
            except OSError as exc:
                raise SupervisorAlreadyRunning(
                    f"cannot clear stale supervisor lock {lock_path}",
                ) from exc
            continue
        payload = {
            "schema": "mayou.manual-batch-supervisor-lock.v1",
            "pid": os.getpid(),
            "created_at_epoch": time.time(),
            "run_dir": str(run_dir.resolve()),
        }
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        return lock_path
    raise SupervisorAlreadyRunning(f"failed to acquire {lock_path}")


def release_supervisor_lock(lock_path: Path) -> None:
    owner = read_json(lock_path)
    if int(owner.get("pid") or 0) != os.getpid():
        return
    try:
        lock_path.unlink()
    except OSError:
        pass


def refresh_supervisor_lease(
    lease_path: Path,
    run_dir: Path,
    *,
    max_age_seconds: float,
) -> None:
    now = time.time()
    atomic_write(lease_path, {
        "schema": "mayou.manual-batch-action-lease.v1",
        "pid": os.getpid(),
        "run_dir": str(run_dir.resolve()),
        "updated_at_epoch": now,
        "expires_at_epoch": now + max_age_seconds,
    })


def file_age(path: Path, now: float) -> float:
    try:
        return max(0.0, now - path.stat().st_mtime)
    except OSError:
        return float("inf")


def manifest_services(run_dir: Path) -> dict[str, list[int]]:
    """Recover known service PIDs when live command-line discovery is down."""
    payload = read_json(run_dir / "processes-started.json")
    manifest = payload.get("processes") or {}
    services = {name: [] for name in SERVICE_PATTERNS}
    for name in services:
        try:
            pid = int((manifest.get(name) or {}).get("pid") or 0)
        except (TypeError, ValueError):
            pid = 0
        if pid > 0:
            services[name].append(pid)
    return services


def runtime_services(
    run_dir: Path,
) -> tuple[dict[str, list[int]], list[dict[str, Any]]]:
    """Read the run-owned PID manifest without invoking WMI or CIM.

    Runtime supervision deliberately relies on the launch contract plus a
    bounded PID liveness probe. Command-line enumeration is reserved for
    offline diagnostics because it has repeatedly stalled the safety loop on
    Windows.
    """
    payload = read_json(run_dir / "processes-started.json")
    manifest = payload.get("processes") or {}
    services = {name: [] for name in SERVICE_PATTERNS}
    rows: list[dict[str, Any]] = []
    for name in services:
        entry = manifest.get(name) or {}
        try:
            pid = int(entry.get("pid") or 0)
        except (TypeError, ValueError):
            pid = 0
        alive = bool(pid > 0 and _pid_alive(pid))
        if alive:
            services[name].append(pid)
        rows.append({
            "service": name,
            "ProcessId": pid,
            "CommandLine": str(entry.get("command") or ""),
            "alive": alive,
            "source": "processes-started.json",
        })
    return services, rows


def capture_contract_issues(live_state: dict[str, Any]) -> list[str]:
    capture = live_state.get("capture") or {}
    issues = []
    if capture.get("backend") != "persistent_h264_pyav":
        issues.append("capture backend is not persistent_h264_pyav")
    if capture.get("equal_conditions") is not True:
        issues.append("capture equal_conditions is not true")
    if capture.get("all_available") is not True:
        issues.append("capture all_available is not true")
    devices = capture.get("devices") or {}
    for device in DEVICE_NAMES:
        health = devices.get(device) or {}
        if health.get("available") is not True:
            issues.append(f"{device} capture unavailable")
        if health.get("stale") is True:
            issues.append(f"{device} capture stale")
        if health.get("thread_alive") is not True:
            issues.append(f"{device} capture worker stopped")
        if health.get("fallback_active") is True:
            issues.append(f"{device} capture fallback active")
    return issues


def suppress_room_transition_transients(
    issues: list[str],
    *,
    room_stage: str,
    stage_age: float,
) -> tuple[list[str], list[str]]:
    """Bound expected blank pages and encoder reconnects between rooms."""
    if (
        room_stage not in {"cleanup", "restarting"}
        or stage_age > ROOM_TRANSITION_GRACE_SECONDS
    ):
        return issues, []
    transient = []
    retained = []
    for issue in issues:
        if (
            issue == "capture all_available is not true"
            or re.fullmatch(r"V1-\d+ capture (?:unavailable|stale)", issue)
            or re.fullmatch(
                r"V1-\d+ unrecognized page outside game table",
                issue,
            )
            or re.fullmatch(r"V1-\d+ wrong page: lobby", issue)
        ):
            transient.append(issue)
        else:
            retained.append(issue)
    return retained, transient


def recoverable_runtime_issues(issues: list[str]) -> bool:
    """Identify faults that can heal while actions remain fail-closed.

    Only capture transport and durable execution-lifecycle lag qualify.  The
    controller, bridge and follower stay alive during this short hold; game
    commands remain frozen.  Invariants, wrong pages, stopped services and
    action-window stalls still freeze and archive immediately.
    """
    if not issues:
        return False
    patterns = (
        re.compile(r"capture all_available is not true"),
        re.compile(r"V1-\d+ capture (?:unavailable|stale|worker stopped)"),
        re.compile(r"execution (?:queued|visual_confirmed) pending \d+s"),
        re.compile(
            r"execution (?:queued|visual_confirmed) stuck \d+s: .+",
        ),
    )
    return all(any(pattern.fullmatch(issue) for pattern in patterns)
               for issue in issues)


def _command_tokens(command: object) -> list[str]:
    try:
        return [token.strip('"') for token in shlex.split(str(command), posix=False)]
    except ValueError:
        return []


def _option_values(tokens: list[str], option: str) -> list[str]:
    try:
        start = tokens.index(option) + 1
    except ValueError:
        return []
    values = []
    for token in tokens[start:]:
        if token.startswith("--"):
            break
        values.append(token)
    return values


def live_batch_process_contract_issues(
    manifest: dict[str, Any],
    *,
    target_rooms: int,
) -> list[str]:
    """Validate action ownership before a supervisor can unfreeze a live batch."""
    processes = manifest.get("processes") or {}
    if not isinstance(processes, dict):
        return ["process manifest has no process mapping"]

    issues = []
    auto_tokens = _command_tokens(
        (processes.get("auto_player") or {}).get("command"),
    )
    if "--allow-discard" not in auto_tokens:
        issues.append("auto_player live batch is missing --allow-discard")
    auto_devices = _option_values(auto_tokens, "--devices")
    if set(auto_devices) != set(BASELINE_ACTION_DEVICES):
        issues.append(
            "auto_player devices must be exactly "
            + " ".join(BASELINE_ACTION_DEVICES),
        )

    follower_tokens = _command_tokens(
        (processes.get("panel_follower") or {}).get("command"),
    )
    if _option_values(follower_tokens, "--target") != ["V1-5"]:
        issues.append("panel_follower target must be V1-5")
    if not _option_values(follower_tokens, "--peer-trace"):
        issues.append("panel_follower live batch is missing --peer-trace")

    bridge_tokens = _command_tokens(
        (processes.get("validation_bridge") or {}).get("command"),
    )
    if _option_values(bridge_tokens, "--target") != ["V1-5"]:
        issues.append("validation_bridge target must be V1-5")
    bridge_receipts = _option_values(
        bridge_tokens, "--execution-receipts-dir",
    )
    follower_receipts = _option_values(follower_tokens, "--receipts-dir")
    if not bridge_receipts or not follower_receipts:
        issues.append(
            "validation_bridge and panel_follower require explicit "
            "execution receipt paths",
        )
    elif bridge_receipts != follower_receipts:
        issues.append(
            "validation_bridge execution receipts must match panel_follower",
        )
    bridge_execution = _option_values(bridge_tokens, "--execution-state")
    follower_execution = _option_values(follower_tokens, "--execution-state")
    if not bridge_execution or not follower_execution:
        issues.append(
            "validation_bridge and panel_follower require explicit "
            "execution state paths",
        )
    elif bridge_execution != follower_execution:
        issues.append(
            "validation_bridge execution state must match panel_follower",
        )

    room_tokens = _command_tokens(
        (processes.get("room_manager") or {}).get("command"),
    )
    if "--formal-evidence" not in room_tokens:
        issues.append("room_manager live batch is missing --formal-evidence")
    if _option_values(room_tokens, "--max-rooms") != [str(target_rooms)]:
        issues.append(
            f"room_manager --max-rooms must equal {target_rooms}",
        )
    return issues


def startup_readiness_issues(
    run_dir: Path,
    *,
    target_rooms: int,
    now: float,
    max_state_age: float,
    require_healthy_watchdog: bool = True,
) -> list[str]:
    """Gate action ownership until the replacement process set is coherent."""
    manifest_path = run_dir / "processes-started.json"
    manifest = read_json(manifest_path)
    issues = live_batch_process_contract_issues(
        manifest,
        target_rooms=target_rooms,
    )
    services, _rows = runtime_services(run_dir)
    for service, pids in services.items():
        if not pids:
            issues.append(f"startup service not ready: {service}")

    for label, path in (
        ("live_state", LIVE_STATE),
        ("validation", VALIDATION_STATE),
        ("room_manager", ROOM_STATE),
        ("watchdog", WATCHDOG_STATE),
    ):
        if file_age(path, now) > max_state_age:
            issues.append(f"startup state not fresh: {label}")

    live_state = read_json(LIVE_STATE)
    issues.extend(
        f"startup {issue}" for issue in capture_contract_issues(live_state)
    )
    watchdog = read_json(WATCHDOG_STATE)
    if require_healthy_watchdog and watchdog.get("status") != "healthy":
        issues.append(
            "startup watchdog is not healthy: "
            + str(watchdog.get("status") or "missing"),
        )
    try:
        if WATCHDOG_STATE.stat().st_mtime < manifest_path.stat().st_mtime:
            issues.append("startup watchdog predates process manifest")
    except OSError:
        issues.append("startup generation timestamps unavailable")
    return sorted(set(issues))


def wait_for_startup_readiness(
    args: argparse.Namespace,
    lease_path: Path,
) -> None:
    run_dir = args.run_dir.resolve()
    deadline = time.time() + float(args.startup_grace)
    last_issues: list[str] = []
    while True:
        refresh_supervisor_lease(
            lease_path,
            run_dir,
            max_age_seconds=float(
                getattr(
                    args,
                    "action_lease_seconds",
                    DEFAULT_ACTION_LEASE_SECONDS,
                )
            ),
        )
        now = time.time()
        last_issues = startup_readiness_issues(
            run_dir,
            target_rooms=args.target_rooms,
            now=now,
            max_state_age=max(15.0, float(args.poll) * 3.0),
            require_healthy_watchdog=False,
        )
        if not last_issues:
            return
        if now >= deadline:
            raise RuntimeError(
                "startup readiness barrier timed out: "
                + "; ".join(last_issues),
            )
        time.sleep(min(max(float(args.poll), 0.1), 1.0))


def execution_state_is_stale_for_current_round(
    execution: dict[str, Any],
    validation: dict[str, Any],
) -> bool:
    """Identify a pending receipt that belongs to an already-ended round.

    Recovery is allowed to retire that record only when both identities are
    explicit and different. A missing identity remains fail-closed.
    """
    execution_round = execution.get("ledger_round_id")
    validation_round = (validation.get("ledger") or {}).get("round_id")
    bridge = validation.get("bridge") or {}
    input_state = validation.get("input") or {}
    current_epoch = bridge.get("controller_epoch") or input_state.get(
        "controller_epoch",
    )
    current_action_event = (
        bridge.get("target_action_event_id")
        if bridge.get("target_action_event_id") is not None
        else input_state.get("target_action_event_id")
    )
    prior_action_event = execution.get("controller_action_event_id")
    return bool(
        execution.get("stage") in PENDING_EXECUTION_STAGES
        and isinstance(execution_round, str)
        and bool(execution_round)
        and isinstance(validation_round, str)
        and bool(validation_round)
        and execution_round != validation_round
        and isinstance(current_epoch, str)
        and current_epoch == execution.get("controller_epoch")
        and isinstance(current_action_event, int)
        and isinstance(prior_action_event, int)
        and current_action_event > prior_action_event
    )


def retire_stale_execution_state(
    path: Path,
    execution: dict[str, Any],
    validation: dict[str, Any],
    *,
    now: float,
) -> dict[str, Any]:
    """Archive one stale pending record and publish a neutral execution state."""
    if not execution_state_is_stale_for_current_round(execution, validation):
        return execution
    archive = path.with_name(
        "execution-state-stale-"
        + datetime.fromtimestamp(now).strftime("%Y%m%d-%H%M%S")
        + ".json"
    )
    atomic_write(archive, {
        **execution,
        "retired_at_epoch": now,
        "retirement_reason": "ledger round advanced during frozen recovery",
        "current_ledger_round_id": (
            (validation.get("ledger") or {}).get("round_id")
        ),
        "current_controller_action_event_id": (
            (validation.get("bridge") or {}).get("target_action_event_id")
            if (validation.get("bridge") or {}).get(
                "target_action_event_id",
            ) is not None
            else (validation.get("input") or {}).get(
                "target_action_event_id",
            )
        ),
    })
    neutral = {
        "schema": "mayou.execution-state.v1",
        "target_device": execution.get("target_device"),
        "stage": "idle",
        "updated_at_epoch": now,
        "completion_basis": "stale_round_retired",
        "prior_ledger_round_id": execution.get("ledger_round_id"),
    }
    atomic_write(path, neutral)
    return neutral


def critical_issues(
    *,
    live_state: dict[str, Any],
    validation: dict[str, Any],
    execution: dict[str, Any],
    now: float,
    execution_timeout: float,
) -> list[str]:
    issues = capture_contract_issues(live_state)
    for device, state in (live_state.get("devices") or {}).items():
        if (state.get("actions") or {}).get("room_released"):
            issues.append(f"{device} room released")
    invariants = (validation.get("ledger") or {}).get("invariants") or {}
    if invariants.get("conservation_ok") is False:
        issues.append("round ledger conservation failed")
    stage = str(execution.get("stage") or "")
    if stage == "failed":
        issues.append(
            "execution failed: "
            + str(execution.get("failure_reason") or "unknown"),
        )
    if stage in PENDING_EXECUTION_STAGES:
        updated = execution.get("updated_at_epoch")
        if isinstance(updated, (int, float)):
            age = max(0.0, now - float(updated))
            if age > execution_timeout:
                issues.append(f"execution {stage} pending {age:.0f}s")
    return sorted(set(issues))


def corroborated_watchdog_anomalies(
    anomalies: list[str],
    services: dict[str, list[int]],
    *,
    live_state: dict[str, Any] | None = None,
    execution: dict[str, Any] | None = None,
    state_ages: dict[str, float] | None = None,
    now: float | None = None,
    execution_timeout: float = 35.0,
    stale_seconds: float = 35.0,
) -> list[str]:
    """Drop stale watchdog claims contradicted by fresher local evidence."""
    pending = execution or {}
    pending_stage = str(pending.get("stage") or "")
    pending_device = str(pending.get("target_device") or "")
    pending_action = str(pending.get("action") or "")
    pending_updated = pending.get("updated_at_epoch")
    pending_age = None
    if (
        pending_stage in PENDING_EXECUTION_STAGES
        and isinstance(pending_updated, (int, float))
        and now is not None
    ):
        pending_age = max(0.0, now - float(pending_updated))

    corroborated = []
    for anomaly in anomalies:
        prefix = "service stopped: "
        if not anomaly.startswith(prefix):
            wrong_page_match = re.fullmatch(
                r"(V1-\d+) wrong page: ([a-z_,]+)",
                anomaly,
            )
            if wrong_page_match and live_state is not None:
                current_device = (
                    (live_state.get("devices") or {}).get(
                        wrong_page_match.group(1),
                        {},
                    )
                )
                current_flags = current_device.get("actions") or {}
                claimed = set(wrong_page_match.group(2).split(","))
                still_present = {
                    action
                    for action in claimed
                    if current_flags.get(action)
                    and not (
                        action == "system_settings"
                        and current_flags.get("game_table") is True
                    )
                }
                if not still_present:
                    continue
            execution_match = re.fullmatch(
                r"execution ([a-z_]+) stuck \d+s: ([a-z_]+)",
                anomaly,
            )
            if execution_match:
                same_live_execution = (
                    pending_stage == execution_match.group(1)
                    and pending_action == execution_match.group(2)
                    and pending_age is not None
                    and pending_age > execution_timeout
                )
                if same_live_execution:
                    corroborated.append(anomaly)
                continue
            stale_match = re.fullmatch(
                r"stale ([a-z_]+): \d+s",
                anomaly,
            )
            if stale_match and state_ages is not None:
                current_age = state_ages.get(stale_match.group(1))
                if current_age is not None and current_age > stale_seconds:
                    corroborated.append(anomaly)
                continue
            match = re.fullmatch(
                r"(V1-\d+) action stuck \d+s: ([a-z_,]+)",
                anomaly,
            )
            active_actions = set(match.group(2).split(",")) if match else set()
            current_device = (
                ((live_state or {}).get("devices") or {}).get(match.group(1), {})
                if match
                else {}
            )
            current_actions = set(current_device.get("active_actions") or [])
            if not current_actions:
                current_actions = {
                    action
                    for action, active in (current_device.get("actions") or {}).items()
                    if active
                }
            action_still_present = (
                live_state is None
                or match is None
                or active_actions.issubset(current_actions)
            )
            if not action_still_present:
                continue
            fresh_pending_discard = (
                match is not None
                and match.group(1) == pending_device
                and pending_action == "discard"
                and "discard_guide" in active_actions
                and pending_age is not None
                and pending_age <= execution_timeout
            )
            if fresh_pending_discard:
                continue
            corroborated.append(anomaly)
            continue
        watchdog_name = anomaly[len(prefix):].strip()
        local_name = WATCHDOG_SERVICE_NAMES.get(watchdog_name)
        if local_name is None or not services.get(local_name):
            corroborated.append(anomaly)
    return corroborated


def formal_room_contract_issues(
    room_state: dict[str, Any],
    *,
    target_rooms: int,
    run_dir: Path,
) -> list[str]:
    if int(room_state.get("max_rooms") or 0) != int(target_rooms):
        return []
    issues = []
    if room_state.get("formal_evidence") is not True:
        issues.append("formal room evidence gate disabled")
    configured_run = room_state.get("run_dir")
    try:
        same_run = bool(
            configured_run
            and Path(str(configured_run)).resolve() == run_dir.resolve()
        )
    except OSError:
        same_run = False
    if not same_run:
        issues.append("room manager run_dir does not match supervisor")
    return issues


def _copy_file(source: Path, destination: Path) -> None:
    if not source.is_file():
        return
    try:
        if source.resolve() == destination.resolve():
            return
    except OSError:
        pass
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _copy_tree(source: Path, destination: Path) -> None:
    if source.is_dir():
        shutil.copytree(source, destination, dirs_exist_ok=True)


def _recent_named_files(paths: Any, *, limit: int) -> list[Path]:
    recent = heapq.nlargest(limit, paths, key=lambda path: path.name)
    return sorted(recent, key=lambda path: path.name)


def _pending_command_files(*, limit: int = 32) -> list[Path]:
    return _recent_named_files(COMMANDS.glob("*.cmd"), limit=limit)


def archive_evidence(
    *,
    run_dir: Path,
    name: str,
    reason: str,
    live_state: dict[str, Any],
    services: dict[str, list[int]],
) -> Path:
    target = run_dir / "incidents" / name
    target.mkdir(parents=True, exist_ok=True)
    snapshots = {
        "live-state.json": LIVE_STATE,
        "validation-live.json": VALIDATION_STATE,
        "room-manager.json": ROOM_STATE,
        "watchdog.json": WATCHDOG_STATE,
        "operation-mode.json": OPERATION_MODE,
        "execution-state.json": run_dir / "execution-state.json",
        "follower-metrics.json": run_dir / "follower-metrics.json",
        "baseline-player-metrics.json": run_dir / "baseline-player-metrics.json",
        "execution-trace.ndjson": run_dir / "execution-trace.ndjson",
        "baseline-execution-trace.ndjson": (
            run_dir / "baseline-execution-trace.ndjson"
        ),
        "run-config.json": run_dir / "run-config.json",
        "source-manifest.json": run_dir / "source-manifest.json",
        "processes-started.json": run_dir / "processes-started.json",
    }
    for name_, source in snapshots.items():
        _copy_file(source, target / name_)
    for device, state in (live_state.get("devices") or {}).items():
        frame = Path(str(state.get("frame") or ""))
        _copy_file(frame, target / "screens" / f"{device}.png")
    for command in _pending_command_files(limit=32):
        _copy_file(command, target / "commands" / command.name)
    for log in _recent_named_files(
        chain(run_dir.glob("*.log"), (run_dir / "logs").glob("*.log")),
        limit=32,
    ):
        _copy_file(log, target / "logs" / log.name)
    _copy_tree(run_dir / "ledger", target / "ledger")
    _copy_tree(run_dir / "execution-receipts", target / "execution-receipts")
    atomic_write(target / "incident.json", {
        "schema": "mayou.manual-batch-incident.v1",
        "created_at": datetime.now().astimezone().isoformat(),
        "reason": reason,
        "services": services,
    })
    return target


def archive_room_evidence(
    *,
    run_dir: Path,
    room_code: str,
    suffix: str,
    live_state: dict[str, Any],
    room_state: dict[str, Any],
) -> Path:
    target = run_dir / "room-evidence" / f"{room_code}-{suffix}"
    manifest_path = target / "verification-manifest.json"
    if suffix in {"start", "final"} and not room_verification_issues(
        read_json(manifest_path),
        room_code=room_code,
    ):
        return target
    target.mkdir(parents=True, exist_ok=True)
    for name, source in (
        ("live-state.json", LIVE_STATE),
        ("validation-live.json", VALIDATION_STATE),
        ("room-manager.json", ROOM_STATE),
        ("run-config.json", run_dir / "run-config.json"),
        ("source-manifest.json", run_dir / "source-manifest.json"),
        ("processes-started.json", run_dir / "processes-started.json"),
    ):
        _copy_file(source, target / name)
    verified_devices = []
    for device, state in (live_state.get("devices") or {}).items():
        frame = Path(str(state.get("frame") or ""))
        _copy_file(frame, target / "screens" / f"{device}.png")
        actions = state.get("actions") or {}
        if any(actions.get(label) for label in (
            "pregame_room", "dealing", "round_reveal_confirm", "game_table",
            "baojing_confirm",
        )):
            verified_devices.append(device)
    if suffix == "final":
        final_detected = set(room_state.get("final_detected_devices") or [])
        final_verified = []
        for device, frame_name in (room_state.get("final_frame_paths") or {}).items():
            destination = target / "final-screens" / f"{device}.png"
            _copy_file(Path(frame_name), destination)
            if device in final_detected and destination.is_file():
                final_verified.append(device)
        verified_devices = final_verified
        archived_dir = target / "final-screens"
    else:
        archived_dir = target / "screens"
    atomic_write(manifest_path, {
        "schema": "mayou.manual-room-verification.v1",
        "created_at": datetime.now().astimezone().isoformat(),
        "room_code": room_code,
        "phase": suffix,
        "account_mapping": DEVICE_ACCOUNTS,
        "verified_devices": sorted(verified_devices),
        "four_views_archived": {
            path.stem for path in archived_dir.glob("*.png")
        } == set(DEVICE_NAMES),
    })
    return target


def room_verification_issues(
    manifest: dict[str, Any],
    *,
    room_code: str,
) -> list[str]:
    issues = []
    if str(manifest.get("room_code") or "") != str(room_code):
        issues.append("room code mismatch")
    if manifest.get("account_mapping") != DEVICE_ACCOUNTS:
        issues.append("account mapping mismatch")
    verified = set(manifest.get("verified_devices") or [])
    if verified != set(DEVICE_NAMES):
        issues.append(
            f"verified devices incomplete ({len(verified)}/{len(DEVICE_NAMES)})",
        )
    if manifest.get("four_views_archived") is not True:
        issues.append("four views not archived")
    return issues


def stop_action_services(services: dict[str, list[int]]) -> list[int]:
    stopped = []
    for name in ACTION_SERVICES:
        for pid in services.get(name, []):
            if not _pid_alive(pid):
                continue
            try:
                result = subprocess.run(
                    ["taskkill", "/PID", str(pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5.0,
                    creationflags=NO_WINDOW,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                result = None
            if result is not None and result.returncode == 0:
                stopped.append(pid)
                continue
            if os.name == "nt":
                process_terminate = 0x0001
                handle = ctypes.windll.kernel32.OpenProcess(
                    process_terminate,
                    False,
                    pid,
                )
                if handle:
                    try:
                        if ctypes.windll.kernel32.TerminateProcess(handle, 1):
                            stopped.append(pid)
                    finally:
                        ctypes.windll.kernel32.CloseHandle(handle)
    return stopped


def watch_payload(
    *,
    status: str,
    run_dir: Path,
    room_state: dict[str, Any],
    reason: str,
    services: dict[str, list[int]],
    supervisor_status: str,
    incident_dir: Path | None = None,
) -> dict[str, Any]:
    operation = read_operation_mode()
    return {
        "schema": "mayou.manual-batch-watch.v1",
        "updated_at": datetime.now().astimezone().isoformat(),
        "status": status,
        "actions_frozen": operation["actions_frozen"],
        "active_run": str(run_dir.resolve()),
        "active_room": room_state.get("room_code"),
        "room_stage": room_state.get("stage"),
        "completed_rooms": int(room_state.get("completed_rooms") or 0),
        "reason": reason,
        "next_gate": (
            "manual acceptance after ten rooms"
            if status == "running"
            else "human review required before any new room"
        ),
        "heartbeat_interval_minutes": 3,
        "local_supervisor_poll_seconds": 5,
        "health": {
            "supervisor": supervisor_status,
            "capture_equal": (
                read_json(LIVE_STATE).get("capture") or {}
            ).get("equal_conditions"),
            "capture_all_available": (
                read_json(LIVE_STATE).get("capture") or {}
            ).get("all_available"),
        },
        "process_ids": services,
        "incident_dir": str(incident_dir) if incident_dir else None,
    }


def _run_supervisor_loop(
    args: argparse.Namespace,
    lease_path: Path,
    *,
    actions_released: bool = True,
) -> int:
    run_dir = args.run_dir.resolve()
    started = time.time()
    last_warning: tuple[str, ...] = ()
    warning_count = 0
    archived_starts: set[str] = set()
    archived_finals: set[str] = set()
    last_completed = 0
    last_stage: str | None = None
    stage_started_at = started
    recovery_started_at: float | None = None
    recovery_issues: tuple[str, ...] = ()
    startup_hold = not actions_released
    while time.time() - started < args.seconds:
        refresh_supervisor_lease(
            lease_path,
            run_dir,
            max_age_seconds=float(
                getattr(
                    args,
                    "action_lease_seconds",
                    DEFAULT_ACTION_LEASE_SECONDS,
                )
            ),
        )
        now = time.time()
        live_state = read_json(LIVE_STATE)
        validation = read_json(VALIDATION_STATE)
        room_state = read_json(ROOM_STATE)
        watchdog = read_json(WATCHDOG_STATE)
        execution = read_json(run_dir / "execution-state.json")
        execution = retire_stale_execution_state(
            run_dir / "execution-state.json",
            execution,
            validation,
            now=now,
        )
        services, process_rows = runtime_services(run_dir)
        stage = room_state.get("stage")
        if stage != last_stage:
            last_stage = stage
            stage_started_at = now
        completed = int(room_state.get("completed_rooms") or 0)
        room_code = str(room_state.get("room_code") or "")
        # The dedicated readiness barrier has already verified this process
        # generation before the monitoring loop starts.
        startup_complete = True
        room_belongs_to_batch = (
            int(room_state.get("max_rooms") or 0) == args.target_rooms
        )

        if (
            room_belongs_to_batch
            and stage == "monitoring"
            and room_code
            and room_code not in archived_starts
        ):
            start_evidence = archive_room_evidence(
                run_dir=run_dir,
                room_code=room_code,
                suffix="start",
                live_state=live_state,
                room_state=room_state,
            )
            if not room_verification_issues(
                read_json(start_evidence / "verification-manifest.json"),
                room_code=room_code,
            ):
                archived_starts.add(room_code)
        if (
            room_belongs_to_batch
            and completed > last_completed
            and room_code in archived_starts
            and room_code not in archived_finals
        ):
            archive_room_evidence(
                run_dir=run_dir,
                room_code=room_code,
                suffix="final",
                live_state=live_state,
                room_state=room_state,
            )
            archived_finals.add(room_code)
        last_completed = completed

        complete = (
            room_belongs_to_batch
            and stage == "complete"
            and completed >= args.target_rooms
        )
        issues = critical_issues(
            live_state=live_state,
            validation=validation,
            execution=execution,
            now=now,
            execution_timeout=args.execution_timeout,
        )
        if (
            room_belongs_to_batch
            and stage == "monitoring"
            and room_code
            and room_code not in archived_starts
            and now - stage_started_at > ROOM_EVIDENCE_GRACE_SECONDS
        ):
            evidence_manifest = read_json(
                run_dir
                / "room-evidence"
                / f"{room_code}-start"
                / "verification-manifest.json",
            )
            evidence_issues = room_verification_issues(
                evidence_manifest,
                room_code=room_code,
            )
            issues.extend(
                f"room {room_code} start evidence {issue}"
                for issue in evidence_issues
            )
        if startup_complete:
            issues.extend(formal_room_contract_issues(
                room_state,
                target_rooms=args.target_rooms,
                run_dir=run_dir,
            ))
        watchdog_fresh = file_age(WATCHDOG_STATE, now) <= max(
            15.0,
            args.poll * 3,
        )
        watchdog_anomalies = corroborated_watchdog_anomalies(
            list(watchdog.get("anomalies") or []),
            services,
            live_state=live_state,
            execution=execution,
            state_ages={
                "live_state": file_age(LIVE_STATE, now),
                "room_state": file_age(ROOM_STATE, now),
                "validation_state": file_age(VALIDATION_STATE, now),
                "follower_metrics": file_age(
                    run_dir / "follower-metrics.json",
                    now,
                ),
                "baseline_metrics": file_age(
                    run_dir / "baseline-player-metrics.json",
                    now,
                ),
            },
            now=now,
            execution_timeout=args.execution_timeout,
            stale_seconds=args.stale_seconds,
        )
        if (
            startup_complete
            and watchdog_fresh
            and watchdog.get("status") == "needs_ai"
        ):
            issues.extend(watchdog_anomalies or ["watchdog needs_ai"])
        if (
            startup_complete
            and startup_hold
            and watchdog_fresh
            and watchdog.get("status") != "healthy"
        ):
            issues.extend(
                watchdog_anomalies
                or [
                    "startup watchdog is not healthy: "
                    + str(watchdog.get("status") or "missing")
                ]
            )
        if startup_complete and not complete:
            for service, pids in services.items():
                if not pids:
                    issues.append(f"service stopped: {service}")
                elif len(pids) > 1:
                    issues.append(f"duplicate service: {service}")
            for label, path in (
                ("live_state", LIVE_STATE),
                ("validation", VALIDATION_STATE),
                ("room_manager", ROOM_STATE),
            ):
                if file_age(path, now) > args.stale_seconds:
                    issues.append(f"stale {label}")

        warning = tuple(watchdog_anomalies) if (
            startup_complete
            and watchdog_fresh
            and watchdog.get("status") == "warning"
        ) else ()
        if warning and warning == last_warning:
            warning_count += 1
        elif warning:
            warning_count = 1
        else:
            warning_count = 0
        last_warning = warning
        if warning_count >= 2:
            issues.extend(warning)
        issues, suppressed_room_transition = suppress_room_transition_transients(
            issues,
            room_stage=str(stage or ""),
            stage_age=max(0.0, now - stage_started_at),
        )
        issues = sorted(set(issues))

        if startup_hold and not issues and not complete:
            set_operation_mode(
                "auto",
                actions_frozen=False,
                actor="manual_batch_supervisor",
                reason="startup watchdog recovered; action lease active",
                path=OPERATION_MODE,
                commands_dir=COMMANDS,
                action_lease_path=lease_path,
                action_lease_max_age_seconds=float(
                    getattr(
                        args,
                        "action_lease_seconds",
                        DEFAULT_ACTION_LEASE_SECONDS,
                    )
                ),
            )
            startup_hold = False

        if (
            not complete
            and issues
            and recoverable_runtime_issues(issues)
        ):
            signature = tuple(issues)
            if recovery_started_at is None:
                recovery_started_at = now
            recovery_issues = signature
            recovery_age = max(0.0, now - recovery_started_at)
            if recovery_age <= args.recovery_grace:
                reason = "fail-closed recovery hold: " + "; ".join(issues)
                set_operation_mode(
                    "observe",
                    actions_frozen=True,
                    actor="manual_batch_supervisor",
                    reason=reason,
                    path=OPERATION_MODE,
                    commands_dir=COMMANDS,
                    preserve_action_lease=True,
                )
                supervisor = {
                    "schema": "mayou.manual-batch-supervisor.v1",
                    "updated_at": datetime.now().astimezone().isoformat(),
                    "status": "recovering",
                    "reason": reason,
                    "room_code": room_code or None,
                    "room_stage": stage,
                    "completed_rooms": completed,
                    "target_rooms": args.target_rooms,
                    "recovery_age_seconds": round(recovery_age, 1),
                    "recovery_grace_seconds": args.recovery_grace,
                    "issues": list(signature),
                    "services": services,
                }
                atomic_write(run_dir / "batch-supervisor.json", supervisor)
                atomic_write(WATCH_STATE, watch_payload(
                    status="running",
                    run_dir=run_dir,
                    room_state=room_state,
                    reason=reason,
                    services=services,
                    supervisor_status="recovering",
                ))
                time.sleep(args.poll)
                continue

        if recovery_started_at is not None and not issues and not complete:
            set_operation_mode(
                "auto",
                actions_frozen=False,
                actor="manual_batch_supervisor",
                reason=(
                    "bounded fail-closed recovery completed: "
                    + "; ".join(recovery_issues)
                ),
                path=OPERATION_MODE,
                commands_dir=COMMANDS,
                action_lease_path=lease_path,
                action_lease_max_age_seconds=float(
                    getattr(
                        args,
                        "action_lease_seconds",
                        DEFAULT_ACTION_LEASE_SECONDS,
                    )
                ),
            )
            recovery_started_at = None
            recovery_issues = ()

        if complete or issues:
            reason = (
                f"completed {completed}/{args.target_rooms} rooms"
                if complete else "; ".join(issues)
            )
            set_operation_mode(
                "observe",
                actions_frozen=True,
                actor="manual_batch_supervisor",
                reason=reason,
                path=OPERATION_MODE,
                commands_dir=COMMANDS,
            )
            incident_name = (
                "complete-" if complete else "frozen-"
            ) + datetime.now().strftime("%Y%m%d-%H%M%S")
            incident_dir = archive_evidence(
                run_dir=run_dir,
                name=incident_name,
                reason=reason,
                live_state=live_state,
                services=services,
            )
            stopped = stop_action_services(services)
            supervisor = {
                "schema": "mayou.manual-batch-supervisor.v1",
                "updated_at": datetime.now().astimezone().isoformat(),
                "status": "complete" if complete else "frozen",
                "reason": reason,
                "room_code": room_code or None,
                "room_stage": stage,
                "completed_rooms": completed,
                "incident_dir": str(incident_dir),
                "stopped_processes": stopped,
                "processes": process_rows,
            }
            atomic_write(run_dir / "batch-supervisor.json", supervisor)
            atomic_write(WATCH_STATE, watch_payload(
                status="paused",
                run_dir=run_dir,
                room_state=room_state,
                reason=reason,
                services=services,
                supervisor_status=supervisor["status"],
                incident_dir=incident_dir,
            ))
            return 0 if complete else 2

        status = "monitoring" if startup_complete else "starting"
        supervisor = {
            "schema": "mayou.manual-batch-supervisor.v1",
            "updated_at": datetime.now().astimezone().isoformat(),
            "status": status,
            "room_code": room_code or None,
            "room_stage": stage,
            "completed_rooms": completed,
            "target_rooms": args.target_rooms,
            "watchdog": watchdog.get("status"),
            "warning_count": warning_count,
            "room_transition_grace": {
                "active": bool(suppressed_room_transition),
                "stage": stage,
                "remaining_seconds": round(max(
                    0.0,
                    ROOM_TRANSITION_GRACE_SECONDS
                    - max(0.0, now - stage_started_at),
                ), 1),
                "suppressed_issues": sorted(set(suppressed_room_transition)),
            },
            "services": services,
        }
        atomic_write(run_dir / "batch-supervisor.json", supervisor)
        atomic_write(WATCH_STATE, watch_payload(
            status="running",
            run_dir=run_dir,
            room_state=room_state,
            reason=f"manual {args.target_rooms} room observation batch active",
            services=services,
            supervisor_status=status,
        ))
        time.sleep(args.poll)
    raise RuntimeError("supervisor duration expired before batch completion")


def fail_closed_supervisor(run_dir: Path, error: BaseException) -> int:
    reason = f"supervisor crashed: {type(error).__name__}: {error}"
    try:
        set_operation_mode(
            "observe",
            actions_frozen=True,
            actor="manual_batch_supervisor",
            reason=reason,
            path=OPERATION_MODE,
            commands_dir=COMMANDS,
        )
    except Exception:
        pass
    _live_services, process_rows = runtime_services(run_dir)
    # Preserve every run-owned PID for the bounded stop routine; that routine
    # performs its own final liveness check immediately before taskkill.
    services = manifest_services(run_dir)
    live_state = read_json(LIVE_STATE)
    incident_dir = None
    try:
        incident_dir = archive_evidence(
            run_dir=run_dir,
            name="supervisor-crash-" + datetime.now().strftime("%Y%m%d-%H%M%S"),
            reason=reason,
            live_state=live_state,
            services=services,
        )
    except Exception:
        incident_dir = run_dir / "incidents" / "supervisor-crash-fallback"
        incident_dir.mkdir(parents=True, exist_ok=True)
    stopped = stop_action_services(services)
    crash = {
        "schema": "mayou.manual-batch-supervisor-crash.v1",
        "updated_at": datetime.now().astimezone().isoformat(),
        "status": "frozen",
        "reason": reason,
        "incident_dir": str(incident_dir),
        "stopped_processes": stopped,
        "processes": process_rows,
    }
    try:
        atomic_write(run_dir / "batch-supervisor-crash.json", crash)
        atomic_write(run_dir / "batch-supervisor.json", crash)
    except Exception:
        pass
    try:
        atomic_write(WATCH_STATE, watch_payload(
            status="paused",
            run_dir=run_dir,
            room_state=read_json(ROOM_STATE),
            reason=reason,
            services=services,
            supervisor_status="frozen",
            incident_dir=incident_dir,
        ))
    except Exception:
        pass
    return 3


def run_supervisor(args: argparse.Namespace) -> int:
    run_dir = args.run_dir.resolve()
    try:
        lock_path = acquire_supervisor_lock(run_dir)
    except SupervisorAlreadyRunning:
        return 4
    lease_path = run_dir / "batch-supervisor-lease.json"
    lease_seconds = float(
        getattr(args, "action_lease_seconds", DEFAULT_ACTION_LEASE_SECONDS)
    )
    try:
        # A recovery launcher writes the replacement PIDs asynchronously.
        # Keep actions frozen until the manifest and every run-owned process
        # belong to the same generation. A fresh non-healthy watchdog enters
        # the normal fail-closed supervisor path instead of crashing startup.
        set_operation_mode(
            "observe",
            actions_frozen=True,
            actor="manual_batch_supervisor",
            reason="waiting for coherent startup service generation",
            path=OPERATION_MODE,
            commands_dir=COMMANDS,
        )
        refresh_supervisor_lease(
            lease_path,
            run_dir,
            max_age_seconds=lease_seconds,
        )
        wait_for_startup_readiness(args, lease_path)
        watchdog_healthy = read_json(WATCHDOG_STATE).get("status") == "healthy"
        if watchdog_healthy:
            set_operation_mode(
                "auto",
                actions_frozen=False,
                actor="manual_batch_supervisor",
                reason="supervised manual batch action lease active",
                path=OPERATION_MODE,
                commands_dir=COMMANDS,
                action_lease_path=lease_path,
                action_lease_max_age_seconds=lease_seconds,
            )
        return _run_supervisor_loop(
            args,
            lease_path,
            actions_released=watchdog_healthy,
        )
    except Exception as error:
        return fail_closed_supervisor(run_dir, error)
    finally:
        release_supervisor_lock(lock_path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--target-rooms", type=int, required=True)
    parser.add_argument("--poll", type=float, default=5.0)
    parser.add_argument("--seconds", type=float, default=86400.0)
    parser.add_argument("--startup-grace", type=float, default=60.0)
    parser.add_argument("--stale-seconds", type=float, default=35.0)
    parser.add_argument("--execution-timeout", type=float, default=35.0)
    parser.add_argument(
        "--recovery-grace",
        type=float,
        default=DEFAULT_RECOVERY_GRACE_SECONDS,
    )
    parser.add_argument(
        "--action-lease-seconds",
        type=float,
        default=DEFAULT_ACTION_LEASE_SECONDS,
    )
    args = parser.parse_args()
    return run_supervisor(args)


if __name__ == "__main__":
    raise SystemExit(main())
