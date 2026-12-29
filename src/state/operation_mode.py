"""Shared operator mode and action-freeze state for live services."""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import time
from typing import Any
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT / "runtime" / "operation-mode.json"
COMMANDS_DIR = ROOT / "runtime" / "commands"
VALID_MODES = ("observe", "step_confirm", "auto")
ATOMIC_WRITE_RETRIES = 20


def _default_state() -> dict[str, Any]:
    return {
        "schema": "mayou.operation-mode.v1",
        "mode": "observe",
        "actions_frozen": True,
        "actor": "safe_default",
        "reason": "explicit operator enablement is required",
        "updated_at": None,
        "quarantined_commands": [],
        "action_lease_required": False,
        "action_lease_path": None,
        "action_lease_max_age_seconds": None,
    }


def read_operation_mode(path: Path | None = None) -> dict[str, Any]:
    target = path or DEFAULT_PATH
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return _default_state()
    mode = payload.get("mode")
    if mode not in VALID_MODES:
        return _default_state()
    return {
        **_default_state(),
        **payload,
        "actions_frozen": bool(payload.get("actions_frozen", True)),
    }


def actions_allowed(path: Path | None = None) -> bool:
    state = read_operation_mode(path)
    if state["mode"] != "auto" or state["actions_frozen"]:
        return False
    if not state.get("action_lease_required"):
        return True
    lease_name = state.get("action_lease_path")
    if not lease_name:
        return False
    try:
        lease = json.loads(Path(str(lease_name)).read_text(encoding="utf-8"))
        updated = float(lease["updated_at_epoch"])
        expires = float(lease["expires_at_epoch"])
        maximum_age = float(state.get("action_lease_max_age_seconds") or 0.0)
    except (KeyError, OSError, TypeError, ValueError):
        return False
    now = time.time()
    return (
        maximum_age > 0.0
        and 0.0 <= now - updated <= maximum_age
        and now <= expires
    )


def _atomic_write(path: Path, payload: dict[str, Any]) -> None:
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


def _quarantine_commands(commands_dir: Path) -> list[str]:
    if not commands_dir.is_dir():
        return []
    destination = commands_dir / "frozen"
    moved = []
    for command in sorted(commands_dir.glob("*.cmd")):
        destination.mkdir(parents=True, exist_ok=True)
        target = destination / command.name
        if target.exists():
            target = destination / f"{command.stem}-{time_token()}.cmd"
        try:
            command.replace(target)
        except OSError:
            continue
        moved.append(str(target))
    return moved


def time_token() -> str:
    return datetime.now().strftime("%Y%m%d%H%M%S%f")


def set_operation_mode(
    mode: str,
    *,
    actions_frozen: bool | None = None,
    actor: str = "operator",
    reason: str = "",
    path: Path | None = None,
    commands_dir: Path | None = None,
    action_lease_path: Path | None = None,
    action_lease_max_age_seconds: float | None = None,
    preserve_action_lease: bool = False,
) -> dict[str, Any]:
    if mode not in VALID_MODES:
        raise ValueError(f"unsupported operation mode: {mode}")
    frozen = mode != "auto" if actions_frozen is None else bool(actions_frozen)
    if mode != "auto":
        frozen = True
    command_root = commands_dir or COMMANDS_DIR
    quarantined = _quarantine_commands(command_root) if frozen else []
    target = path or DEFAULT_PATH
    prior = read_operation_mode(target) if preserve_action_lease else {}
    lease_required = bool(action_lease_path)
    lease_name = str(action_lease_path.resolve()) if action_lease_path else None
    lease_age = action_lease_max_age_seconds
    if mode == "auto" and not frozen and preserve_action_lease:
        if prior.get("action_lease_required"):
            lease_required = True
            lease_name = prior.get("action_lease_path")
            lease_age = prior.get("action_lease_max_age_seconds")
    if mode != "auto" or frozen:
        lease_required = False
        lease_name = None
        lease_age = None
    payload = {
        "schema": "mayou.operation-mode.v1",
        "mode": mode,
        "actions_frozen": frozen,
        "actor": actor,
        "reason": reason,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "quarantined_commands": quarantined,
        "action_lease_required": lease_required,
        "action_lease_path": lease_name,
        "action_lease_max_age_seconds": lease_age,
    }
    _atomic_write(target, payload)
    return payload


def ensure_operation_mode(path: Path | None = None) -> dict[str, Any]:
    target = path or DEFAULT_PATH
    if target.exists():
        return read_operation_mode(target)
    return set_operation_mode(
        "observe",
        actor="service_startup",
        reason="safe default created before live service startup",
        path=target,
    )
