from pathlib import Path
import json
import time

from src.state.operation_mode import (
    actions_allowed,
    read_operation_mode,
    set_operation_mode,
)


def test_missing_operation_mode_is_frozen_observe(tmp_path: Path) -> None:
    path = tmp_path / "missing.json"

    state = read_operation_mode(path)

    assert state["mode"] == "observe"
    assert state["actions_frozen"] is True
    assert actions_allowed(path) is False


def test_only_unfrozen_auto_mode_allows_actions(tmp_path: Path) -> None:
    path = tmp_path / "mode.json"
    commands = tmp_path / "commands"

    set_operation_mode(
        "auto",
        actions_frozen=False,
        path=path,
        commands_dir=commands,
    )
    assert actions_allowed(path) is True

    state = set_operation_mode(
        "step_confirm",
        actions_frozen=False,
        path=path,
        commands_dir=commands,
    )
    assert state["actions_frozen"] is True
    assert actions_allowed(path) is False


def test_freeze_quarantines_pending_commands_without_restoring_them(
    tmp_path: Path,
) -> None:
    path = tmp_path / "mode.json"
    commands = tmp_path / "commands"
    commands.mkdir()
    pending = commands / "0001-discard.cmd"
    pending.write_text("tapfast V1-5 697 665\n", encoding="utf-8")

    state = set_operation_mode(
        "observe",
        path=path,
        commands_dir=commands,
    )

    assert not pending.exists()
    assert len(state["quarantined_commands"]) == 1
    quarantined = Path(state["quarantined_commands"][0])
    assert quarantined.read_text(encoding="utf-8") == (
        "tapfast V1-5 697 665\n"
    )


def test_supervised_auto_mode_requires_a_fresh_action_lease(
    tmp_path: Path,
) -> None:
    path = tmp_path / "mode.json"
    lease = tmp_path / "supervisor-lease.json"
    commands = tmp_path / "commands"
    now = time.time()
    lease.write_text(json.dumps({
        "updated_at_epoch": now,
        "expires_at_epoch": now + 15.0,
    }), encoding="utf-8")
    set_operation_mode(
        "auto",
        actions_frozen=False,
        path=path,
        commands_dir=commands,
        action_lease_path=lease,
        action_lease_max_age_seconds=15.0,
    )

    assert actions_allowed(path) is True

    lease.write_text(json.dumps({
        "updated_at_epoch": now - 16.0,
        "expires_at_epoch": now + 15.0,
    }), encoding="utf-8")
    assert actions_allowed(path) is False


def test_service_restart_preserves_supervisor_action_lease(
    tmp_path: Path,
) -> None:
    path = tmp_path / "mode.json"
    lease = tmp_path / "supervisor-lease.json"
    commands = tmp_path / "commands"
    now = time.time()
    lease.write_text(json.dumps({
        "updated_at_epoch": now,
        "expires_at_epoch": now + 15.0,
    }), encoding="utf-8")
    set_operation_mode(
        "auto",
        actions_frozen=False,
        path=path,
        commands_dir=commands,
        action_lease_path=lease,
        action_lease_max_age_seconds=15.0,
    )

    restarted = set_operation_mode(
        "auto",
        actions_frozen=False,
        actor="auto_player",
        path=path,
        commands_dir=commands,
        preserve_action_lease=True,
    )

    assert restarted["action_lease_required"] is True
    assert Path(restarted["action_lease_path"]) == lease.resolve()
    assert actions_allowed(path) is True
