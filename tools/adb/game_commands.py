"""Shared client geometry. No player or device is started on import."""

from __future__ import annotations

import os
from pathlib import Path
import time

# The button overlays the right player avatar. Its lower-left green area stays
# inside the button but lands on empty table if a response disappears between
# capture and input dispatch.
PASS_POINT = (1145, 437)
CHI_POINT = (715, 431)
PENG_POINT = (860, 431)
HU_POINT = (1005, 431)
CONFIRM_POINT = (1185, 675)
POPUP_CONFIRM_POINT = (640, 445)
BAOJING_CONFIRM_POINT = (820, 440)
SUBMIT_SELECTED_POINT = (640, 616)
READY_POINT = (765, 610)
PERMISSION_DENY_POINT = (640, 578)
PERMISSION_GUIDANCE_CONFIRM_POINT = (640, 525)
ROOM_ERROR_CONFIRM_POINT = (640, 525)
ANNOUNCEMENT_CLOSE_POINT = (958, 108)
PROMOTION_CLOSE_POINT = (1220, 85)
VICTORY_BACK_POINT = (73, 50)
WELFARE_CLOSE_POINT = (954, 159)
PLAYER_INFO_CLOSE_POINT = (1183, 105)
BEANS_POPUP_CLOSE_POINT = (943, 164)
GAME_LAUNCH_POINT = (270, 530)
TABLE_KEEPALIVE_POINT = (640, 350)
DISCARD_TARGET = (640, 350)


def discard_drag_target(point: tuple[int, int] | list[int]) -> tuple[int, int]:
    """Drag a hand tile vertically above its slot into the discard zone."""
    return int(point[0]), DISCARD_TARGET[1]


# File transport is only used by the legacy multi-device runner.
COMMANDS = Path(__file__).resolve().parents[2] / "runtime" / "commands"


def write_command(
    name: str,
    lines: list[str],
    *,
    directory=COMMANDS,
    sequence=None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = (
        directory
        / f"{sequence if sequence is not None else time.time_ns():04d}-{name}.cmd"
    )
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def command_pending(directory=COMMANDS) -> bool:
    return any(directory.glob("*.cmd"))
