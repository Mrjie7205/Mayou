#!/usr/bin/env python3
"""Create a V1-4 friend room, pausing for AI room-code confirmation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

import cv2


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.recognize.perception import action_snapshot
from tools.adb.clean_lobby import lobby_is_clean
from tools.adb.device_config import DEVICE_NAMES, load_devices
from tools.adb.frame_capture import capture_h264_frame
from tools.adb.process_flags import NO_WINDOW


ADB = ROOT / "tools" / "platform-tools" / "adb.exe"
STATE_PATH = ROOT / "runtime" / "room_creation" / "host_state.json"
OUTPUT_ROOT = ROOT / "runtime" / "room_creation"

LOBBY_FRIEND_POINT = (970, 670)
FRIEND_CREATE_POINT = (810, 470)
PENGHU_GAME_POINT = (360, 390)
ROOM_CREATE_POINT = (955, 640)
ROOM_SUCCESS_ENTER_POINT = (855, 495)
ROOM_ROUND_POINTS = {
    8: (376, 239),
    16: (1010, 239),
    24: (376, 322),
}

CREATE_STEPS = (
    ("open_friend_room", LOBBY_FRIEND_POINT, "friend_room_page"),
    ("open_create_room", FRIEND_CREATE_POINT, "game_selector_page"),
    ("select_penghu", PENGHU_GAME_POINT, "room_settings_page"),
    ("create_game", ROOM_CREATE_POINT, "create_room_success"),
)


def room_code_is_valid(code: str) -> bool:
    return bool(re.fullmatch(r"\d{6}", code))


def frame_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def page_matches(state: dict[str, Any], expected_action: str) -> bool:
    return bool((state.get("actions") or {}).get(expected_action))


def _green_selected(image, x1: int, y1: int, x2: int, y2: int) -> bool:
    roi = image[y1:y2, x1:x2]
    if roi.size == 0:
        return False
    b, g, r = cv2.split(roi)
    green = (g > 120) & (g > r * 1.25) & (g > b * 1.15)
    return int(green.sum()) > 250


def round_count_selected(image, rounds: int) -> bool:
    x, y = ROOM_ROUND_POINTS[rounds]
    return _green_selected(image, x - 26, y - 22, x + 29, y + 23)


def expected_room_defaults_selected(image, rounds: int = 24) -> bool:
    """Verify the requested rounds plus four-player and lianzhong settings."""
    return all((
        round_count_selected(image, rounds),
        _green_selected(image, 350, 385, 405, 430),
        _green_selected(image, 350, 465, 405, 510),
    ))


class HostRoomCreator:
    def __init__(
        self,
        *,
        host: str,
        serial: str,
        rounds: int,
        wait_seconds: float,
        output_dir: Path,
        state_path: Path = STATE_PATH,
    ) -> None:
        self.host = host
        self.serial = serial
        self.rounds = rounds
        self.wait_seconds = wait_seconds
        self.output_dir = output_dir
        self.state_path = state_path
        self.last_tap_at: float | None = None
        self.commands: list[dict[str, Any]] = []

    def adb(self, *args: str, timeout: float = 30.0) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(ADB), "-s", self.serial, *args],
            capture_output=True,
            timeout=timeout,
            creationflags=NO_WINDOW,
        )

    def connect(self) -> bool:
        subprocess.run(
            [str(ADB), "connect", self.serial],
            capture_output=True,
            timeout=20.0,
            creationflags=NO_WINDOW,
        )
        result = self.adb("get-state", timeout=20.0)
        return result.returncode == 0 and result.stdout.strip() == b"device"

    def capture(self, name: str) -> tuple[Path, dict[str, Any]]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = (self.output_dir / f"{name}.png").resolve()
        capture_h264_frame(self.serial, path)
        return path, action_snapshot(path)

    def _wait_before_tap(self) -> None:
        if self.last_tap_at is None:
            time.sleep(self.wait_seconds)
            return
        remaining = self.wait_seconds - (time.time() - self.last_tap_at)
        if remaining > 0:
            time.sleep(remaining)

    def tap(self, point: tuple[int, int], label: str) -> None:
        print(
            f"{time.strftime('%H:%M:%S')} waiting to tap {label} at {point}",
            flush=True,
        )
        self._wait_before_tap()
        result = self.adb(
            "shell", "input", "mouse", "tap", str(point[0]), str(point[1]),
        )
        if result.returncode != 0:
            raise RuntimeError(
                result.stderr.decode("utf-8", "replace").strip()
                or f"tap failed: {label}"
            )
        self.last_tap_at = time.time()
        self.commands.append({
            "sent_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "label": label,
            "point": list(point),
        })
        print(f"{time.strftime('%H:%M:%S')} tapped {label}", flush=True)

    def write_state(self, *, reset: bool = False, **updates: Any) -> dict[str, Any]:
        if reset:
            current = {}
        else:
            try:
                current = json.loads(self.state_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                current = {}
        payload = {
            **current,
            "schema": "mayou.host-room-creation.v1",
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "host": self.host,
            "serial": self.serial,
            "rounds": self.rounds,
            "wait_seconds": self.wait_seconds,
            "output_dir": str(self.output_dir),
            "commands": self.commands or current.get("commands", []),
            **updates,
        }
        payload["commands"] = self.commands or payload.get("commands", [])
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        temp = self.state_path.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temp, self.state_path)
        run_state = self.output_dir / "state.json"
        run_state.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return payload

    def fail(
        self,
        *,
        reason: str,
        frame: Path | None = None,
        expected: str | None = None,
        actual: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.write_state(
            stage="needs_ai",
            reason=reason,
            expected=expected,
            frame=str(frame) if frame else None,
            actual_actions=(actual or {}).get("active_actions", []),
        )

    def create_until_room_number(self) -> dict[str, Any]:
        self.write_state(
            reset=True,
            stage="starting",
            reason="verify the clean-lobby precondition",
            frame=None,
        )
        print(
            f"{time.strftime('%H:%M:%S')} checking {self.host} ADB and lobby",
            flush=True,
        )
        if not self.connect():
            return self.fail(reason="host ADB is unavailable")
        initial_frame, initial = self.capture("00-precondition")
        if not lobby_is_clean(initial):
            return self.fail(
                reason="host is not in a clean lobby",
                frame=initial_frame,
                expected="lobby",
                actual=initial,
            )
        print(f"{time.strftime('%H:%M:%S')} clean lobby verified", flush=True)
        self.write_state(stage="navigating", frame=str(initial_frame))

        for index, (label, point, expected) in enumerate(CREATE_STEPS, start=1):
            if label == "create_game":
                current_path = Path(self.write_state()["frame"])
                image = cv2.imread(str(current_path))
                if image is not None and not round_count_selected(
                    image, self.rounds,
                ):
                    self.tap(
                        ROOM_ROUND_POINTS[self.rounds],
                        f"select_{self.rounds}_rounds",
                    )
                    time.sleep(self.wait_seconds)
                    current_path, current = self.capture(
                        f"03b-select-{self.rounds}-rounds"
                    )
                    self.write_state(
                        stage="navigating",
                        frame=str(current_path),
                        last_step=f"select_{self.rounds}_rounds",
                        expected="room_settings_page",
                        actual_actions=current.get("active_actions", []),
                    )
                    image = cv2.imread(str(current_path))
                if (
                    image is None
                    or not expected_room_defaults_selected(image, self.rounds)
                ):
                    return self.fail(
                        reason=(
                            f"room settings are not {self.rounds}-round, "
                            "four-player, lianzhong"
                        ),
                        frame=current_path,
                        expected="calibrated_room_defaults",
                    )
            self.tap(point, label)
            time.sleep(self.wait_seconds)
            frame, observed = self.capture(f"{index:02d}-{label}")
            self.write_state(
                stage="navigating",
                frame=str(frame),
                last_step=label,
                expected=expected,
                actual_actions=observed.get("active_actions", []),
            )
            if not page_matches(observed, expected):
                return self.fail(
                    reason=f"expected {expected} after {label}",
                    frame=frame,
                    expected=expected,
                    actual=observed,
                )
            print(
                f"{time.strftime('%H:%M:%S')} verified {expected}",
                flush=True,
            )

        room_frame = frame
        return self.write_state(
            stage="awaiting_ai_room_code",
            reason="AI must verify the room-number dialog and provide six digits",
            frame=str(room_frame),
            room_number_frame=str(room_frame),
            room_number_frame_sha256=frame_sha256(room_frame),
            room_code=None,
        )

    def enter_confirmed_room(
        self, room_code: str, prior_state: dict[str, Any],
    ) -> dict[str, Any]:
        if not room_code_is_valid(room_code):
            return self.fail(reason="AI room code must contain exactly six digits")
        if prior_state.get("stage") != "awaiting_ai_room_code":
            return self.fail(reason="host is not awaiting AI room-code confirmation")
        source = Path(prior_state.get("room_number_frame", ""))
        expected_hash = prior_state.get("room_number_frame_sha256")
        if not source.exists() or frame_sha256(source) != expected_hash:
            return self.fail(reason="room-number evidence frame is missing or changed")
        if not self.connect():
            return self.fail(reason="host ADB is unavailable before room entry")

        self.commands = list(prior_state.get("commands", []))
        current_frame, current = self.capture("05-ai-pre-entry-check")
        if not page_matches(current, "create_room_success"):
            return self.fail(
                reason="room-number dialog is no longer visible",
                frame=current_frame,
                expected="create_room_success",
                actual=current,
            )
        self.write_state(
            stage="ai_room_code_confirmed",
            frame=str(current_frame),
            room_code=room_code,
            ai_confirmed_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        self.tap(ROOM_SUCCESS_ENTER_POINT, "enter_created_room")
        time.sleep(self.wait_seconds)
        entered_frame, entered = self.capture("06-host-pregame")
        if not page_matches(entered, "pregame_room"):
            return self.fail(
                reason="host did not reach the pregame room after AI confirmation",
                frame=entered_frame,
                expected="pregame_room",
                actual=entered,
            )
        handoff = {
            "schema": "mayou.room-handoff.v1",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "host": self.host,
            "room_code": room_code,
            "source_frame": str(source),
            "source_frame_sha256": expected_hash,
            "action": "join_clients",
            "clients": [device for device in DEVICE_NAMES if device != self.host],
        }
        handoff_path = self.output_dir / "room_handoff.json"
        handoff_path.write_text(
            json.dumps(handoff, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return self.write_state(
            stage="host_in_room",
            reason="host entered the AI-confirmed room",
            frame=str(entered_frame),
            room_code=room_code,
            handoff_path=str(handoff_path),
        )


def read_state(path: Path = STATE_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", choices=DEVICE_NAMES, default="V1-4")
    parser.add_argument("--rounds", choices=tuple(ROOM_ROUND_POINTS), type=int, default=8)
    parser.add_argument("--wait", type=float, default=5.0)
    parser.add_argument("--confirm-room-code")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    if args.wait < 0:
        parser.error("--wait cannot be negative")

    devices = load_devices()
    if args.confirm_room_code:
        try:
            prior = read_state()
        except (OSError, ValueError) as exc:
            parser.error(f"cannot read pending host state: {exc}")
        output_dir = Path(prior["output_dir"])
        host = prior["host"]
        wait_seconds = float(prior.get("wait_seconds", args.wait))
        creator = HostRoomCreator(
            host=host,
            serial=devices[host],
            rounds=int(prior.get("rounds", args.rounds)),
            wait_seconds=wait_seconds,
            output_dir=output_dir,
        )
        result = creator.enter_confirmed_room(args.confirm_room_code, prior)
    else:
        output_dir = (
            Path(args.output_dir)
            if args.output_dir
            else OUTPUT_ROOT / time.strftime("%Y%m%d-%H%M%S-host")
        )
        creator = HostRoomCreator(
            host=args.host,
            serial=devices[args.host],
            rounds=args.rounds,
            wait_seconds=args.wait,
            output_dir=output_dir,
        )
        result = creator.create_until_room_number()

    print(json.dumps({
        key: result.get(key)
        for key in ("stage", "reason", "frame", "room_code", "handoff_path")
        if result.get(key) is not None
    }, ensure_ascii=False, indent=2))
    return 1 if result.get("stage") == "needs_ai" else 0


if __name__ == "__main__":
    raise SystemExit(main())
