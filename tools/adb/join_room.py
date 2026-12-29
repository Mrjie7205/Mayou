#!/usr/bin/env python3
"""Join selected clients to an AI-confirmed friend room."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.recognize.perception import action_snapshot
from tools.adb.clean_lobby import lobby_is_clean
from tools.adb.device_config import DEVICE_NAMES, load_devices
from tools.adb.frame_capture import capture_h264_frame
from tools.adb.process_flags import NO_WINDOW


ADB = ROOT / "tools" / "platform-tools" / "adb.exe"
STATE_PATH = ROOT / "runtime" / "room_join" / "join_state.json"
OUTPUT_ROOT = ROOT / "runtime" / "room_join"

LOBBY_JOIN_POINT = (1190, 670)
KEYPAD_POINTS = {
    "1": (383, 343),
    "2": (554, 343),
    "3": (725, 343),
    "4": (383, 449),
    "5": (554, 449),
    "6": (725, 449),
    "7": (383, 555),
    "8": (554, 555),
    "9": (725, 555),
    "0": (897, 449),
}


def room_code_is_valid(code: str) -> bool:
    return bool(re.fullmatch(r"\d{6}", code))


def room_keypad_commands(code: str) -> list[tuple[int, int]]:
    if not room_code_is_valid(code):
        raise ValueError("room code must contain exactly six digits")
    return [KEYPAD_POINTS[digit] for digit in code]


def client_is_in_room(state: dict[str, Any]) -> bool:
    """Accept the waiting room or an already-starting first deal."""
    actions = state.get("actions") or {}
    if any(actions.get(name) for name in (
        "android_home",
        "lobby",
        "room_not_found_popup",
        "room_number_input",
    )):
        return False
    if actions.get("system_settings") and not actions.get("game_table"):
        return False
    return bool(
        actions.get("pregame_room")
        or actions.get("dealing")
        or actions.get("round_reveal_confirm")
        or actions.get("game_table")
    )


def frame_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_room_handoff(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "mayou.room-handoff.v1":
        raise ValueError("unsupported room handoff schema")
    if payload.get("action") != "join_clients":
        raise ValueError("room handoff is not ready for client joining")
    code = str(payload.get("room_code", ""))
    if not room_code_is_valid(code):
        raise ValueError("room handoff does not contain a six-digit code")
    source = Path(payload.get("source_frame", ""))
    expected_hash = payload.get("source_frame_sha256")
    if (
        not source.exists()
        or not expected_hash
        or frame_sha256(source) != expected_hash
    ):
        raise ValueError("room handoff evidence is missing or changed")
    return payload


def load_resume_state(
    path: Path,
    *,
    clients: list[str],
    room_code: str,
) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    completed = payload.get("completed_digits")
    if (
        payload.get("schema") != "mayou.client-room-join.v1"
        or payload.get("stage") != "entering_room_code"
        or payload.get("room_code") != room_code
        or payload.get("clients") != clients
        or not isinstance(completed, int)
        or not 1 <= completed <= 5
    ):
        raise ValueError("room-join state is not safely resumable")
    return payload


class ClientRoomJoiner:
    def __init__(
        self,
        *,
        clients: list[str],
        devices: dict[str, str],
        room_code: str,
        wait_seconds: float,
        output_dir: Path,
        state_path: Path = STATE_PATH,
        handoff: dict[str, Any] | None = None,
        resume_state: dict[str, Any] | None = None,
        max_digits_per_run: int | None = None,
    ) -> None:
        self.clients = clients
        self.devices = devices
        self.room_code = room_code
        self.wait_seconds = wait_seconds
        self.output_dir = output_dir
        self.state_path = state_path
        self.handoff = handoff
        self.resume_state = resume_state
        self.max_digits_per_run = max_digits_per_run
        self.last_batch_tap_at: float | None = None
        self.commands: list[dict[str, Any]] = list(
            (resume_state or {}).get("commands") or []
        )
        self.observations: list[dict[str, Any]] = list(
            (resume_state or {}).get("observations") or []
        )
        self.completed_digits = int(
            (resume_state or {}).get("completed_digits") or 0
        )
        self.attempted_digit = 0

    @staticmethod
    def adb(
        serial: str, *args: str, timeout: float = 30.0,
    ) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(ADB), "-s", serial, *args],
            capture_output=True,
            timeout=timeout,
            creationflags=NO_WINDOW,
        )

    def connect_one(self, device: str) -> dict[str, Any]:
        serial = self.devices[device]
        subprocess.run(
            [str(ADB), "connect", serial],
            capture_output=True,
            timeout=20.0,
            creationflags=NO_WINDOW,
        )
        result = self.adb(serial, "get-state", timeout=20.0)
        message = (result.stdout + result.stderr).decode(
            "utf-8", "replace",
        ).strip()
        return {
            "ok": result.returncode == 0 and message == "device",
            "serial": serial,
            "message": message,
        }

    def connect_all(self) -> dict[str, dict[str, Any]]:
        with ThreadPoolExecutor(max_workers=len(self.clients)) as pool:
            return dict(zip(
                self.clients,
                pool.map(self.connect_one, self.clients),
            ))

    def capture_one(self, device: str, label: str) -> dict[str, Any]:
        serial = self.devices[device]
        path = (self.output_dir / f"{label}-{device}.png").resolve()
        try:
            capture_h264_frame(serial, path)
            state = action_snapshot(path)
            return {
                "frame": str(path),
                "active_actions": state.get("active_actions", []),
                "state": state,
                "error": None,
            }
        except (
            OSError,
            RuntimeError,
            subprocess.TimeoutExpired,
            ValueError,
        ) as exc:
            return {
                "frame": str(path) if path.exists() else None,
                "active_actions": [],
                "state": {"actions": {}},
                "error": str(exc),
            }

    def capture_all(self, label: str) -> dict[str, dict[str, Any]]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=len(self.clients)) as pool:
            return dict(zip(
                self.clients,
                pool.map(lambda device: self.capture_one(device, label), self.clients),
            ))

    def _wait_before_batch(self) -> None:
        if self.last_batch_tap_at is None:
            time.sleep(self.wait_seconds)
            return
        remaining = self.wait_seconds - (time.time() - self.last_batch_tap_at)
        if remaining > 0:
            time.sleep(remaining)

    def _tap_one(
        self, device: str, point: tuple[int, int], label: str,
    ) -> dict[str, Any]:
        command = {
            "sent_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "device": device,
            "label": label,
            "point": list(point),
        }
        try:
            result = self.adb(
                self.devices[device],
                "shell", "input", "mouse", "tap",
                str(point[0]), str(point[1]),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {**command, "ok": False, "error": str(exc)}
        error = result.stderr.decode("utf-8", "replace").strip()
        return {
            **command,
            "ok": result.returncode == 0,
            "error": error or None,
        }

    def tap_selected(
        self,
        point: tuple[int, int],
        label: str,
        devices: list[str],
    ) -> None:
        print(
            f"{time.strftime('%H:%M:%S')} waiting for batch {label} at {point}",
            flush=True,
        )
        self._wait_before_batch()
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            commands = list(pool.map(
                lambda device: self._tap_one(device, point, label),
                devices,
            ))
        self.last_batch_tap_at = time.time()
        self.commands.extend(commands)
        failed = [command["device"] for command in commands if not command["ok"]]
        if failed:
            raise RuntimeError(
                f"batch {label} failed on {', '.join(failed)}"
            )
        print(
            f"{time.strftime('%H:%M:%S')} tapped {label} on "
            f"{', '.join(devices)}",
            flush=True,
        )

    def tap_batch(self, point: tuple[int, int], label: str) -> None:
        self.tap_selected(point, label, self.clients)

    def write_state(self, **updates: Any) -> dict[str, Any]:
        payload = {
            "schema": "mayou.client-room-join.v1",
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stage": "running",
            "clients": self.clients,
            "devices": {
                device: self.devices[device] for device in self.clients
            },
            "room_code": self.room_code,
            "wait_seconds": self.wait_seconds,
            "output_dir": str(self.output_dir),
            "commands": self.commands,
            "observations": self.observations,
            "completed_digits": self.completed_digits,
            "attempted_digit": self.attempted_digit,
            "handoff_source": (
                self.handoff.get("source_frame") if self.handoff else None
            ),
            **updates,
        }
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        temp = self.state_path.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(serialized, encoding="utf-8")
        os.replace(temp, self.state_path)
        (self.output_dir / "state.json").write_text(
            serialized, encoding="utf-8",
        )
        return payload

    def record_observation(
        self,
        *,
        label: str,
        expected: str,
        observed: dict[str, dict[str, Any]],
    ) -> None:
        self.observations.append({
            "captured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "label": label,
            "expected": expected,
            "devices": {
                device: {
                    "frame": result["frame"],
                    "active_actions": result["active_actions"],
                    "error": result.get("error"),
                }
                for device, result in observed.items()
            },
        })

    def fail(
        self,
        reason: str,
        *,
        completed_digits: int | None = None,
        observed: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return self.write_state(
            stage="needs_ai",
            reason=reason,
            completed_digits=(
                self.completed_digits
                if completed_digits is None
                else completed_digits
            ),
            frames={
                device: result["frame"]
                for device, result in (observed or {}).items()
            },
            actual_actions={
                device: result["active_actions"]
                for device, result in (observed or {}).items()
            },
        )

    def run(self) -> dict[str, Any]:
        self.write_state(
            stage="starting",
            reason=(
                "verify ADB and room-input resume preconditions"
                if self.resume_state
                else "verify ADB and clean-lobby preconditions"
            ),
            completed_digits=self.completed_digits,
        )
        try:
            connections = self.connect_all()
            if not all(item["ok"] for item in connections.values()):
                return self.fail(
                    "one or more client ADB devices are unavailable",
                )

            observed = self.capture_all(
                "00-resume-precondition" if self.resume_state
                else "00-precondition"
            )
            self.record_observation(
                label=(
                    "resume_precondition" if self.resume_state
                    else "precondition"
                ),
                expected=(
                    "room_number_input" if self.resume_state
                    else "clean_lobby"
                ),
                observed=observed,
            )
            capture_failed = [
                device for device, result in observed.items()
                if result.get("error")
            ]
            if capture_failed:
                return self.fail(
                    f"precondition capture failed: {', '.join(capture_failed)}",
                    observed=observed,
                )
            blocked = [
                device for device, result in observed.items()
                if not (
                    (result["state"].get("actions") or {}).get(
                        "room_number_input"
                    )
                    if self.resume_state
                    else lobby_is_clean(result["state"])
                )
            ]
            if blocked:
                return self.fail(
                    (
                        "clients are not on the resumable room-number input: "
                        if self.resume_state
                        else "clients are not in a clean lobby: "
                    ) + ", ".join(blocked),
                    observed=observed,
                )
            if self.resume_state:
                self.write_state(
                    stage="entering_room_code",
                    reason=(
                        "room-number input resume verified after digit "
                        f"{self.completed_digits}"
                    ),
                    connections=connections,
                    completed_digits=self.completed_digits,
                )
            else:
                self.write_state(
                    stage="opening_room_input",
                    reason="clean lobbies verified",
                    connections=connections,
                    completed_digits=0,
                )

                self.tap_batch(LOBBY_JOIN_POINT, "open_room_input")
                time.sleep(self.wait_seconds)
                observed = self.capture_all("01-room-number-input")
                self.record_observation(
                    label="room_number_input",
                    expected="room_number_input",
                    observed=observed,
                )
                capture_failed = [
                    device for device, result in observed.items()
                    if result.get("error")
                ]
                if capture_failed:
                    return self.fail(
                        f"room-input capture failed: {', '.join(capture_failed)}",
                        observed=observed,
                    )
                wrong_page = [
                    device for device, result in observed.items()
                    if not (result["state"].get("actions") or {}).get(
                        "room_number_input"
                    )
                ]
                if wrong_page:
                    return self.fail(
                        f"room-number input did not open: {', '.join(wrong_page)}",
                        observed=observed,
                    )

            processed_digits = 0
            for index, (digit, point) in enumerate(zip(
                self.room_code, room_keypad_commands(self.room_code),
            ), start=1):
                if index <= self.completed_digits:
                    continue
                self.attempted_digit = index
                self.tap_batch(point, f"enter_digit_{index}_{digit}")
                self.completed_digits = index
                time.sleep(self.wait_seconds)
                observed = self.capture_all(f"{index + 1:02d}-digit-{index}")
                expected = (
                    "room_number_input" if index < 6 else "client_in_room"
                )
                self.record_observation(
                    label=f"digit_{index}", expected=expected, observed=observed,
                )
                capture_failed = [
                    device for device, result in observed.items()
                    if result.get("error")
                ]
                if capture_failed:
                    return self.fail(
                        f"capture failed after digit {index}: "
                        f"{', '.join(capture_failed)}",
                        observed=observed,
                    )
                if index < 6:
                    failed = [
                        device for device, result in observed.items()
                        if not (result["state"].get("actions") or {}).get(
                            "room_number_input"
                        )
                    ]
                else:
                    failed = [
                        device for device, result in observed.items()
                        if not client_is_in_room(result["state"])
                    ]
                    retryable = [
                        device for device in failed
                        if (observed[device]["state"].get("actions") or {}).get(
                            "room_number_input"
                        )
                    ]
                    unexpected = [
                        device for device in failed if device not in retryable
                    ]
                    if unexpected:
                        return self.fail(
                            "unexpected page after digit 6: "
                            f"{', '.join(unexpected)}",
                            completed_digits=index,
                            observed=observed,
                        )
                    if retryable:
                        self.tap_selected(
                            point,
                            f"retry_digit_6_{digit}",
                            retryable,
                        )
                        time.sleep(self.wait_seconds)
                        observed = self.capture_all("08-digit-6-retry")
                        self.record_observation(
                            label="digit_6_retry",
                            expected="client_in_room",
                            observed=observed,
                        )
                        failed = [
                            device for device, result in observed.items()
                            if not client_is_in_room(result["state"])
                        ]
                if failed:
                    return self.fail(
                        f"unexpected page after digit {index}: "
                        f"{', '.join(failed)}",
                        completed_digits=index,
                        observed=observed,
                    )
                self.write_state(
                    stage="entering_room_code" if index < 6 else "verifying_room",
                    reason=f"digit {index} verified on all clients",
                    completed_digits=index,
                    frames={
                        device: result["frame"]
                        for device, result in observed.items()
                    },
                )
                processed_digits += 1
                if (
                    index < 6
                    and self.max_digits_per_run is not None
                    and processed_digits >= self.max_digits_per_run
                ):
                    return self.write_state(
                        stage="entering_room_code",
                        reason=(
                            f"digit {index} verified; safe resume point reached"
                        ),
                        completed_digits=index,
                        frames={
                            device: result["frame"]
                            for device, result in observed.items()
                        },
                    )

            return self.write_state(
                stage="clients_in_room",
                reason="all selected clients entered the AI-confirmed room",
                completed_digits=6,
                frames={
                    device: result["frame"]
                    for device, result in observed.items()
                },
            )
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            return self.fail(
                f"join operation stopped without retry: {exc}",
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clients", nargs="+", choices=DEVICE_NAMES, required=True)
    parser.add_argument("--room-code")
    parser.add_argument("--handoff")
    parser.add_argument("--wait", type=float, default=5.0)
    parser.add_argument("--output-dir")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-digits-per-run", type=int)
    args = parser.parse_args()
    if args.wait < 0:
        parser.error("--wait cannot be negative")
    if len(set(args.clients)) != len(args.clients):
        parser.error("--clients cannot contain duplicates")
    if (
        args.max_digits_per_run is not None
        and not 1 <= args.max_digits_per_run <= 6
    ):
        parser.error("--max-digits-per-run must be between 1 and 6")

    handoff = None
    room_code = args.room_code
    if args.handoff:
        try:
            handoff = load_room_handoff(Path(args.handoff))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.error(f"invalid room handoff: {exc}")
        handoff_code = str(handoff["room_code"])
        if room_code and room_code != handoff_code:
            parser.error("--room-code does not match the AI-confirmed handoff")
        room_code = handoff_code
        allowed_clients = set(handoff.get("clients") or [])
        if any(client not in allowed_clients for client in args.clients):
            parser.error("one or more clients are not listed in the handoff")
    if not room_code or not room_code_is_valid(room_code):
        parser.error("provide a six-digit --room-code or a valid --handoff")

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else OUTPUT_ROOT / time.strftime("%Y%m%d-%H%M%S")
    )
    resume_state = None
    if args.resume:
        if not args.output_dir:
            parser.error("--resume requires --output-dir")
        try:
            resume_state = load_resume_state(
                output_dir / "state.json",
                clients=list(args.clients),
                room_code=room_code,
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.error(f"invalid resume state: {exc}")
    configured = load_devices()
    joiner = ClientRoomJoiner(
        clients=list(args.clients),
        devices=configured,
        room_code=room_code,
        wait_seconds=args.wait,
        output_dir=output_dir,
        handoff=handoff,
        resume_state=resume_state,
        max_digits_per_run=args.max_digits_per_run,
    )
    result = joiner.run()
    print(json.dumps({
        key: result.get(key)
        for key in (
            "stage", "reason", "clients", "room_code", "completed_digits",
        )
    }, ensure_ascii=False, indent=2))
    return 1 if result.get("stage") == "needs_ai" else 0


if __name__ == "__main__":
    raise SystemExit(main())
