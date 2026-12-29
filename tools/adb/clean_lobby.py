#!/usr/bin/env python3
"""Restart Xianyi until every selected device reaches a clean lobby."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.recognize.perception import action_snapshot
from tools.adb.device_config import DEVICE_NAMES, load_devices
from tools.adb.process_flags import NO_WINDOW


ADB = ROOT / "tools" / "platform-tools" / "adb.exe"
PACKAGE = "com.wm.gamehall"
OUTPUT_ROOT = ROOT / "runtime" / "lobby_cleanup"
LOBBY_BLOCKERS = {
    "announcement_popup",
    "beans_popup",
    "center_popup_confirm",
    "create_room_success",
    "friend_room_page",
    "game_selector_page",
    "invite_popup",
    "permission_dialog",
    "permission_guidance",
    "player_info_popup",
    "promotion_popup",
    "room_number_input",
    "room_settings_page",
    "system_settings",
    "update_prompt",
    "welfare_popup",
}


def lobby_is_clean(state: dict[str, Any]) -> bool:
    actions = state.get("actions") or {}
    return bool(
        actions.get("lobby")
        and not any(actions.get(name) for name in LOBBY_BLOCKERS)
    )


def classify_lobby_frame(path: Path) -> dict[str, Any]:
    state = action_snapshot(path)
    actions = state.get("actions") or {}
    blockers = sorted(name for name in LOBBY_BLOCKERS if actions.get(name))
    return {
        "clean": lobby_is_clean(state),
        "urgency": state.get("urgency"),
        "active_actions": state.get("active_actions", []),
        "blockers": blockers,
    }


def update_clean_streaks(
    streaks: dict[str, int], results: dict[str, dict[str, Any]],
) -> dict[str, int]:
    return {
        device: streaks.get(device, 0) + 1 if result.get("clean") else 0
        for device, result in results.items()
    }


class LobbyCleaner:
    def __init__(
        self,
        devices: dict[str, str],
        *,
        wait_seconds: float = 15.0,
        attempts: int = 5,
        required_clean: int = 2,
        settle_checks: int = 3,
        settle_wait_seconds: float = 15.0,
        output_dir: Path,
    ) -> None:
        self.devices = devices
        self.wait_seconds = wait_seconds
        self.attempts = attempts
        self.required_clean = required_clean
        self.settle_checks = settle_checks
        self.settle_wait_seconds = settle_wait_seconds
        self.output_dir = output_dir

    @staticmethod
    def adb(serial: str, *args: str, timeout: float = 30.0) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(ADB), "-s", serial, *args],
            capture_output=True,
            timeout=timeout,
            creationflags=NO_WINDOW,
        )

    @staticmethod
    def connect(serial: str) -> tuple[bool, str]:
        subprocess.run(
            [str(ADB), "connect", serial],
            capture_output=True,
            timeout=20.0,
            creationflags=NO_WINDOW,
        )
        result = subprocess.run(
            [str(ADB), "-s", serial, "get-state"],
            capture_output=True,
            timeout=20.0,
            creationflags=NO_WINDOW,
        )
        message = (result.stdout + result.stderr).decode("utf-8", "replace").strip()
        return result.returncode == 0 and message == "device", message

    def restart_device(self, device: str) -> dict[str, Any]:
        serial = self.devices[device]
        try:
            stopped = self.adb(
                serial, "shell", "am", "force-stop", PACKAGE,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"ok": False, "error": f"ADB restart failed: {exc}"}
        if stopped.returncode != 0:
            return {
                "ok": False,
                "error": stopped.stderr.decode("utf-8", "replace").strip(),
            }
        time.sleep(1.0)
        try:
            launched = self.adb(
                serial,
                "shell", "monkey", "-p", PACKAGE,
                "-c", "android.intent.category.LAUNCHER", "1",
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"ok": False, "error": f"ADB launch failed: {exc}"}
        return {
            "ok": launched.returncode == 0,
            "error": launched.stderr.decode("utf-8", "replace").strip(),
        }

    def capture_device(self, device: str, attempt: int) -> dict[str, Any]:
        serial = self.devices[device]
        remote = f"/sdcard/mayou-clean-lobby-{device}.png"
        path = (self.output_dir / f"{device}-attempt-{attempt:02d}.png").resolve()
        try:
            captured = self.adb(
                serial, "shell", "screencap", "-p", remote, timeout=30.0,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {
                "clean": False,
                "frame": None,
                "error": f"device screencap failed: {exc}",
            }
        if captured.returncode != 0:
            return {
                "clean": False,
                "frame": None,
                "error": captured.stderr.decode("utf-8", "replace").strip()
                or "device screencap failed",
            }
        try:
            pulled = self.adb(serial, "pull", remote, str(path), timeout=30.0)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {
                "clean": False,
                "frame": None,
                "error": f"ADB pull failed: {exc}",
            }
        if (
            pulled.returncode != 0
            or not path.exists()
            or not path.read_bytes().startswith(b"\x89PNG")
        ):
            return {
                "clean": False,
                "frame": None,
                "error": pulled.stderr.decode("utf-8", "replace").strip()
                or "ADB pull did not produce a PNG",
            }
        return {
            **classify_lobby_frame(path),
            "frame": str(path),
            "error": None,
        }

    def run(self) -> dict[str, Any]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        connected = {}
        for device, serial in self.devices.items():
            ok, message = self.connect(serial)
            connected[device] = {"ok": ok, "message": message, "serial": serial}
        if not all(item["ok"] for item in connected.values()):
            return self._write_summary({
                "success": False,
                "reason": "one or more ADB devices are unavailable",
                "connections": connected,
                "attempts": [],
            })

        streaks = {device: 0 for device in self.devices}
        history = []
        for attempt in range(1, self.attempts + 1):
            with ThreadPoolExecutor(max_workers=len(self.devices)) as pool:
                restarted = dict(zip(
                    self.devices,
                    pool.map(self.restart_device, self.devices),
                ))
            time.sleep(self.wait_seconds)
            with ThreadPoolExecutor(max_workers=len(self.devices)) as pool:
                results = dict(zip(
                    self.devices,
                    pool.map(
                        lambda device: self.capture_device(device, attempt),
                        self.devices,
                    ),
                ))
            for device, result in results.items():
                result["restart"] = restarted[device]
            streaks = update_clean_streaks(streaks, results)
            history.append({
                "attempt": attempt,
                "phase": "restart",
                "captured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "devices": results,
                "clean_streaks": dict(streaks),
            })
            labels = ", ".join(
                f"{device}={'clean' if result['clean'] else 'blocked'}"
                for device, result in results.items()
            )
            print(f"attempt {attempt}/{self.attempts}: {labels}", flush=True)
        success = all(value >= self.required_clean for value in streaks.values())
        for check in range(1, self.settle_checks + 1):
            time.sleep(self.settle_wait_seconds)
            capture_index = self.attempts + check
            with ThreadPoolExecutor(max_workers=len(self.devices)) as pool:
                results = dict(zip(
                    self.devices,
                    pool.map(
                        lambda device: self.capture_device(device, capture_index),
                        self.devices,
                    ),
                ))
            streaks = update_clean_streaks(streaks, results)
            history.append({
                "attempt": capture_index,
                "phase": "settle",
                "captured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "devices": results,
                "clean_streaks": dict(streaks),
            })
            labels = ", ".join(
                f"{device}={'clean' if result['clean'] else 'blocked'}"
                for device, result in results.items()
            )
            print(
                f"settle {check}/{self.settle_checks}: {labels}",
                flush=True,
            )
            success = all(
                value >= self.required_clean for value in streaks.values()
            )
            if success:
                break
        return self._write_summary({
            "success": success,
            "reason": (
                f"all devices ended with {self.required_clean} consecutive "
                "clean lobby frames"
                if success else
                "clean lobby was not stable at the end of the fixed attempts"
            ),
            "connections": connected,
            "attempts": history,
        })

    def _write_summary(self, payload: dict[str, Any]) -> dict[str, Any]:
        summary = {
            "schema": "mayou.clean-lobby.v1",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "package": PACKAGE,
            "wait_seconds": self.wait_seconds,
            "attempt_limit": self.attempts,
            "required_consecutive_clean": self.required_clean,
            "settle_check_limit": self.settle_checks,
            "settle_wait_seconds": self.settle_wait_seconds,
            **payload,
        }
        path = self.output_dir / "summary.json"
        temp = path.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temp, path)
        summary["summary_path"] = str(path)
        return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Restart Xianyi until selected devices show a clean lobby.",
    )
    parser.add_argument(
        "--devices",
        nargs="+",
        choices=DEVICE_NAMES,
        default=list(DEVICE_NAMES),
    )
    parser.add_argument("--wait", type=float, default=15.0)
    parser.add_argument("--attempts", type=int, default=5)
    parser.add_argument("--required-clean", type=int, default=2)
    parser.add_argument("--settle-checks", type=int, default=3)
    parser.add_argument("--settle-wait", type=float, default=15.0)
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    if args.attempts < 1 or args.required_clean < 1 or args.settle_checks < 0:
        parser.error("attempt counts must be non-negative and required-clean positive")
    if args.required_clean > args.attempts:
        parser.error("--required-clean cannot exceed --attempts")
    if args.settle_wait < 0:
        parser.error("--settle-wait cannot be negative")

    configured = load_devices()
    selected = {device: configured[device] for device in args.devices}
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else OUTPUT_ROOT / time.strftime("%Y%m%d-%H%M%S")
    )
    result = LobbyCleaner(
        selected,
        wait_seconds=args.wait,
        attempts=args.attempts,
        required_clean=args.required_clean,
        settle_checks=args.settle_checks,
        settle_wait_seconds=args.settle_wait,
        output_dir=output_dir,
    ).run()
    print(json.dumps({
        "success": result["success"],
        "reason": result["reason"],
        "summary": result["summary_path"],
    }, ensure_ascii=False, indent=2))
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
