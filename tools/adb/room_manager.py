#!/usr/bin/env python3
"""Maintain the four-device friend-room lifecycle outside active gameplay."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.recognize.room_number import read_room_number_image
from src.runtime_identity import DEVICE_ACCOUNTS
from src.state.operation_mode import actions_allowed
from tools.adb.device_config import load_devices
from tools.adb.process_flags import NO_WINDOW


ADB = ROOT / "tools" / "platform-tools" / "adb.exe"
LIVE_STATE = ROOT / "runtime" / "live_state.json"
STATUS = ROOT / "runtime" / "room_manager.json"
RUNS = ROOT / "runtime" / "room_runs"

DEVICES = {
    "V1-4": "127.0.0.1:56556",
    "V1-5": "127.0.0.1:56559",
    "V1-6": "127.0.0.1:56558",
    "V1-7": "127.0.0.1:56557",
}
DEVICES = load_devices()

LOBBY_FRIEND_POINT = (990, 670)
LOBBY_JOIN_POINT = (1190, 670)
FRIEND_CREATE_POINT = (825, 470)
FRIEND_CLOSE_POINT = (1250, 125)
GAME_SELECTOR_BACK_POINT = (80, 45)
PENGHU_GAME_POINT = (360, 390)
ROOM_ROUND_POINTS = {
    8: (376, 239),
    16: (1010, 239),
    24: (376, 322),
}
ROOM_CREATE_POINT = (955, 640)
ROOM_SUCCESS_ENTER_POINT = (855, 495)
ROOM_INPUT_CLOSE_POINT = (982, 90)
GENERIC_BACK_POINT = (55, 35)
FINAL_BACK_POINT = (73, 50)
PERMISSION_GUIDANCE_POINT = (640, 525)
ANNOUNCEMENT_CLOSE_POINT = (958, 108)
PLAYER_INFO_CLOSE_POINT = (1183, 105)
BEANS_CLOSE_POINT = (943, 164)
POPUP_CONFIRM_POINT = (640, 445)
ROOM_ERROR_CONFIRM_POINT = (640, 525)
GAME_LAUNCH_POINT = (270, 530)
LOGIN_WECHAT_POINT = (390, 535)
# The guarded exit dialog has a yellow Exit button on the left and a green
# Continue Playing button on the right.  The former value (815, 525) selected
# Continue Playing and trapped restart recovery in the old room.
EXIT_TO_LOBBY_CONFIRM_POINT = (495, 550)
SHARE_OVERLAY_DISMISS_POINT = (640, 180)
CLIENT_LAUNCH_GRACE = 45.0
CREATE_TRANSITION_GRACE = 5.0
JOIN_TRANSITION_GRACE = 12.0
FINAL_ALL_DEVICE_WAIT = 12.0
FINAL_DEGRADED_QUORUM_WAIT = 30.0
FINAL_CONSENSUS_REQUIRED_FRAMES = 2
DEFAULT_STRATEGY_TARGET = "V1-5"

KEYPAD_POINTS = {
    "1": (383, 343), "2": (554, 343), "3": (725, 343),
    "4": (383, 449), "5": (554, 449), "6": (725, 449),
    "7": (383, 555), "8": (554, 555), "9": (725, 555),
    "0": (897, 449),
}


def rounds_selected(image, rounds: int) -> bool:
    x, y = ROOM_ROUND_POINTS[rounds]
    roi = image[y - 22:y + 23, x - 26:x + 29]
    if roi.size == 0:
        return False
    b, g, r = cv2.split(roi)
    green = (g > 120) & (g > r * 1.25) & (g > b * 1.15)
    return int(green.sum()) > 250


def rounds_24_selected(image) -> bool:
    return rounds_selected(image, 24)


def has_exit_to_lobby_dialog(image) -> bool:
    if image.shape[:2] != (720, 1280):
        return False
    overlay_dark_ratio = float((image.mean(axis=2) < 90).mean())
    title = image[195:400, 315:970]
    buttons = image[420:510, 330:955]
    legacy_dialog = (
        overlay_dark_ratio > 0.60
        and float((title.mean(axis=2) < 90).mean()) > 0.60
        and float((buttons.mean(axis=2) > 160).mean()) > 0.55
    )
    if legacy_dialog:
        return True

    left_button = image[515:590, 395:590]
    right_button = image[515:590, 685:885]
    b_left, g_left, r_left = cv2.split(left_button)
    b_right, g_right, r_right = cv2.split(right_button)
    yellow_ratio = float(
        ((r_left > 150) & (g_left > 110) & (b_left < 100)).mean()
    )
    green_ratio = float(
        (
            (g_right > 130)
            & (g_right > r_right * 1.05)
            & (g_right > b_right * 1.30)
        ).mean()
    )
    return (
        overlay_dark_ratio > 0.60
        and yellow_ratio > 0.35
        and green_ratio > 0.35
    )


def has_share_overlay(image) -> bool:
    """Detect the in-game three-target share sheet obscuring the table."""
    if image.shape[:2] != (720, 1280):
        return False
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    panel = image[388:700, 18:1262]
    panel_dark_ratio = float((panel.mean(axis=2) < 70).mean())

    def color_ratio(
        roi,
        *,
        hue_min: int,
        hue_max: int,
        saturation_min: int,
        value_min: int,
    ) -> float:
        hue, saturation, value = cv2.split(roi)
        return float(
            (
                (hue >= hue_min)
                & (hue <= hue_max)
                & (saturation >= saturation_min)
                & (value >= value_min)
            ).mean()
        )

    green_ratio = color_ratio(
        hsv[465:605, 225:360],
        hue_min=35,
        hue_max=85,
        saturation_min=100,
        value_min=100,
    )
    orange_ratio = color_ratio(
        hsv[465:605, 570:710],
        hue_min=0,
        hue_max=25,
        saturation_min=100,
        value_min=120,
    )
    yellow_ratio = color_ratio(
        hsv[465:605, 920:1060],
        hue_min=15,
        hue_max=40,
        saturation_min=80,
        value_min=130,
    )
    return (
        panel_dark_ratio > 0.75
        and green_ratio > 0.25
        and orange_ratio > 0.25
        and yellow_ratio > 0.25
    )


def room_keypad_commands(code: str) -> list[tuple[int, int]]:
    if len(code) != 6 or any(digit not in KEYPAD_POINTS for digit in code):
        raise ValueError(f"invalid six-digit room number: {code!r}")
    return [KEYPAD_POINTS[digit] for digit in code]


def client_is_in_room(state: dict[str, Any]) -> bool:
    """Accept the waiting room and every first-deal transition as joined."""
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
        or actions.get("baojing_confirm")
    )


class RoomManager:
    def __init__(
        self,
        *,
        host: str,
        rounds: int,
        dry_run: bool,
        start_now: bool,
        max_rooms: int = 0,
        strategy_target: str = DEFAULT_STRATEGY_TARGET,
        formal_evidence: bool = False,
        run_dir: Path | None = None,
    ) -> None:
        if strategy_target not in DEVICES:
            raise ValueError(f"unknown strategy target: {strategy_target}")
        self.host = host
        self.clients = [device for device in DEVICES if device != host]
        self.strategy_target = strategy_target
        self.formal_evidence = bool(formal_evidence)
        self.run_dir = run_dir.resolve() if run_dir is not None else None
        if self.formal_evidence and self.run_dir is None:
            raise ValueError("formal evidence mode requires run_dir")
        self.rounds = rounds
        self.dry_run = dry_run
        self.stage = "cleanup" if start_now else "monitoring"
        self.room_code: str | None = None
        self.last_actions: dict[str, tuple[str, float]] = {}
        self.unknown_attempts: dict[str, int] = {}
        self.last_action = ""
        self.room_started_at: float | None = None
        self.final_consensus_frames = 0
        self.final_first_seen_at: float | None = None
        self.final_detected_devices: set[str] = set()
        self.final_frame_paths: dict[str, str] = {}
        self.final_archive_dir: str | None = None
        self.start_archive_dir: str | None = None
        self.start_frame_paths: dict[str, str] = {}
        self.max_rooms = max(0, max_rooms)
        self.completed_rooms = 0
        self.count_current_room = True
        self.last_finished_room_counted: bool | None = None
        self.restart_requested_at = 0.0
        self.lobby_consensus_frames = 0
        self.device_restarted_at: dict[str, float] = {}
        self.restart_exit_requested_at: dict[str, float] = {}
        self.join_submitted_at: dict[str, float] = {}
        self.room_error_counts: dict[str, int] = {}

    def monitor_existing_room(
        self,
        room_code: str,
        *,
        count_room: bool = True,
    ) -> None:
        room_keypad_commands(room_code)
        self.room_code = room_code
        self.count_current_room = bool(count_room)
        self.stage = "verifying" if self.formal_evidence else "monitoring"
        self.room_started_at = time.time()
        self.reset_final_tracking()
        self.last_action = (
            f"room {room_code} awaiting formal start evidence"
            if self.formal_evidence
            else f"room {room_code} monitoring resumed"
        )

    def reset_final_tracking(self) -> None:
        self.final_consensus_frames = 0
        self.final_first_seen_at = None
        self.final_detected_devices.clear()
        self.final_frame_paths.clear()
        self.final_archive_dir = None

    def adb(self, device: str, *args: str, timeout: float = 15.0) -> bool:
        if self.dry_run:
            return True
        try:
            result = subprocess.run(
                [str(ADB), "-s", DEVICES[device], *args],
                capture_output=True,
                timeout=timeout,
                creationflags=NO_WINDOW,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(
                f"{time.strftime('%H:%M:%S')} {device}: adb command failed: "
                f"{type(exc).__name__}",
                flush=True,
            )
            return False
        return result.returncode == 0

    def tap(self, device: str, point: tuple[int, int], label: str) -> bool:
        if self.locked(device, label):
            return False
        ok = self.adb(
            device, "shell", "input", "mouse", "tap",
            str(point[0]), str(point[1]),
        )
        if ok:
            self.record_action(device, label)
        return ok

    def key_back(self, device: str, label: str) -> bool:
        if self.locked(device, label):
            return False
        ok = self.adb(device, "shell", "input", "keyevent", "4")
        if ok:
            self.record_action(device, label)
        return ok

    def locked(self, device: str, label: str, cooldown: float = 3.0) -> bool:
        previous = self.last_actions.get(device)
        return bool(
            previous and previous[0] == label and time.time() - previous[1] < cooldown
        )

    def record_action(self, device: str, label: str) -> None:
        now = time.time()
        self.last_actions[device] = (label, now)
        self.last_action = f"{device}: {label}"
        print(f"{time.strftime('%H:%M:%S')} {self.last_action}", flush=True)

    def restart_device(
        self,
        device: str,
        label: str = "restart-game",
        *,
        cooldown: float = 8.0,
    ) -> bool:
        if time.time() - self.device_restarted_at.get(device, 0.0) < cooldown:
            return False
        if not self.dry_run:
            self.adb(device, "shell", "am", "force-stop", "com.wm.gamehall")
            self.adb(
                device, "shell", "monkey", "-p", "com.wm.gamehall",
                "-c", "android.intent.category.LAUNCHER", "1",
            )
        self.device_restarted_at[device] = time.time()
        self.record_action(device, label)
        return True

    def restart_all_games(self) -> None:
        self.restart_exit_requested_at.clear()
        for device in DEVICES:
            self.restart_device(device, "restart-for-next-room")
        self.restart_requested_at = time.time()
        self.stage = "restarting"

    @staticmethod
    def load_live_state() -> dict[str, Any] | None:
        try:
            if time.time() - LIVE_STATE.stat().st_mtime > 10:
                return None
            return json.loads(LIVE_STATE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def frame_image(
        self,
        device: str,
        state: dict[str, Any],
        *,
        fresh: bool = False,
    ):
        frame = state.get("frame")
        if frame and not fresh:
            image = cv2.imread(frame)
            if image is not None:
                return image
        if self.dry_run:
            return None
        try:
            result = subprocess.run(
                [
                    str(ADB), "-s", DEVICES[device],
                    "exec-out", "screencap", "-p",
                ],
                capture_output=True,
                timeout=15.0,
                creationflags=NO_WINDOW,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if result.returncode != 0 or not result.stdout:
            return None
        return cv2.imdecode(
            np.frombuffer(result.stdout, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )

    def write_status(self, payload: dict[str, Any]) -> None:
        status = {
            "schema": "mayou.room-manager.v1",
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stage": self.stage,
            "host": self.host,
            "strategy_target": self.strategy_target,
            "strategy_account": DEVICE_ACCOUNTS.get(
                self.strategy_target, "unknown",
            ),
            "account_mapping": dict(DEVICE_ACCOUNTS),
            "rounds": self.rounds,
            "room_code": self.room_code,
            "last_action": self.last_action,
            "final_consensus_frames": self.final_consensus_frames,
            "final_first_seen_at": self.final_first_seen_at,
            "final_detected_devices": sorted(self.final_detected_devices),
            "final_frame_paths": dict(sorted(self.final_frame_paths.items())),
            "final_archive_dir": self.final_archive_dir,
            "formal_evidence": self.formal_evidence,
            "run_dir": str(self.run_dir) if self.run_dir is not None else None,
            "start_archive_dir": self.start_archive_dir,
            "start_frame_paths": dict(sorted(self.start_frame_paths.items())),
            "completed_rooms": self.completed_rooms,
            "max_rooms": self.max_rooms,
            "count_current_room": self.count_current_room,
            "last_finished_room_counted": self.last_finished_room_counted,
            "devices": payload,
        }
        STATUS.parent.mkdir(parents=True, exist_ok=True)
        temp = STATUS.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(
            json.dumps(status, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        for attempt in range(20):
            try:
                os.replace(temp, STATUS)
                return
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.05 * (attempt + 1))

    def _copy_run_context(self, target: Path) -> None:
        if self.run_dir is None:
            return
        for name in (
            "run-config.json",
            "source-manifest.json",
            "processes-started.json",
        ):
            source = self.run_dir / name
            if source.is_file():
                self._copy_context_file(source, target / name)
        for name, source in (
            ("live-state.json", LIVE_STATE),
            ("room-manager.json", STATUS),
        ):
            if source.is_file():
                self._copy_context_file(source, target / name)

    @staticmethod
    def _copy_context_file(source: Path, destination: Path) -> None:
        """Copy a concurrently published context file with a bounded retry."""
        for attempt in range(20):
            try:
                shutil.copy2(source, destination)
                return
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.05 * (attempt + 1))

    def archive_start_evidence(self, states: dict[str, Any]) -> bool:
        if not self.formal_evidence or self.run_dir is None or not self.room_code:
            return not self.formal_evidence
        if not all(client_is_in_room(states.get(device) or {}) for device in DEVICES):
            return False
        frames = {
            device: Path(str((states.get(device) or {}).get("frame") or ""))
            for device in DEVICES
        }
        if not all(frame.is_file() for frame in frames.values()):
            self.last_action = f"room {self.room_code} waiting for four start frames"
            return False

        target = self.run_dir / "room-evidence" / f"{self.room_code}-start"
        existing = target / "verification-manifest.json"
        if existing.is_file() and len(list((target / "screens").glob("*.png"))) == len(DEVICES):
            self.start_archive_dir = str(target)
            self.start_frame_paths = {
                device: str(target / "screens" / f"{device}.png")
                for device in DEVICES
            }
            return True

        temporary = target.with_name(
            f"{target.name}.{os.getpid()}.{uuid4().hex}.tmp"
        )
        try:
            screens = temporary / "screens"
            screens.mkdir(parents=True, exist_ok=False)
            archived: dict[str, str] = {}
            for device, source in frames.items():
                destination = screens / f"{device}.png"
                shutil.copy2(source, destination)
                archived[device] = str(target / "screens" / destination.name)
            self._copy_run_context(temporary)
            manifest = {
                "schema": "mayou.room-start-evidence.v1",
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "room_code": self.room_code,
                "strategy_target": self.strategy_target,
                "strategy_account": DEVICE_ACCOUNTS.get(
                    self.strategy_target, "unknown",
                ),
                "account_mapping": dict(DEVICE_ACCOUNTS),
                "verified_devices": sorted(DEVICES),
                "four_views_archived": True,
                "counted": self.count_current_room,
                "devices": archived,
            }
            (temporary / "verification-manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(temporary, target)
        except (OSError, shutil.Error) as exc:
            self.last_action = (
                f"room {self.room_code} start evidence archive failed: "
                f"{type(exc).__name__}"
            )
            return False
        self.start_archive_dir = str(target)
        self.start_frame_paths = archived
        return True

    def save_final_frames(self, states: dict[str, Any]) -> None:
        room = self.room_code or "unknown"
        if self.final_archive_dir:
            target = Path(self.final_archive_dir)
        elif self.formal_evidence and self.run_dir is not None:
            if self.count_current_room:
                target = self.run_dir / "room-evidence" / f"{room}-final"
            else:
                target = (
                    self.run_dir
                    / "incidents"
                    / f"uncounted-room-{room}-final"
                )
            self.final_archive_dir = str(target)
        else:
            anchor = (
                self.room_started_at
                or self.final_first_seen_at
                or time.time()
            )
            target = (
                RUNS
                / room
                / f"{time.strftime('%Y%m%d-%H%M%S', time.localtime(anchor))}-final"
            )
            self.final_archive_dir = str(target)
        frame_target = target / "final-screens" if self.formal_evidence else target
        for device, state in states.items():
            if not (state.get("actions") or {}).get("final_score"):
                continue
            frame = Path(state.get("frame", ""))
            if not frame.exists():
                continue
            frame_target.mkdir(parents=True, exist_ok=True)
            destination = frame_target / f"{device}.png"
            if not destination.exists():
                shutil.copy2(frame, destination)
            self.final_frame_paths[device] = str(destination)
        if not self.final_frame_paths:
            return
        manifest = {
            "schema": "mayou.room-final-evidence.v1",
            "room_code": self.room_code,
            "strategy_target": self.strategy_target,
            "strategy_account": DEVICE_ACCOUNTS.get(
                self.strategy_target, "unknown",
            ),
            "account_mapping": dict(DEVICE_ACCOUNTS),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "devices": dict(sorted(self.final_frame_paths.items())),
            "formal_evidence": self.formal_evidence,
            "counted": self.count_current_room,
            "four_views_archived": len(self.final_frame_paths) == len(DEVICES),
        }
        target.mkdir(parents=True, exist_ok=True)
        self._copy_run_context(target)
        temporary = target / f"manifest.json.{os.getpid()}.tmp"
        temporary.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, target / "manifest.json")

    def final_evidence_ready(self, now: float) -> bool:
        devices = (
            self.final_detected_devices
            if self.dry_run
            else set(self.final_frame_paths)
        )
        if len(devices) == len(DEVICES):
            return True
        if self.formal_evidence:
            return False
        if (
            self.final_first_seen_at is None
            or self.strategy_target not in devices
        ):
            return False
        age = now - self.final_first_seen_at
        if age >= FINAL_DEGRADED_QUORUM_WAIT:
            return len(devices) >= 2
        if age >= FINAL_ALL_DEVICE_WAIT:
            return len(devices) >= 3
        return False

    def cleanup_action(
        self,
        device: str,
        state: dict[str, Any],
        *,
        allow_unknown_recovery: bool = True,
        allow_game_table_exit: bool = False,
    ) -> bool:
        actions = state.get("actions") or {}
        image = self.frame_image(device, state)
        # The exit dialog can resemble several generic hall notices. Its dark
        # full-screen overlay and paired buttons are the stronger state guard,
        # so resolve it before acting on broad perception labels.
        if image is not None and has_exit_to_lobby_dialog(image):
            return self.tap(
                device, EXIT_TO_LOBBY_CONFIRM_POINT, "confirm-return-lobby",
            )
        if actions.get("promotion_popup") or actions.get("welfare_popup"):
            # Marketing overlays are deliberately never clicked: their close
            # controls are inconsistent and slower than a clean app restart.
            return self.restart_device(
                device,
                "restart-marketing-popup",
                cooldown=8.0,
            )
        if actions.get("android_home"):
            return self.tap(device, GAME_LAUNCH_POINT, "launch-game")
        if actions.get("login_page"):
            return self.tap(device, LOGIN_WECHAT_POINT, "login-wechat")
        if actions.get("system_settings") or actions.get("permission_dialog"):
            return self.key_back(device, "android-back")
        if actions.get("permission_guidance"):
            return self.tap(
                device, PERMISSION_GUIDANCE_POINT, "permission-guidance",
            )
        if actions.get("room_not_found_popup"):
            return self.tap(
                device, ROOM_ERROR_CONFIRM_POINT, "confirm-room-error",
            )
        if actions.get("announcement_popup"):
            return self.tap(device, ANNOUNCEMENT_CLOSE_POINT, "close-announcement")
        if actions.get("final_score"):
            return self.tap(device, FINAL_BACK_POINT, "leave-final-score")
        if actions.get("player_info_popup"):
            return self.tap(device, PLAYER_INFO_CLOSE_POINT, "close-player-info")
        if actions.get("beans_popup"):
            return self.tap(device, BEANS_CLOSE_POINT, "close-beans")
        if actions.get("room_number_input"):
            return self.tap(device, ROOM_INPUT_CLOSE_POINT, "close-room-input")
        if actions.get("center_popup_confirm"):
            return self.tap(device, POPUP_CONFIRM_POINT, "confirm-notice")
        if actions.get("game_selector_page") or actions.get("room_settings_page"):
            return self.tap(device, GAME_SELECTOR_BACK_POINT, "creation-back")
        if actions.get("friend_room_page"):
            return self.tap(device, FRIEND_CLOSE_POINT, "friend-room-close")
        if image is not None and has_share_overlay(image):
            return self.tap(
                device,
                SHARE_OVERLAY_DISMISS_POINT,
                "close-share-overlay",
            )
        if allow_game_table_exit and actions.get("game_table"):
            if device in self.restart_exit_requested_at:
                return False
            if self.key_back(device, "request-exit-room"):
                self.restart_exit_requested_at[device] = time.time()
                return True
            return False
        if not allow_unknown_recovery:
            return False
        if self.locked(device, "unknown-page-back"):
            return False
        attempts = self.unknown_attempts.get(device, 0) + 1
        self.unknown_attempts[device] = attempts
        if attempts <= 5:
            return self.tap(device, GENERIC_BACK_POINT, "unknown-page-back")
        if self.locked(device, "restart-game", cooldown=8.0):
            return False
        if not self.dry_run:
            self.adb(device, "shell", "am", "force-stop", "com.wm.gamehall")
            self.adb(
                device, "shell", "monkey", "-p", "com.wm.gamehall",
                "-c", "android.intent.category.LAUNCHER", "1",
            )
        self.unknown_attempts[device] = 0
        self.record_action(device, "restart-game")
        return True

    def create_action(self, states: dict[str, Any]) -> None:
        state = states[self.host]
        actions = state.get("actions") or {}
        if any(actions.get(name) for name in (
            "android_home", "system_settings", "permission_dialog",
            "permission_guidance", "announcement_popup", "promotion_popup",
            "room_not_found_popup",
            "player_info_popup", "welfare_popup", "beans_popup",
            "center_popup_confirm",
        )):
            self.cleanup_action(
                self.host,
                state,
                allow_unknown_recovery=False,
            )
            return
        if actions.get("lobby"):
            self.tap(self.host, LOBBY_FRIEND_POINT, "open-friend-room")
            return
        if actions.get("friend_room_page"):
            self.tap(self.host, FRIEND_CREATE_POINT, "open-create-room")
            return
        if actions.get("game_selector_page"):
            self.tap(self.host, PENGHU_GAME_POINT, "select-penghu")
            return
        if actions.get("room_settings_page"):
            image = self.frame_image(self.host, state)
            if image is None:
                return
            if not rounds_selected(image, self.rounds):
                self.tap(
                    self.host,
                    ROOM_ROUND_POINTS[self.rounds],
                    f"select-{self.rounds}-rounds",
                )
            else:
                self.tap(self.host, ROOM_CREATE_POINT, "create-room")
            return
        if actions.get("create_room_success"):
            image = self.frame_image(self.host, state, fresh=True)
            if image is None:
                return
            result = read_room_number_image(image)
            code = result.get("code")
            if not code:
                self.last_action = (
                    f"{self.host}: room OCR review {result.get('candidate')} "
                    f"confidence={result.get('confidence')}"
                )
                return
            self.room_code = code
            self.tap(self.host, ROOM_SUCCESS_ENTER_POINT, "enter-created-room")
            self.stage = "joining"
            return
        previous = self.last_actions.get(self.host)
        if (
            previous is not None
            and time.time() - previous[1] < CREATE_TRANSITION_GRACE
        ):
            return
        self.restart_all_games()

    def join_actions(self, states: dict[str, Any]) -> None:
        if not self.room_code:
            self.stage = "creating"
            return
        host_actions = states[self.host].get("actions") or {}
        if host_actions.get("create_room_success"):
            self.tap(self.host, ROOM_SUCCESS_ENTER_POINT, "enter-created-room")
        host_image = self.frame_image(self.host, states[self.host])
        if host_image is not None and has_share_overlay(host_image):
            self.tap(
                self.host,
                SHARE_OVERLAY_DISMISS_POINT,
                "close-share-overlay",
            )
        for device in self.clients:
            state = states[device]
            actions = state.get("actions") or {}
            if actions.get("room_not_found_popup"):
                failures = self.room_error_counts.get(device, 0) + 1
                self.room_error_counts[device] = failures
                self.tap(
                    device, ROOM_ERROR_CONFIRM_POINT, "confirm-room-error",
                )
                if failures >= 2 and not self.dry_run:
                    time.sleep(0.35)
                    self.restart_device(device, "restart-after-room-error")
                    self.join_submitted_at.pop(device, None)
                    self.room_error_counts[device] = 0
                continue
            submitted_age = (
                time.time() - self.join_submitted_at.get(device, 0.0)
            )
            if client_is_in_room(state):
                continue
            # Orientation changes and loading frames immediately after the
            # sixth digit are noisy. Observe through that bounded transition
            # instead of interpreting a transient page as settings/home.
            if (
                device in self.join_submitted_at
                and submitted_age < JOIN_TRANSITION_GRACE
            ):
                continue
            image = self.frame_image(device, state)
            if image is not None and has_exit_to_lobby_dialog(image):
                self.tap(
                    device,
                    EXIT_TO_LOBBY_CONFIRM_POINT,
                    "confirm-return-lobby",
                )
                continue
            if any(actions.get(name) for name in (
                "android_home", "system_settings", "permission_dialog",
                "permission_guidance", "announcement_popup", "promotion_popup",
                "room_not_found_popup",
                "player_info_popup", "welfare_popup", "beans_popup",
                "center_popup_confirm", "update_prompt", "login_page",
            )):
                handled = self.cleanup_action(
                    device,
                    state,
                    allow_unknown_recovery=False,
                )
                if (
                    not handled
                    and time.time()
                    - self.device_restarted_at.get(device, 0.0)
                    >= CLIENT_LAUNCH_GRACE
                ):
                    self.restart_device(device, "restart-blocked-client")
                continue
            if actions.get("lobby"):
                self.tap(device, LOBBY_JOIN_POINT, "open-room-input")
                continue
            if actions.get("room_number_input"):
                label = f"enter-room-{self.room_code}"
                if self.locked(device, label, cooldown=12.0):
                    continue
                if not self.dry_run:
                    for point in room_keypad_commands(self.room_code):
                        self.adb(
                            device, "shell", "input", "mouse", "tap",
                            str(point[0]), str(point[1]),
                        )
                        time.sleep(0.10)
                self.record_action(device, label)
                self.join_submitted_at[device] = time.time()
                continue
            if not client_is_in_room(state):
                if (
                    time.time() - self.device_restarted_at.get(device, 0.0)
                    < CLIENT_LAUNCH_GRACE
                ):
                    continue
                self.restart_device(device, "restart-unknown-client")

        in_room = []
        for state in states.values():
            in_room.append(client_is_in_room(state))
        if all(in_room):
            if not self.archive_start_evidence(states):
                return
            self.stage = "monitoring"
            self.room_started_at = time.time()
            self.reset_final_tracking()
            self.last_action = f"room {self.room_code} started"
            print(f"{time.strftime('%H:%M:%S')} {self.last_action}", flush=True)

    def step(self, payload: dict[str, Any]) -> None:
        states = payload.get("devices") or {}
        if any(device not in states for device in DEVICES):
            return
        final_devices = {
            device
            for device, state in states.items()
            if bool((state.get("actions") or {}).get("final_score"))
        }
        if final_devices:
            if self.final_first_seen_at is None:
                self.final_first_seen_at = time.time()
            self.final_detected_devices.update(final_devices)
        self.save_final_frames(states)
        if self.stage == "monitoring":
            if self.final_evidence_ready(time.time()):
                self.final_consensus_frames += 1
            else:
                self.final_consensus_frames = 0
            if (
                self.final_consensus_frames
                >= FINAL_CONSENSUS_REQUIRED_FRAMES
            ):
                self.last_finished_room_counted = self.count_current_room
                if self.count_current_room:
                    self.completed_rooms += 1
                    self.last_action = (
                        f"room {self.room_code or 'unknown'} finished "
                        f"({self.completed_rooms}/{self.max_rooms or 'unlimited'})"
                    )
                else:
                    self.last_action = (
                        f"uncounted room {self.room_code or 'unknown'} finished; "
                        f"completed remains {self.completed_rooms}/"
                        f"{self.max_rooms or 'unlimited'}"
                    )
                if (
                    self.count_current_room
                    and self.max_rooms
                    and self.completed_rooms >= self.max_rooms
                ):
                    self.stage = "complete"
                else:
                    self.stage = "cleanup"
            return

        if self.stage == "cleanup":
            self.restart_all_games()
            return

        if self.stage == "restarting":
            all_lobby = all(
                (state.get("actions") or {}).get("lobby")
                for state in states.values()
            )
            if all_lobby:
                self.lobby_consensus_frames += 1
            else:
                self.lobby_consensus_frames = 0
            if self.lobby_consensus_frames >= 2:
                self.stage = "creating"
                self.room_code = None
                self.count_current_room = True
                self.lobby_consensus_frames = 0
                self.reset_final_tracking()
                self.unknown_attempts.clear()
                self.restart_exit_requested_at.clear()
                self.join_submitted_at.clear()
                self.last_action = "all devices restarted into clean lobby"
                return
            now = time.time()
            for device, state in states.items():
                actions = state.get("actions") or {}
                if actions.get("lobby"):
                    continue
                handled = self.cleanup_action(
                    device,
                    state,
                    allow_unknown_recovery=False,
                    allow_game_table_exit=True,
                )
                if handled:
                    continue
                restarted_at = self.device_restarted_at.get(
                    device,
                    self.restart_requested_at,
                )
                restarted_at = max(
                    restarted_at,
                    self.restart_exit_requested_at.get(device, 0.0),
                )
                if now - restarted_at >= CLIENT_LAUNCH_GRACE:
                    self.restart_device(
                        device,
                        "restart-stalled-device",
                        cooldown=CLIENT_LAUNCH_GRACE,
                    )
            return

        if self.stage == "creating":
            self.create_action(states)
            return
        if self.stage == "verifying":
            if self.archive_start_evidence(states):
                self.stage = "monitoring"
                self.room_started_at = time.time()
                self.reset_final_tracking()
                self.last_action = f"room {self.room_code} formally verified"
            return
        if self.stage == "joining":
            self.join_actions(states)
            return


def guarded_step(manager: RoomManager, payload: dict[str, Any]) -> bool:
    """Advance the room lifecycle only while a valid action lease is active."""
    if not actions_allowed():
        manager.last_action = "actions frozen; observing"
        return False
    manager.step(payload)
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", choices=tuple(DEVICES), default="V1-4")
    parser.add_argument("--rounds", choices=tuple(ROOM_ROUND_POINTS), type=int, default=8)
    parser.add_argument("--poll", type=float, default=0.3)
    parser.add_argument("--seconds", type=float, default=43200.0)
    parser.add_argument("--max-rooms", type=int, default=0)
    parser.add_argument("--completed-rooms", type=int, default=0)
    parser.add_argument(
        "--strategy-target",
        choices=tuple(DEVICES),
        default=DEFAULT_STRATEGY_TARGET,
    )
    parser.add_argument("--start-now", action="store_true")
    parser.add_argument("--room-code")
    parser.add_argument("--monitor-existing-room", action="store_true")
    parser.add_argument("--uncounted-current-room", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--formal-evidence", action="store_true")
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()

    manager = RoomManager(
        host=args.host,
        rounds=args.rounds,
        dry_run=args.dry_run,
        start_now=args.start_now,
        max_rooms=args.max_rooms,
        strategy_target=args.strategy_target,
        formal_evidence=args.formal_evidence,
        run_dir=args.run_dir,
    )
    manager.completed_rooms = max(0, args.completed_rooms)
    if args.monitor_existing_room and not args.room_code:
        parser.error("--monitor-existing-room requires --room-code")
    if args.uncounted_current_room and not args.monitor_existing_room:
        parser.error(
            "--uncounted-current-room requires --monitor-existing-room"
        )
    if args.room_code:
        if args.monitor_existing_room:
            manager.monitor_existing_room(
                args.room_code,
                count_room=not args.uncounted_current_room,
            )
        else:
            room_keypad_commands(args.room_code)
            manager.room_code = args.room_code
            manager.stage = "joining"
            now = time.time()
            manager.device_restarted_at.update(
                {device: now for device in manager.clients}
            )
    started = time.time()
    while time.time() - started < args.seconds:
        payload = manager.load_live_state()
        if payload is not None:
            guarded_step(manager, payload)
            manager.write_status(payload.get("devices") or {})
            if manager.stage == "complete":
                print(
                    f"{time.strftime('%H:%M:%S')} completed "
                    f"{manager.completed_rooms} room(s)",
                    flush=True,
                )
                break
        time.sleep(args.poll)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
