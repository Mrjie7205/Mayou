"""Short-lived one-phone runtime. The only input source is SingleControl."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from uuid import uuid4

from src.recognize.hand_reader import read_hand_image
from src.recognize.perception import action_snapshot_image
from src.state.operation_mode import (
    actions_allowed,
    read_operation_mode,
    set_operation_mode,
)
from tools.adb import controller
from tools.adb.device_config import ROOT, load_target
from tools.adb.process_flags import NO_WINDOW
from tools.adb.single_control import MAX_AGE, SingleControl


def bridge_command(root: Path, target: str) -> list[str]:
    """Every file, including optional inputs, belongs to this session."""
    v = root / "validation"
    paths = {
        "--live-state": root / "live_state.json",
        "--out": v / "live.json",
        "--metrics": v / "live-metrics.json",
        "--history-dir": v / "live-history",
        "--claim-memory": v / "claim-memory.json",
        "--ledger-dir": root / "ledger",
        "--execution-receipts-dir": v / "execution-receipts",
        "--execution-state": v / "execution-state.json",
        "--display-dir": v / "display",
        "--room-manager-state": root / "room_manager.json",
    }
    cmd = [
        sys.executable,
        "-m",
        "tools.run_validation_bridge",
        "--target",
        target,
        "--strategy-variant",
        "rules_v1",
        "--poll",
        "0.035",
    ]
    for flag, path in paths.items():
        cmd.extend([flag, str(path.resolve())])
    return cmd


def _read(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _current_tile(image, line, code):
    """Re-read the actual bottom slot just before the gesture, even after a lag."""
    x, y = map(int, line.split()[4:6])
    hand = read_hand_image(image)
    for (face, confidence), pos in zip(hand["bottom"], hand["positions"]["bottom"]):
        if (
            face == code
            and confidence >= 0.65
            and not (pos.get("recognition") or {}).get("ambiguous")
            and abs(pos["x"] + pos["w"] / 2 - x) <= 4
            and abs(pos["y"] + pos["h"] / 2 - y) <= 4
        ):
            return True
    return False


class SingleSession:
    def __init__(self, target, serial, *, root=None):
        self.target = target
        self.serial = load_target(target, serial)[target]
        self.root = root or ROOT / "runtime" / "single" / (
            time.strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8]
        )
        self.stopped = threading.Event()
        self._error = ""
        self._worker = None
        self.control = SingleControl(target, self.root, self._dispatch)
        self._freeze("单账号启动，默认观察")

    @property
    def error(self):
        failed = self.control.execution.get("stage") == "failed"
        if failed:
            return (
                self.control.execution.get("failure_reason") or "执行未确认，请重新启动"
            )
        return self._error

    def _freeze(self, reason):
        set_operation_mode(
            "observe",
            actions_frozen=True,
            actor="single_session",
            reason=reason,
            path=self.control.mode_path,
            commands_dir=self.root / "commands",
        )

    def _dispatch(self, line):
        manager = controller._ACTIVE_STREAM_MANAGER
        frame = manager.latest(self.target) if manager else None
        if frame is None or not 0 <= time.time() - frame.wall_time <= MAX_AGE:
            return "blocked: 视频帧已过期"
        # The decoder can have advanced since the strategy frame. Check
        # both the currently visible button and the offered card if known.
        latest = action_snapshot_image(frame.image)
        flag = line.split()[2]
        if flag not in latest["active_actions"]:
            return "blocked: 当前动作窗口已关闭"
        if latest["actions"].get("hu_button") and flag != "hu_button":
            return "blocked: 当前已有胡牌机会"
        offered = latest["event_context"].get("response_tile")
        if (
            offered
            and flag in {"chi_button", "peng_button"}
            and offered != self.control.execution.get("code")
        ):
            return "blocked: 牌桌上的响应牌已变化"
        if line.startswith("swipeactionfast ") and not _current_tile(
            frame.image, line, self.control.execution["code"]
        ):
            return "blocked: 当前实际牌位与推荐不一致"
        mode = read_operation_mode(self.control.mode_path)["mode"]
        if (
            self.stopped.is_set()
            or self.error
            or mode != self.control.authorized_mode
            or (mode == "auto" and not actions_allowed(self.control.mode_path))
            or mode not in {"auto", "step_confirm"}
            or controller.DEVICES != {self.target: self.serial}
        ):
            return "blocked: 操作授权已改变"
        return controller.exec_line(line)

    def start(self):
        if self._worker is not None or self.stopped.is_set():
            raise RuntimeError("请重新打开单账号面板")
        if not controller.acquire_controller_mutex():
            raise RuntimeError("已有控制器正在运行，请先关闭旧控制器")
        controller.configure_single(self.target, self.serial, self.root)
        self._worker = threading.Thread(
            target=self._run, name="single-session", daemon=True
        )
        self._worker.start()

    def _capture(self):
        try:
            controller.run_stream_capture_loop(
                self.stopped,
                controller.ActionSignatureTracker(),
                pending=lambda: self.control.pending,
            )
        except Exception as exc:
            self._error = f"采集已停止，{exc}"
        finally:
            self.stopped.set()

    def _run(self):
        bridge = None
        capture = None
        try:
            self.control.message = "正在连接目标云手机"
            conn = controller.connect_all()
            if self.stopped.is_set():
                return
            code, status, _ = controller.adb_dev(self.target, ["get-state"], timeout=5)
            if code or status.strip() != "device":
                raise RuntimeError(f"请核对本地端口，{conn[self.target]}")
            controller.write_status({"state": "running", "connect": conn})
            self.control.message = "已连接，等待画面和账本"
            with (self.root / "bridge.log").open("wb") as log:
                bridge = subprocess.Popen(
                    bridge_command(self.root, self.target),
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    creationflags=NO_WINDOW,
                )
            capture = threading.Thread(
                target=self._capture, daemon=True, name="single-stream"
            )
            capture.start()
            while not self.stopped.wait(0.035):
                if bridge.poll() is not None:
                    raise RuntimeError("识别进程已退出，请检查会话目录中的 bridge.log")
                state = _read(self.root / "validation" / "live.json")
                live = _read(self.root / "live_state.json")
                self.control.tick(state, live)
        except Exception as exc:
            self._error = f"单账号运行已暂停，{exc}"
        finally:
            self.stopped.set()
            if bridge is not None and bridge.poll() is None:
                bridge.terminate()
                try:
                    bridge.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    bridge.kill()
                    bridge.wait()
            if capture:
                capture.join(timeout=4)
            self._freeze(self.error or "单账号已停止")

    def stop(self):
        self.stopped.set()
        self.control.cancel_approval()
        if self._worker:
            self._worker.join(timeout=6)
        self._freeze("面板已关闭")
