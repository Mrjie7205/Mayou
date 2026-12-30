#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mayou ADB capture and event-guarded input.

Use start_single.bat for the one-device panel. Direct invocation is read-only
unless --development-multi is explicitly requested for the legacy test rig.
"""
import argparse
import ctypes
import os, sys, time, json, re, subprocess, glob, shutil, traceback, threading
from concurrent.futures import ThreadPoolExecutor

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ADB = os.path.join(HERE, "..", "platform-tools", "adb.exe")
if not os.path.exists(ADB):
    ADB = "adb"  # 退回 PATH

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))   # D:\AI Projects\Mayou
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.recognize.perception import action_snapshot, action_snapshot_image
from tools.adb import game_commands
from tools.adb.device_config import SINGLE_DEVICE_NAMES, load_devices, load_target
from tools.adb.process_flags import NO_WINDOW
from tools.adb.stream_capture import StreamCaptureManager

DEVICES = {}
SINGLE_MODE = False

RUNTIME = os.path.join(ROOT, "runtime")
FRAMES = os.path.join(RUNTIME, "frames")
FRAME_HISTORY = 12
CMDS = os.path.join(RUNTIME, "commands")
DONE = os.path.join(CMDS, "done")
STATUS = os.path.join(RUNTIME, "status.json")
LIVE_STATE = os.path.join(RUNTIME, "live_state.json")

CAP_INTERVAL = float(
    os.environ.get("MAYOU_CAPTURE_INTERVAL", "0.30")
)
CAPTURE_TIMEOUT = float(
    os.environ.get("MAYOU_REMOTE_CAPTURE_TIMEOUT", "3.0")
)
CAPTURE_CLEANUP_TIMEOUT = float(
    os.environ.get("MAYOU_REMOTE_CLEANUP_TIMEOUT", "3.0")
)
UNAVAILABLE_BACKOFF = 5.0
CAPTURE_STREAM_SECONDS = 1
FAST_CAPTURE_WINDOW = 5.0
H264_FAILURE_COOLDOWN = 30.0
COMMAND_INTERVAL = 0.05
STREAM_TARGET = os.environ.get("MAYOU_TARGET_DEVICE", "V1-5")
STREAM_TARGET_FPS = float(os.environ.get("MAYOU_TARGET_FPS", "8"))
STREAM_AUDIT_FPS = STREAM_TARGET_FPS
STREAM_STALE_SECONDS = float(
    os.environ.get("MAYOU_STREAM_STALE_SECONDS", "10.0")
)
STREAM_FALLBACK_INTERVAL = float(
    os.environ.get("MAYOU_STREAM_FALLBACK_INTERVAL", "1.0")
)
STREAM_STARTUP_GRACE_SECONDS = float(
    os.environ.get("MAYOU_STREAM_STARTUP_GRACE_SECONDS", "8.0")
)
STREAM_RESTART_INTERVAL = float(
    os.environ.get("MAYOU_STREAM_RESTART_INTERVAL", "15.0")
)
STREAM_ANALYSIS_FPS = max(
    0.5,
    float(os.environ.get("MAYOU_STREAM_ANALYSIS_FPS", "2.0")),
)
OPENING_GUIDE_BURST_MAX_FRAMES = 16
OPENING_GUIDE_BURST_SECONDS = 2.25
STREAM_REMOTE_PNG_FALLBACK = os.environ.get(
    "MAYOU_STREAM_REMOTE_PNG_FALLBACK", "0",
).strip().lower() in {"1", "true", "yes", "on"}
PNG_POLL_INTERVAL = float(
    os.environ.get("MAYOU_PNG_POLL_INTERVAL", "0.75")
)
CAPTURE_BACKEND = os.environ.get(
    "MAYOU_CAPTURE_BACKEND", "persistent_h264",
).strip().lower()
STREAM_DEVICES = tuple(DEVICES)
STREAM_ENABLED = CAPTURE_BACKEND in {
    "h264", "persistent_h264", "persistent_h264_pyav",
}
CONTROLLER_EPOCH = f"{os.getpid()}-{time.time_ns()}"

_H264_FAILURE_UNTIL = {}
_H264_FAILURE_LOCK = threading.Lock()
_CONTROLLER_MUTEX_HANDLE = None
_ACTIVE_STREAM_MANAGER = None
CONTEXTUAL_URGENCIES = {"response", "claim_choice", "bi_choice"}

# Stale game-table actions must never land on a player avatar or the settings
# button. Two popup close buttons intentionally sit in the top-right zone.
PROTECTED_TAP_ZONES = (
    (500, 0, 720, 145),      # top player
    (0, 120, 185, 325),      # left player
    (1090, 250, 1280, 460),  # right player
    (0, 450, 185, 720),      # local player
    (1140, 0, 1280, 130),    # settings / top-right menu
)
PROTECTED_POINT_ALLOWLIST = {
    (1183, 105),  # close player profile
    (1220, 85),   # close promotion popup
}
ACTION_TAP_POINTS = {
    "chi_button": game_commands.CHI_POINT,
    "peng_button": game_commands.PENG_POINT,
    "hu_button": game_commands.HU_POINT,
    "pass_button": game_commands.PASS_POINT,
    "confirm_button": game_commands.CONFIRM_POINT,
    "center_popup_confirm": game_commands.POPUP_CONFIRM_POINT,
    "baojing_confirm": game_commands.BAOJING_CONFIRM_POINT,
    "round_reveal_confirm": game_commands.SUBMIT_SELECTED_POINT,
    "ready": game_commands.READY_POINT,
}
ACTION_DYNAMIC_TAP_ZONES = {
    "chi_choice_popup": (260, 145, 1020, 620),
    "bi_choice_popup": (260, 145, 1020, 620),
}
ACTION_SWIPE_NAMES = {"discard_guide"}
def configure_single(target, endpoint, root):
    """Bind capture and input before starting any threads. Ignore legacy queues."""
    global DEVICES, SINGLE_MODE, STREAM_TARGET, STREAM_DEVICES, STREAM_TARGET_FPS
    global RUNTIME, FRAMES, STATUS, LIVE_STATE, STREAM_REMOTE_PNG_FALLBACK
    DEVICES = load_target(target, endpoint)
    SINGLE_MODE = True
    STREAM_TARGET = target
    STREAM_DEVICES = (target,)
    STREAM_TARGET_FPS = float(os.environ.get("MAYOU_TARGET_FPS", "12"))
    if not 1 <= STREAM_TARGET_FPS <= 30:
        raise ValueError("MAYOU_TARGET_FPS must be between 1 and 30")
    STREAM_REMOTE_PNG_FALLBACK = False
    RUNTIME = os.fspath(root)
    FRAMES = os.path.join(RUNTIME, "frames")
    STATUS = os.path.join(RUNTIME, "status.json")
    LIVE_STATE = os.path.join(RUNTIME, "live_state.json")
    os.makedirs(FRAMES, exist_ok=True)


def analysis_rate(urgency, *, pending=False):
    if pending or urgency in {"response", "claim_choice", "bi_choice"}:
        return 12
    if urgency in {"discard", "discard_confirm"}:
        return 10
    return 2 if urgency in {"navigation", "terminal"} else 4


def run(args, timeout=30, binary=False):
    try:
        p = subprocess.run(
            [ADB] + args,
            capture_output=True,
            timeout=timeout,
            creationflags=NO_WINDOW,
        )
        out = p.stdout if binary else p.stdout.decode("utf-8", "replace")
        err = p.stderr.decode("utf-8", "replace")
        return p.returncode, out, err
    except Exception as e:
        return -1, (b"" if binary else ""), f"EXC {e}"


def adb_dev(name, args, **kw):
    serial = DEVICES[name]
    if SINGLE_MODE and args[:2] == ["shell", "input"]:
        kw.setdefault("timeout", 4)
    return run(["-s", serial] + args, **kw)


def connect_all():
    res = {}
    for name, serial in DEVICES.items():
        code, out, err = run(["connect", serial], timeout=20)
        res[name] = (out + err).strip()
    return res


def wm_size(name):
    code, out, err = adb_dev(name, ["shell", "wm", "size"])
    return out.strip() or err.strip()


def protected_tap_reason(x, y):
    """Return a reason when a command could open profile/settings UI."""
    point = (int(x), int(y))
    if point in PROTECTED_POINT_ALLOWLIST:
        return None
    for x1, y1, x2, y2 in PROTECTED_TAP_ZONES:
        if x1 <= point[0] <= x2 and y1 <= point[1] <= y2:
            return "protected profile/settings zone"
    return None


def current_action_visible(
    name, action, *, expected_event_id=None, max_age=30.0,
):
    try:
        if time.time() - os.path.getmtime(LIVE_STATE) > max_age:
            return False
        with open(LIVE_STATE, "r", encoding="utf-8") as stream:
            state = json.load(stream)
        device_state = state.get("devices", {}).get(name, {})
        if SINGLE_MODE and (
            state.get("controller_epoch") != CONTROLLER_EPOCH
            or not device_state.get("strategy_eligible")
            or (device_state.get("capture") or {}).get("stale", True)
            or not 0 <= time.time() - float(device_state.get("frame_captured_at_epoch", 0)) <= 1.5
        ):
            return False
        if (
            expected_event_id is not None
            and device_state.get(
                "action_event_id", state.get("event_id"),
            ) != int(expected_event_id)
        ):
            return False
        return bool(device_state.get("actions", {}).get(action))
    except (OSError, ValueError, TypeError):
        return False


def _write_frame(name, sequence, frame):
    seq = sequence if sequence is not None else int(time.time() * 1000)
    dst = os.path.join(FRAMES, "%s.%d.png" % (name, seq))
    tmp = dst + ".tmp"
    ok, encoded = cv2.imencode(
        ".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 0],
    )
    if not ok:
        return False, "cv2.imencode failed"
    with open(tmp, "wb") as stream:
        stream.write(encoded.tobytes())
    os.replace(tmp, dst)
    olds = sorted(glob.glob(os.path.join(FRAMES, name + ".*.png")))
    history_limit = 48 if name == STREAM_TARGET else FRAME_HISTORY
    for old_fp in olds[:-history_limit]:
        try:
            os.remove(old_fp)
        except OSError:
            pass
    return True, os.path.getsize(dst)


def _write_png_payload(name, sequence, payload):
    if not payload.startswith(b"\x89PNG\r\n\x1a\n"):
        return False, "capture payload was not a PNG"
    seq = sequence if sequence is not None else int(time.time() * 1000)
    dst = os.path.join(FRAMES, "%s.%d.png" % (name, seq))
    tmp = dst + ".tmp"
    with open(tmp, "wb") as stream:
        stream.write(payload)
    os.replace(tmp, dst)
    olds = sorted(glob.glob(os.path.join(FRAMES, name + ".*.png")))
    for old_fp in olds[:-FRAME_HISTORY]:
        try:
            os.remove(old_fp)
        except OSError:
            pass
    return True, len(payload)


def _capture_exec_out_png(name, sequence):
    """Capture one complete, short-lived PNG with identical semantics."""
    code, payload, err = adb_dev(
        name,
        ["exec-out", "screencap", "-p"],
        timeout=CAPTURE_TIMEOUT,
        binary=True,
    )
    if code != 0:
        return False, (err or "exec-out screencap failed").strip()[:200]
    ok, info = _write_png_payload(name, sequence, payload)
    if not ok:
        return False, str(info)
    return True, f"uniform-exec-out-png:{info}"


def _decode_h264(payload, name, sequence):
    seq = sequence if sequence is not None else int(time.time() * 1000)
    raw = os.path.join(FRAMES, "%s.%d.h264.tmp" % (name, seq))
    try:
        with open(raw, "wb") as stream:
            stream.write(payload)
        video = cv2.VideoCapture(raw)
        frame = None
        decoded = 0
        while decoded < 120:
            ok, candidate = video.read()
            if not ok or candidate is None:
                break
            frame = candidate
            decoded += 1
            # screenrecord starts with a complete IDR frame. Later frames in
            # the deliberately truncated sub-second stream can be returned by
            # OpenCV with H.264 concealment smears, so keep the complete keyframe.
            break
        video.release()
        if frame is None:
            return False, "H.264 stream contained no decodable frame"
        return _write_frame(name, sequence, frame)
    finally:
        try:
            os.remove(raw)
        except OSError:
            pass


def _capture_remote_png(name, sequence):
    """Capture through a device-side file when exec-out streaming is unhealthy."""
    seq = sequence if sequence is not None else int(time.time() * 1000)
    dst = os.path.join(FRAMES, "%s.%d.png" % (name, seq))
    tmp = dst + ".remote.tmp"
    remote = f"/sdcard/mayou_controller_{os.getpid()}_{name}.png"
    try:
        code, _out, err = adb_dev(
            name, ["shell", "screencap", "-p", remote],
            timeout=CAPTURE_TIMEOUT,
        )
        if code != 0:
            return False, (err or "remote screencap failed").strip()[:200]
        code, _out, err = adb_dev(
            name, ["pull", remote, tmp], timeout=CAPTURE_TIMEOUT,
        )
        if code != 0 or not os.path.exists(tmp):
            return False, (err or "remote screenshot pull failed").strip()[:200]
        with open(tmp, "rb") as stream:
            header = stream.read(8)
        if header != b"\x89PNG\r\n\x1a\n":
            return False, "remote screenshot was not a PNG"
        os.replace(tmp, dst)
        return True, f"remote-png:{os.path.getsize(dst)}"
    finally:
        adb_dev(
            name,
            ["shell", "rm", "-f", remote],
            timeout=CAPTURE_CLEANUP_TIMEOUT,
        )
        try:
            os.remove(tmp)
        except OSError:
            pass


def capture_remote_action_state(name, sequence):
    """Capture and classify one complete PNG when H.264 has gone stale."""
    ok, info = _capture_remote_png(name, sequence)
    if not ok:
        return False, str(info)
    frame_path = os.path.join(FRAMES, f"{name}.{sequence}.png")
    try:
        state = action_snapshot(frame_path)
    except Exception as exc:
        return False, f"remote PNG recognition failed: {exc}"
    captured_at = time.time()
    state.update({
        "frame": frame_path,
        "fallback_frame_id": sequence,
        "frame_captured_at_epoch": captured_at,
        "capture_backend": "remote_png_fallback",
        "capture_info": str(info),
    })
    olds = sorted(glob.glob(os.path.join(FRAMES, name + ".*.png")))
    history_limit = 48 if name == STREAM_TARGET else FRAME_HISTORY
    for old_fp in olds[:-history_limit]:
        try:
            os.remove(old_fp)
        except OSError:
            pass
    return True, state


def _should_try_h264(name, now=None):
    now = time.monotonic() if now is None else float(now)
    with _H264_FAILURE_LOCK:
        return now >= _H264_FAILURE_UNTIL.get(name, 0.0)


def _record_h264_failure(name, now=None):
    now = time.monotonic() if now is None else float(now)
    with _H264_FAILURE_LOCK:
        _H264_FAILURE_UNTIL[name] = now + H264_FAILURE_COOLDOWN


def _record_h264_success(name):
    with _H264_FAILURE_LOCK:
        _H264_FAILURE_UNTIL.pop(name, None)


def _complete_h264_stream(returncode, payload):
    """Reject a timed-out screenrecord stream even if OpenCV can conceal it."""
    return returncode == 0 and bool(payload)


def capture(name, sequence=None):
    return _capture_exec_out_png(name, sequence)


def exec_line(line):
    parts = line.split()
    if not parts:
        return "empty"
    op = parts[0].lower()
    if SINGLE_MODE and op not in {
        "tapactioneventfast", "tapchoiceeventfast", "swipeactionfast",
    }:
        return "blocked: single-device event commands only"
    if op == "wait":
        delay_ms = max(0, int(parts[1])) if len(parts) > 1 else 0
        time.sleep(delay_ms / 1000.0)
        return f"wait {delay_ms}ms"
    if op in ("#", "rem"):
        return "comment"
    name = parts[1] if len(parts) > 1 else ""
    if SINGLE_MODE and name != STREAM_TARGET:
        return "blocked: single-device event commands only"
    names = list(DEVICES) if name == "all" else [name]
    out_all = []
    for nm in names:
        if nm not in DEVICES:
            out_all.append(f"{nm}: unknown device")
            continue
        if op in ("tapaction", "tapactionfast", "tapactioneventfast"):
            action = parts[2]
            event_id = (
                int(parts[3])
                if op == "tapactioneventfast" else None
            )
            point_index = 4 if event_id is not None else 3
            x, y = parts[point_index], parts[point_index + 1]
            expected = ACTION_TAP_POINTS.get(action)
            if expected != (int(x), int(y)):
                out_all.append(
                    f"{nm} {op} {action} {x},{y} blocked: "
                    "unregistered action point"
                )
                continue
            if not current_action_visible(
                nm,
                action,
                expected_event_id=event_id,
            ):
                out_all.append(
                    f"{nm} {op} {action} {x},{y} blocked: "
                    "action event is not current"
                )
                continue
            c, o, e = adb_dev(
                nm, ["shell", "input", "mouse", "tap", x, y],
            )
            out_all.append(
                f"{nm} {op} {action} {x},{y} rc={c} {e.strip()}"
            )
            if op == "tapaction":
                capture(nm)
        elif op == "tapchoiceeventfast":
            action = parts[2]
            event_id = int(parts[3])
            x, y = int(parts[4]), int(parts[5])
            zone = ACTION_DYNAMIC_TAP_ZONES.get(action)
            if (
                zone is None
                or not (
                    zone[0] <= x <= zone[2]
                    and zone[1] <= y <= zone[3]
                )
            ):
                out_all.append(
                    f"{nm} {op} {action} {x},{y} blocked: "
                    "unregistered choice point"
                )
                continue
            if not current_action_visible(
                nm,
                action,
                expected_event_id=event_id,
            ):
                out_all.append(
                    f"{nm} {op} {action} event={event_id} "
                    "blocked: action event is not current"
                )
                continue
            c, o, e = adb_dev(
                nm,
                ["shell", "input", "mouse", "tap", str(x), str(y)],
            )
            out_all.append(
                f"{nm} {op} {action} event={event_id} "
                f"{x},{y} rc={c} {e.strip()}"
            )
        elif op == "swipeactionfast":
            action = parts[2]
            event_id = int(parts[3])
            a = parts[4:9]
            if action not in ACTION_SWIPE_NAMES:
                out_all.append(
                    f"{nm} {op} {action} blocked: unregistered action"
                )
                continue
            x1, y1, x2, y2 = (int(value) for value in a[:4])
            duration = int(a[4]) if len(a) > 4 else 300
            if not (
                200 <= x1 <= 950
                and 610 <= y1 <= 710
                and 200 <= x2 <= 950
                and 300 <= y2 <= 470
                and 100 <= duration <= 800
            ):
                out_all.append(
                    f"{nm} {op} {action} blocked: "
                    "unregistered discard gesture"
                )
                continue
            if not current_action_visible(
                nm,
                action,
                expected_event_id=event_id,
            ):
                out_all.append(
                    f"{nm} {op} {action} event={event_id} blocked: "
                    "action event is not current"
                )
                continue
            c, o, e = adb_dev(
                nm,
                ["shell", "input", "mouse", "swipe"] + a,
            )
            out_all.append(
                f"{nm} {op} {action} event={event_id} "
                f"{' '.join(a)} rc={c} {e.strip()}"
            )
        elif op == "tap":
            x, y = parts[2], parts[3]
            reason = protected_tap_reason(x, y)
            if reason:
                out_all.append(f"{nm} tap {x},{y} blocked: {reason}")
                continue
            c, o, e = adb_dev(nm, ["shell", "input", "mouse", "tap", x, y])
            out_all.append(f"{nm} tap {x},{y} rc={c} {e.strip()}")
            capture(nm)
        elif op == "tapfast":
            x, y = parts[2], parts[3]
            reason = protected_tap_reason(x, y)
            if reason:
                out_all.append(f"{nm} tapfast {x},{y} blocked: {reason}")
                continue
            c, o, e = adb_dev(nm, ["shell", "input", "mouse", "tap", x, y])
            out_all.append(f"{nm} tapfast {x},{y} rc={c} {e.strip()}")
        elif op == "swipe":
            a = parts[2:7]
            reason = protected_tap_reason(a[0], a[1])
            if reason:
                out_all.append(
                    f"{nm} swipe {' '.join(a)} blocked: {reason}"
                )
                continue
            c, o, e = adb_dev(nm, ["shell", "input", "mouse", "swipe"] + a)
            out_all.append(f"{nm} swipe {' '.join(a)} rc={c} {e.strip()}")
            capture(nm)
        elif op == "swipefast":
            a = parts[2:7]
            reason = protected_tap_reason(a[0], a[1])
            if reason:
                out_all.append(
                    f"{nm} swipefast {' '.join(a)} blocked: {reason}"
                )
                continue
            c, o, e = adb_dev(nm, ["shell", "input", "mouse", "swipe"] + a)
            out_all.append(f"{nm} swipefast {' '.join(a)} rc={c} {e.strip()}")
        elif op == "drag":
            a = parts[2:7]
            c, o, e = adb_dev(nm, ["shell", "input", "mouse", "draganddrop"] + a)
            out_all.append(f"{nm} drag {' '.join(a)} rc={c} {e.strip()}")
        elif op == "text":
            s = " ".join(parts[2:])
            c, o, e = adb_dev(nm, ["shell", "input", "text", s])
            out_all.append(f"{nm} text rc={c} {e.strip()}")
        elif op == "key":
            k = parts[2]
            c, o, e = adb_dev(nm, ["shell", "input", "keyevent", k])
            out_all.append(f"{nm} key {k} rc={c} {e.strip()}")
        elif op == "wmsize":
            out_all.append(f"{nm} wmsize {wm_size(nm)}")
        elif op == "cap":
            ok, info = capture(nm)
            out_all.append(f"{nm} cap ok={ok} {info}")
        else:
            out_all.append(f"unknown op: {op}")
    return " | ".join(out_all)


def _command_result_accepted(output):
    """Return whether a controller result proves that input was dispatched."""
    normalized = str(output or "")
    lowered = normalized.lower()
    if "blocked:" in lowered or "unknown device" in lowered or "unknown op:" in lowered:
        return False
    return_codes = re.findall(r"\brc=(-?\d+)\b", normalized)
    if return_codes:
        return all(int(code) == 0 for code in return_codes)
    return lowered == "comment" or lowered.startswith("wait ")


COMMAND_RECEIPT_CAPACITY = 128


def _command_receipts_path():
    return os.path.join(os.path.dirname(CMDS), "command-receipts.json")


def _write_command_receipt(command_path, records, *, status, error=None):
    """Publish one acknowledgement in a bounded, controller-owned store."""
    receipt_path = _command_receipts_path()
    basename = os.path.basename(command_path)
    try:
        with open(receipt_path, "r", encoding="utf-8") as handle:
            store = json.load(handle)
    except (OSError, TypeError, ValueError):
        store = {}
    receipts = store.get("receipts") if isinstance(store, dict) else None
    if not isinstance(receipts, dict):
        receipts = {}
    # Re-insertion makes the ordinary dict an insertion-ordered ring without
    # another index or one extra file per command.
    receipts.pop(basename, None)
    receipts[basename] = {
        "command_file": basename,
        "completed_at_epoch": time.time(),
        "status": status,
        "records": records,
        "error": error,
    }
    while len(receipts) > COMMAND_RECEIPT_CAPACITY:
        receipts.pop(next(iter(receipts)))
    payload = {
        "schema": "mayou.controller-command-receipts.v1",
        "updated_at_epoch": time.time(),
        "capacity": COMMAND_RECEIPT_CAPACITY,
        "receipts": receipts,
    }
    os.makedirs(os.path.dirname(receipt_path), exist_ok=True)
    temporary = receipt_path + f".{os.getpid()}.tmp"
    with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, receipt_path)


def process_commands():
    files = sorted(glob.glob(os.path.join(CMDS, "*.cmd")))
    for fp in files:
        try:
            with open(fp, "r", encoding="utf-8") as f:
                lines = f.read().splitlines()
        except PermissionError:
            # A producer, antivirus scanner, or indexer can briefly hold a
            # newly renamed file on Windows. Keep it queued for the next poll.
            continue
        except Exception:
            with open(
                os.path.join(DONE, os.path.basename(fp) + ".err"),
                "w",
                encoding="utf-8",
            ) as f:
                f.write(traceback.format_exc())
            try:
                os.remove(fp)
            except OSError:
                pass
            continue
        try:
            records = []
            for line in lines:
                if not line.strip():
                    continue
                output = exec_line(line)
                records.append({
                    "command": line,
                    "output": output,
                    "accepted": _command_result_accepted(output),
                })
            results = [record["output"] for record in records]
            receipt_status = (
                "accepted"
                if records and all(record["accepted"] for record in records)
                else "rejected"
            )
            with open(os.path.join(DONE, os.path.basename(fp) + ".out"), "w", encoding="utf-8") as f:
                f.write("\n".join(results))
            shutil.move(fp, os.path.join(DONE, os.path.basename(fp)))
            # Publish the acknowledgement only after the command file itself
            # has been retired. A crash can then lose an acknowledgement, but
            # can never acknowledge a command that may be executed again.
            _write_command_receipt(
                fp,
                records,
                status=receipt_status,
            )
        except Exception as e:
            try:
                _write_command_receipt(
                    fp,
                    [],
                    status="error",
                    error=f"{type(e).__name__}: {e}",
                )
            except Exception:
                pass
            with open(os.path.join(DONE, os.path.basename(fp) + ".err"), "w", encoding="utf-8") as f:
                f.write(traceback.format_exc())
            try:
                os.remove(fp)
            except OSError:
                pass


def command_loop(stop_event):
    """Process taps independently so a slow screenshot cannot stall gameplay."""
    while not stop_event.is_set():
        if os.path.exists(os.path.join(CMDS, "STOP")):
            stop_event.set()
            return
        process_commands()
        stop_event.wait(COMMAND_INTERVAL)


def write_status(extra=None):
    st = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "adb": ADB, "devices": DEVICES}
    if extra:
        st.update(extra)
    tmp = STATUS + ".%d.tmp" % os.getpid()
    for i in range(5):
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(st, f, ensure_ascii=False, indent=2)
            os.replace(tmp, STATUS)
            return
        except PermissionError:
            time.sleep(0.2 * (i + 1))
    print("WARN: status write skipped: permission denied")
    try:
        os.remove(tmp)
    except OSError:
        pass


def build_live_state(
    sequence,
    capture_results,
    *,
    capture_durations_ms=None,
    target=STREAM_TARGET,
):
    capture_durations_ms = capture_durations_ms or {}

    def read_device_state(name):
        frame = os.path.join(FRAMES, f"{name}.{sequence}.png")
        ok = bool(capture_results.get(name, (False, ""))[0])
        capture_info = capture_results.get(name, (False, ""))[1]
        capture_health = {
            "role": "production" if name == target else "baseline",
            "backend": "uniform_exec_out_png",
            "available": ok,
            "stale": not ok,
            "duration_ms": capture_durations_ms.get(name),
            "info": str(capture_info)[:200],
        }
        if not ok or not os.path.exists(frame):
            return name, {
                "frame": frame,
                "urgency": "unavailable",
                "active_actions": [],
                "actions": {},
                "capture_error": str(capture_info)[:200],
                "capture_backend": "uniform_exec_out_png",
                "capture": capture_health,
                "strategy_eligible": False,
            }
        try:
            state = action_snapshot(frame)
        except Exception as exc:
            state = {
                "frame": frame,
                "urgency": "error",
                "active_actions": [],
                "error": str(exc),
            }
        captured_at = os.path.getmtime(frame)
        capture_health["frame_age_seconds"] = max(
            0.0, time.time() - captured_at,
        )
        state.update({
            "frame": frame,
            "frame_captured_at_epoch": captured_at,
            "capture_backend": "uniform_exec_out_png",
            "capture": capture_health,
            "strategy_eligible": bool(name == target),
        })
        return name, state

    with ThreadPoolExecutor(max_workers=len(DEVICES)) as executor:
        devices = dict(executor.map(read_device_state, DEVICES))
    active_devices = []
    for name, state in devices.items():
        if state.get("urgency") not in ("idle", "unavailable"):
            active_devices.append(name)
    all_available = all(
        state.get("capture", {}).get("available")
        for state in devices.values()
    )
    return {
        "schema": "mayou.live-state.v2",
        "controller_epoch": CONTROLLER_EPOCH,
        "captured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "captured_at_epoch": time.time(),
        "sequence": sequence,
        "active_devices": active_devices,
        "devices": devices,
        "capture": {
            "backend": "uniform_exec_out_png",
            "equal_conditions": True,
            "all_available": all_available,
            "interval_seconds": CAP_INTERVAL,
            "timeout_seconds": CAPTURE_TIMEOUT,
            "devices": {
                name: dict(state.get("capture") or {})
                for name, state in devices.items()
            },
        },
        "provenance": {
            "mode": "production_single_view",
            "target_device": target,
            "strategy_input_devices": [target],
            "audit_only_devices": [
                name for name in DEVICES if name != target
            ],
            "strategy_eligible": bool(
                devices.get(target, {}).get("strategy_eligible")
            ),
        },
    }


def build_stream_live_state(
    sequence,
    device_states,
    capture_health,
    *,
    target=STREAM_TARGET,
):
    """Build a state from independently-timed, quality-gated stream frames."""
    devices = {}
    effective_capture_health = {}
    active_devices = []
    now = time.time()
    for name in DEVICES:
        source = dict(device_states.get(name) or {})
        health = dict(capture_health.get(name) or {})
        stream_frame_age = health.get("frame_age_seconds")
        fallback_age = None
        if (
            source.get("capture_backend") == "remote_png_fallback"
            and source.get("frame_captured_at_epoch") is not None
        ):
            fallback_age = max(
                0.0,
                now - float(source["frame_captured_at_epoch"]),
            )
        fallback_fresh = bool(
            fallback_age is not None
            and fallback_age <= max(
                STREAM_STALE_SECONDS,
                STREAM_FALLBACK_INTERVAL * 2.5,
            )
        )
        stream_stale = (
            stream_frame_age is None
            or float(stream_frame_age) >= STREAM_STALE_SECONDS
        )
        stale = stream_stale and not fallback_fresh
        effective_health = dict(health)
        if fallback_fresh:
            effective_health.update({
                "backend": "remote_png_fallback",
                "fallback_active": True,
                "frame_age_seconds": round(float(fallback_age), 3),
                "stream_frame_age_seconds": stream_frame_age,
            })
        else:
            effective_health["fallback_active"] = False
        effective_health["stale"] = stale
        effective_health["available"] = bool(
            health.get("available", True) and not stale
        )
        if stale:
            previous_urgency = source.get("urgency")
            source.update({
                "urgency": "unavailable",
                "active_actions": [],
                "actions": {},
                "capture_error": (
                    health.get("last_error")
                    or "persistent stream has no fresh frame"
                ),
                "last_valid_urgency": previous_urgency,
            })
        source["capture"] = {
            "role": "production" if name == target else "development_audit",
            "stale": stale,
            **effective_health,
        }
        source["strategy_eligible"] = bool(name == target and not stale)
        devices[name] = source
        effective_capture_health[name] = effective_health
        if source.get("urgency") not in ("idle", "unavailable"):
            active_devices.append(name)
    fallback_active = any(
        item.get("fallback_active")
        for item in effective_capture_health.values()
    )
    return {
        "schema": "mayou.live-state.v2",
        "controller_epoch": CONTROLLER_EPOCH,
        "captured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "captured_at_epoch": now,
        "sequence": sequence,
        "target_frame_id": (
            devices.get(target, {}).get("stream_frame_id")
        ),
        "active_devices": active_devices,
        "devices": devices,
        "capture": {
            "backend": (
                "persistent_h264_pyav_with_remote_png_fallback"
                if fallback_active else "persistent_h264_pyav"
            ),
            "equal_conditions": bool(
                not fallback_active
                and all(
                    item.get("backend") == "persistent_h264_pyav"
                    for item in effective_capture_health.values()
                )
                and STREAM_TARGET_FPS == STREAM_AUDIT_FPS
            ),
            "all_available": all(
                item.get("available", False)
                for item in effective_capture_health.values()
            ),
            "target": target,
            "target_fps": STREAM_TARGET_FPS,
            "audit_fps": STREAM_AUDIT_FPS,
            "analysis_fps": STREAM_ANALYSIS_FPS,
            "devices": effective_capture_health,
        },
        "provenance": {
            "mode": "production_single_view",
            "target_device": target,
            "strategy_input_devices": [target],
            "audit_only_devices": [
                name for name in DEVICES if name != target
            ],
            "strategy_eligible": bool(
                devices.get(target, {}).get("strategy_eligible")
            ),
        },
    }


def capture_health_snapshot(manager, device_states, *, now_epoch=None):
    """Merge persistent-stream and complete-PNG capture health."""
    health = manager.health()
    now_epoch = time.time() if now_epoch is None else float(now_epoch)
    for name in DEVICES:
        if name in health:
            continue
        source = dict(device_states.get(name) or {})
        captured_at = source.get("frame_captured_at_epoch")
        age = (
            max(0.0, now_epoch - float(captured_at))
            if captured_at is not None else None
        )
        last_error = source.get("capture_error") or source.get("error")
        health[name] = {
            "backend": "remote_png_poll",
            "available": bool(
                age is not None
                and age <= max(STREAM_STALE_SECONDS, PNG_POLL_INTERVAL * 3)
            ),
            "decoded_frames": 0,
            "published_frames": 0,
            "rejected_frames": 0,
            "reconnects": 0,
            "process_failures": 0,
            "effective_fps_10s": None,
            "p95_gap_ms": None,
            "max_gap_ms": None,
            "frame_age_seconds": round(age, 3) if age is not None else None,
            "last_frame_wall_time": captured_at,
            "last_error": str(last_error)[:300] if last_error else None,
            "last_quality": None,
            "device": name,
            "serial": DEVICES[name],
            "publish_fps": round(1.0 / max(PNG_POLL_INTERVAL, 0.05), 2),
            "ring_frames": 0,
            "thread_alive": False,
        }
    return health


def restart_stale_streams(
    manager,
    stale_names,
    last_restart_attempt,
    *,
    now,
    started_at,
):
    """Restart only stale H.264 workers after a shared startup grace."""
    if now - started_at < STREAM_STARTUP_GRACE_SECONDS:
        return []
    restarted = []
    for name in stale_names:
        if (
            now - last_restart_attempt.get(name, float("-inf"))
            < STREAM_RESTART_INTERVAL
        ):
            continue
        last_restart_attempt[name] = now
        if manager.restart(name):
            restarted.append(name)
    return restarted


def should_analyze_stream_frame(
    stream_frame,
    *,
    last_frame_id,
    last_analysis_at,
    now,
    analysis_fps=STREAM_ANALYSIS_FPS,
):
    """Bound perception work while capture keeps draining at its full rate."""
    if stream_frame is None or stream_frame.frame_id == last_frame_id:
        return False
    interval = 1.0 / max(0.5, float(analysis_fps))
    return float(now) - float(last_analysis_at) >= interval


def update_opening_guide_burst(
    manager,
    device,
    state,
    memory,
    *,
    frame_writer=_write_frame,
):
    """Archive one bounded 8 FPS burst while the tutorial hand moves."""
    actions = state.get("actions") or {}
    current_frame_id = state.get("stream_frame_id")
    if (
        not actions.get("discard_guide")
        or not isinstance(current_frame_id, int)
        or isinstance(current_frame_id, bool)
    ):
        memory.clear()
        state.pop("opening_guide_burst", None)
        return False

    latest = manager.latest(device)
    if latest is None:
        state.pop("opening_guide_burst", None)
        return False
    if not memory:
        start_monotonic = (
            latest.monotonic_time
            if latest.frame_id == current_frame_id
            else time.monotonic()
        )
        memory.update({
            "started_frame_id": current_frame_id,
            "started_monotonic": float(start_monotonic),
            "last_frame_id": current_frame_id - 1,
            "frames": [],
            "complete": False,
        })

    changed = False
    remaining = max(
        0,
        OPENING_GUIDE_BURST_MAX_FRAMES - len(memory["frames"]),
    )
    if remaining and not memory.get("complete"):
        candidates = manager.after(
            device,
            int(memory["last_frame_id"]),
            limit=remaining,
        )
        for frame in candidates:
            elapsed = (
                float(frame.monotonic_time)
                - float(memory["started_monotonic"])
            )
            if elapsed > OPENING_GUIDE_BURST_SECONDS:
                memory["complete"] = True
                break
            frame_path = os.path.join(
                FRAMES, f"{device}.{frame.frame_id}.png",
            )
            if not os.path.exists(frame_path):
                ok, _info = frame_writer(
                    device, frame.frame_id, frame.image,
                )
                if not ok:
                    continue
            memory["frames"].append({
                "frame": frame_path,
                "stream_frame_id": int(frame.frame_id),
                "captured_at_epoch": float(frame.wall_time),
                "offset_ms": round(max(0.0, elapsed) * 1000.0, 1),
            })
            memory["last_frame_id"] = int(frame.frame_id)
            changed = True
            if len(memory["frames"]) >= OPENING_GUIDE_BURST_MAX_FRAMES:
                memory["complete"] = True
                break

    latest_elapsed = (
        float(latest.monotonic_time)
        - float(memory["started_monotonic"])
    )
    if latest_elapsed > OPENING_GUIDE_BURST_SECONDS:
        memory["complete"] = True
    state["opening_guide_burst"] = {
        "schema": "mayou.opening-guide-burst.v1",
        "controller_epoch": CONTROLLER_EPOCH,
        "controller_action_event_id": memory.get("action_event_id"),
        "started_frame_id": int(memory["started_frame_id"]),
        "max_frames": OPENING_GUIDE_BURST_MAX_FRAMES,
        "window_seconds": OPENING_GUIDE_BURST_SECONDS,
        "complete": bool(memory.get("complete")),
        "frames": list(memory["frames"]),
    }
    return changed


def bind_opening_guide_burst_identity(live_state, device, memory):
    """Bind a burst to exactly one controller action event."""
    state = (live_state.get("devices") or {}).get(device) or {}
    burst = state.get("opening_guide_burst")
    if not isinstance(burst, dict):
        return False
    event_id = state.get("action_event_id")
    if not isinstance(event_id, int) or isinstance(event_id, bool):
        return False
    bound = memory.get("action_event_id")
    if bound is not None and bound != event_id:
        memory.clear()
        state.pop("opening_guide_burst", None)
        return False
    memory["action_event_id"] = event_id
    burst["controller_epoch"] = CONTROLLER_EPOCH
    burst["controller_action_event_id"] = event_id
    return True


class ActionSignatureTracker:
    """Stabilize tile-aware action identities across noisy capture frames."""

    def __init__(self, confirmation_hits=2):
        self.confirmation_hits = max(1, int(confirmation_hits))
        self._base_by_device = {}
        self._context_by_device = {}
        self._candidate_by_device = {}
        self._candidate_hits_by_device = {}

    @staticmethod
    def _base(state):
        return {
            "urgency": state.get("urgency"),
            "active_actions": list(state.get("active_actions", [])),
        }

    @staticmethod
    def _context(state):
        context = state.get("event_context") or {}
        tile = context.get("response_tile")
        seat = context.get("response_seat")
        if not tile:
            return {}
        tile = str(tile)
        return {
            # U/L case recognition can wobble on the same rotated glyph.
            # Rank plus seat is stable enough to separate consecutive turns
            # without creating a second controller event for one response.
            "response_rank": tile[1:] if len(tile) > 1 else tile,
            "response_seat": str(seat) if seat else None,
        }

    def signatures(self, devices):
        payload = {}
        for name, state in devices.items():
            base = self._base(state)
            raw_context = (
                self._context(state)
                if base["urgency"] in CONTEXTUAL_URGENCIES
                else {}
            )
            if base != self._base_by_device.get(name):
                self._base_by_device[name] = base
                self._context_by_device[name] = raw_context
                self._candidate_by_device.pop(name, None)
                self._candidate_hits_by_device.pop(name, None)
            elif raw_context and raw_context != self._context_by_device.get(name, {}):
                if raw_context == self._candidate_by_device.get(name):
                    hits = self._candidate_hits_by_device.get(name, 0) + 1
                else:
                    self._candidate_by_device[name] = raw_context
                    hits = 1
                self._candidate_hits_by_device[name] = hits
                if hits >= self.confirmation_hits:
                    self._context_by_device[name] = raw_context
                    self._candidate_by_device.pop(name, None)
                    self._candidate_hits_by_device.pop(name, None)
            elif raw_context == self._context_by_device.get(name, {}):
                self._candidate_by_device.pop(name, None)
                self._candidate_hits_by_device.pop(name, None)

            payload[name] = {
                **base,
                "event_context": self._context_by_device.get(name, {}),
            }
        return payload

    def signature(self, devices):
        return json.dumps(
            self.signatures(devices),
            ensure_ascii=True,
            sort_keys=True,
        )


class DeviceActionEventTracker:
    """Assign an event identity that changes only with one device's UI."""

    def __init__(self):
        self._event_ids = {}
        self._signatures = {}

    def update(self, devices, signatures):
        changed = []
        for name, state in devices.items():
            signature = json.dumps(
                signatures.get(name, {}),
                ensure_ascii=True,
                sort_keys=True,
            )
            if signature != self._signatures.get(name):
                self._event_ids[name] = self._event_ids.get(name, 0) + 1
                self._signatures[name] = signature
                changed.append(name)
            state["action_event_id"] = self._event_ids.get(name, 0)
        return changed


def write_live_state(payload):
    tmp = LIVE_STATE + f".{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    for attempt in range(20):
        try:
            os.replace(tmp, LIVE_STATE)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05 * (attempt + 1))


def acquire_controller_mutex():
    """Return False when another controller already owns the command queue."""
    global _CONTROLLER_MUTEX_HANDLE
    if os.name != "nt":
        return True
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = (
        ctypes.c_void_p,
        ctypes.c_bool,
        ctypes.c_wchar_p,
    )
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    handle = kernel32.CreateMutexW(
        None,
        False,
        "Local\\MayouAdbController",
    )
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    if ctypes.get_last_error() == 183:
        kernel32.CloseHandle(handle)
        return False
    _CONTROLLER_MUTEX_HANDLE = handle
    return True


def run_stream_capture_loop(stop_event, signature_tracker, *, pending=None):
    """Publish independent stream frames while commands remain responsive."""
    global _ACTIVE_STREAM_MANAGER
    manager = StreamCaptureManager(
        {
            name: DEVICES[name]
            for name in STREAM_DEVICES
        },
        adb_path=ADB,
        target=STREAM_TARGET,
        target_fps=STREAM_TARGET_FPS,
        audit_fps=STREAM_AUDIT_FPS,
    )
    if not manager.available:
        raise RuntimeError("persistent capture requires PyAV")

    last_frame_ids = {}
    last_analysis_at = {}
    device_states = {
        name: {
            "frame": None,
            "urgency": "unavailable",
            "active_actions": [],
            "actions": {},
            "capture_error": "waiting for first persistent stream frame",
        }
        for name in DEVICES
    }
    event_id = 0
    last_action_signature = None
    device_event_tracker = DeviceActionEventTracker()
    last_publish = 0.0
    last_fallback_attempt = {}
    last_restart_attempt = {}
    opening_guide_burst = {}
    started_at = time.monotonic()
    loops = 0
    manager.start()
    _ACTIVE_STREAM_MANAGER = manager
    try:
        while not stop_event.is_set():
            changed_names = []
            loop_now = time.monotonic()
            for name in DEVICES:
                stream_frame = manager.latest(name)
                rate = STREAM_ANALYSIS_FPS
                if SINGLE_MODE:
                    rate = min(STREAM_TARGET_FPS, analysis_rate(
                        device_states[name].get("urgency"),
                        pending=pending is not None and pending(),
                    ))
                if not should_analyze_stream_frame(
                    stream_frame,
                    analysis_fps=rate,
                    last_frame_id=last_frame_ids.get(name),
                    last_analysis_at=last_analysis_at.get(
                        name, float("-inf"),
                    ),
                    now=loop_now,
                ):
                    continue
                frame_path = os.path.join(
                    FRAMES, f"{name}.{stream_frame.frame_id}.png",
                )
                try:
                    ok, info = _write_frame(
                        name, stream_frame.frame_id, stream_frame.image,
                    )
                    if not ok:
                        raise RuntimeError(str(info))
                    state = action_snapshot_image(stream_frame.image, frame_path)
                    state.update({
                        "frame": frame_path,
                        "stream_frame_id": stream_frame.frame_id,
                        "frame_captured_at_epoch": stream_frame.wall_time,
                        "frame_quality": stream_frame.quality.to_dict(),
                    })
                except Exception as exc:
                    state = {
                        "frame": frame_path,
                        "stream_frame_id": stream_frame.frame_id,
                        "frame_captured_at_epoch": stream_frame.wall_time,
                        "urgency": "error",
                        "active_actions": [],
                        "actions": {},
                        "error": str(exc),
                    }
                device_states[name] = state
                last_frame_ids[name] = stream_frame.frame_id
                last_analysis_at[name] = time.monotonic()
                changed_names.append(name)

            target_state = device_states.get(STREAM_TARGET) or {}
            if update_opening_guide_burst(
                manager,
                STREAM_TARGET,
                target_state,
                opening_guide_burst,
            ):
                changed_names.append(STREAM_TARGET)

            now = time.monotonic()
            if changed_names or now - last_publish >= 1.0:
                capture_health = capture_health_snapshot(
                    manager, device_states,
                )
                for health in capture_health.values():
                    health["analysis_fps"] = rate
                stale_names = [
                    name for name, health in capture_health.items()
                    if (
                        health.get("frame_age_seconds") is None
                        or float(health["frame_age_seconds"])
                        >= STREAM_STALE_SECONDS
                    )
                ]
                fallback_names = []
                if STREAM_REMOTE_PNG_FALLBACK:
                    fallback_names = [
                        name for name in DEVICES
                        if (
                            (
                                name not in manager.workers
                                and (
                                    now
                                    - last_fallback_attempt.get(name, 0.0)
                                    >= PNG_POLL_INTERVAL
                                )
                            )
                            or (
                                name in stale_names
                                and (
                                    now
                                    - last_fallback_attempt.get(name, 0.0)
                                    >= STREAM_FALLBACK_INTERVAL
                                )
                            )
                        )
                    ]
                if fallback_names:
                    fallback_sequence = int(time.time() * 1000)
                    for name in fallback_names:
                        last_fallback_attempt[name] = now

                    def capture_fallback(name):
                        operation = lambda: capture_remote_action_state(
                            name, fallback_sequence,
                        )
                        try:
                            result = (
                                manager.recover(name, operation)
                                if name in manager.workers
                                else operation()
                            )
                        except Exception as exc:
                            result = (
                                False,
                                f"fallback capture raised: {exc}",
                            )
                        return name, result

                    with ThreadPoolExecutor(
                        max_workers=len(fallback_names),
                    ) as executor:
                        fallback_results = dict(
                            executor.map(capture_fallback, fallback_names)
                        )
                    fallback_errors = {}
                    for name, (ok, payload) in fallback_results.items():
                        if not ok:
                            fallback_errors[name] = str(payload)[:200]
                            continue
                        device_states[name] = payload
                        changed_names.append(name)
                    # recover() restarts each paused stream even when fallback
                    # recognition raises, so publish the post-recovery health.
                    capture_health = capture_health_snapshot(
                        manager, device_states,
                    )
                    for name, error in fallback_errors.items():
                        capture_health[name]["fallback_error"] = error
                elif stale_names:
                    restarted_names = restart_stale_streams(
                        manager,
                        stale_names,
                        last_restart_attempt,
                        now=now,
                        started_at=started_at,
                    )
                    if restarted_names:
                        capture_health = capture_health_snapshot(
                            manager, device_states,
                        )
                        for name in restarted_names:
                            capture_health[name]["restart_reason"] = (
                                "stale_h264"
                            )
                changed_names = list(dict.fromkeys(changed_names))
                live_state = build_stream_live_state(
                    int(time.time() * 1000),
                    device_states,
                    capture_health,
                    target=STREAM_TARGET,
                )
                action_signatures = signature_tracker.signatures(
                    live_state["devices"],
                )
                action_signature = json.dumps(
                    action_signatures,
                    ensure_ascii=True,
                    sort_keys=True,
                )
                local_event_changes = device_event_tracker.update(
                    live_state["devices"], action_signatures,
                )
                if not bind_opening_guide_burst_identity(
                    live_state,
                    STREAM_TARGET,
                    opening_guide_burst,
                ):
                    target_state.pop("opening_guide_burst", None)
                changed = action_signature != last_action_signature
                if changed:
                    event_id += 1
                    last_action_signature = action_signature
                live_state["event_id"] = event_id
                live_state["changed"] = changed
                live_state["action_event_changed_devices"] = (
                    local_event_changes
                )
                live_state["updated_devices"] = changed_names
                try:
                    write_live_state(live_state)
                except OSError as exc:
                    print("WARN: live state write skipped:", exc)
                loops += 1
                if loops == 1 or loops % 25 == 0:
                    write_status({
                        "state": "running",
                        "loop": loops,
                        "capture_backend": "persistent_h264_pyav",
                        "capture": capture_health,
                    })
                last_publish = now
            stop_event.wait(0.02)
    finally:
        _ACTIVE_STREAM_MANAGER = None
        manager.stop()


def run_uniform_png_capture_loop(stop_event, signature_tracker):
    """Capture all four devices with the same short-lived PNG transport."""
    names = list(DEVICES)
    last_status = 0
    loops = 0
    event_id = 0
    last_action_signature = None
    device_event_tracker = DeviceActionEventTracker()
    while not stop_event.is_set():
        sequence = int(time.time() * 1000)
        def capture_timed(name):
            started = time.monotonic()
            result = capture(name, sequence)
            duration_ms = round(
                (time.monotonic() - started) * 1000.0, 1,
            )
            return result, duration_ms

        with ThreadPoolExecutor(max_workers=len(names)) as executor:
            futures = {
                name: executor.submit(capture_timed, name)
                for name in names
            }
            completed = {
                name: future.result()
                for name, future in futures.items()
            }
        capture_results = {
            name: payload[0] for name, payload in completed.items()
        }
        capture_durations_ms = {
            name: payload[1] for name, payload in completed.items()
        }
        live_state = build_live_state(
            sequence,
            capture_results,
            capture_durations_ms=capture_durations_ms,
        )
        action_signatures = signature_tracker.signatures(
            live_state["devices"],
        )
        action_signature = json.dumps(
            action_signatures,
            ensure_ascii=True,
            sort_keys=True,
        )
        local_event_changes = device_event_tracker.update(
            live_state["devices"], action_signatures,
        )
        changed = action_signature != last_action_signature
        if changed:
            event_id += 1
            last_action_signature = action_signature
        live_state["event_id"] = event_id
        live_state["changed"] = changed
        live_state["action_event_changed_devices"] = local_event_changes
        try:
            write_live_state(live_state)
        except OSError as exc:
            print("WARN: live state write skipped:", exc)
        loops += 1
        now = time.time()
        if now - last_status > 5:
            write_status({
                "state": "running",
                "loop": loops,
                "capture_backend": "uniform_exec_out_png",
                "capture": live_state["capture"],
            })
            last_status = now
        any_capture = any(
            bool(result[0]) for result in capture_results.values()
        )
        stop_event.wait(CAP_INTERVAL if any_capture else UNAVAILABLE_BACKOFF)


def main():
    global DEVICES, STREAM_DEVICES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=SINGLE_DEVICE_NAMES, default=STREAM_TARGET)
    parser.add_argument("--port")
    parser.add_argument("--development-multi", action="store_true")
    args = parser.parse_args()
    if args.development_multi:
        if args.port:
            parser.error("--port cannot be combined with --development-multi")
        DEVICES = load_devices()
        STREAM_DEVICES = tuple(DEVICES)
        for directory in (FRAMES, CMDS, DONE):
            os.makedirs(directory, exist_ok=True)
    else:
        try:
            configure_single(args.target, args.port, RUNTIME)
        except ValueError as error:
            parser.error(str(error))
    if not acquire_controller_mutex():
        print("Mayou controller already running; exit.")
        return 2
    print("Mayou controller starting. ADB =", ADB)
    conn = connect_all()
    sizes = {nm: wm_size(nm) for nm in DEVICES}
    write_status({"connect": conn, "wm_size": sizes, "state": "running"})
    print("connect:", conn)
    print("wm_size:", sizes)
    signature_tracker = ActionSignatureTracker()
    stop_event = threading.Event()
    command_thread = threading.Thread(
        target=command_loop,
        args=(stop_event,),
        name="mayou-command-loop",
        daemon=True,
    )
    if args.development_multi:
        command_thread.start()
    try:
        if STREAM_ENABLED:
            try:
                run_stream_capture_loop(stop_event, signature_tracker)
            except Exception as exc:
                print("ERROR: persistent capture unavailable:", exc)
                write_status({
                    "state": "error",
                    "capture_backend": "persistent_h264_pyav",
                    "stream_error": repr(exc),
                })
                if STREAM_REMOTE_PNG_FALLBACK:
                    run_uniform_png_capture_loop(
                        stop_event, signature_tracker,
                    )
                else:
                    raise
            return 0
        run_uniform_png_capture_loop(stop_event, signature_tracker)
        return 0
    finally:
        stop_event.set()
        if args.development_multi:
            command_thread.join(timeout=2)
        if os.path.exists(os.path.join(CMDS, "STOP")):
            write_status({"state": "stopped"})
            print("STOP found, exit.")


if __name__ == "__main__":
    raise SystemExit(main())
