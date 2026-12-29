"""Exercise persistent capture restarts without interacting with the game."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

from tools.adb.device_config import DEVICE_NAMES, load_devices
from tools.adb.process_flags import NO_WINDOW
from tools.adb.stream_capture import StreamCaptureManager


ROOT = Path(__file__).resolve().parents[2]
ADB = ROOT / "tools" / "platform-tools" / "adb.exe"
OPERATION_MODE = ROOT / "runtime" / "operation-mode.json"


def _wait_until(predicate, timeout: float, interval: float = 0.05) -> bool:
    deadline = time.monotonic() + max(0.0, float(timeout))
    while time.monotonic() <= deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


def _screenrecord_pids(serial: str) -> list[str]:
    result = subprocess.run(
        [str(ADB), "-s", serial, "shell", "pidof", "screenrecord"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=2.0,
        creationflags=NO_WINDOW,
        check=False,
        text=True,
    )
    return result.stdout.split()


def _fresh(manager: StreamCaptureManager, device: str, max_age: float) -> bool:
    frame = manager.latest(device)
    return bool(
        frame is not None
        and time.monotonic() - frame.monotonic_time <= max_age
    )


def _write_report(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def run_stress(
    *,
    cycles: int,
    first_frame_timeout: float,
    output: Path,
) -> int:
    mode = json.loads(OPERATION_MODE.read_text(encoding="utf-8"))
    if not mode.get("actions_frozen"):
        raise RuntimeError("capture stress requires actions_frozen=true")

    devices = load_devices()
    existing = {
        device: _screenrecord_pids(serial)
        for device, serial in devices.items()
    }
    if any(existing.values()):
        raise RuntimeError(
            f"screenrecord already active before stress: {existing}",
        )

    report = {
        "schema": "mayou.stream-restart-stress.v1",
        "started_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "actions_frozen": True,
        "cycles_per_device": cycles,
        "first_frame_timeout_seconds": first_frame_timeout,
        "devices": devices,
        "attempts": [],
        "failures": [],
        "success": False,
    }
    manager = StreamCaptureManager(
        devices,
        adb_path=str(ADB),
        target="V1-5",
        target_fps=8.0,
        audit_fps=8.0,
    )
    try:
        manager.start()
        startup_ready = _wait_until(
            lambda: all(
                _fresh(manager, device, 2.0)
                for device in DEVICE_NAMES
            ),
            timeout=first_frame_timeout,
        )
        if not startup_ready:
            raise RuntimeError("four-stream startup did not become fresh")

        for cycle in range(1, cycles + 1):
            for device in DEVICE_NAMES:
                before = manager.latest(device)
                before_id = before.frame_id if before is not None else -1
                started = time.monotonic()
                if not manager.restart(device):
                    raise RuntimeError(
                        f"{device} restart {cycle} was refused",
                    )
                fresh = _wait_until(
                    lambda: bool(
                        manager.latest(device) is not None
                        and manager.latest(device).frame_id > before_id
                        and all(
                            _fresh(manager, other, 2.0)
                            for other in DEVICE_NAMES
                        )
                    ),
                    timeout=first_frame_timeout,
                )
                elapsed_ms = round(
                    (time.monotonic() - started) * 1000,
                    1,
                )
                pids = {
                    name: _screenrecord_pids(serial)
                    for name, serial in devices.items()
                }
                health = manager.health()[device]
                attempt = {
                    "cycle": cycle,
                    "device": device,
                    "fresh": fresh,
                    "first_frame_ms": elapsed_ms,
                    "remote_encoder_counts": {
                        name: len(values)
                        for name, values in pids.items()
                    },
                    "thread_alive": health.get("thread_alive"),
                    "local_stop_timeouts": health.get(
                        "local_stop_timeouts",
                    ),
                    "remote_stop_timeouts": health.get(
                        "remote_stop_timeouts",
                    ),
                    "last_error": health.get("last_error"),
                }
                report["attempts"].append(attempt)
                if not fresh:
                    raise RuntimeError(
                        f"{device} restart {cycle} missed first-frame SLA",
                    )
                if any(len(values) != 1 for values in pids.values()):
                    raise RuntimeError(
                        f"unexpected remote encoder count: {pids}",
                    )
    except Exception as exc:
        report["failures"].append(repr(exc))
    finally:
        manager.stop()
        released = _wait_until(
            lambda: all(
                not _screenrecord_pids(serial)
                for serial in devices.values()
            ),
            timeout=6.0,
        )
        report["remote_encoders_released"] = released
        if not released:
            report["failures"].append(
                "remote screenrecord remained after manager.stop",
            )
        report["finished_at"] = (
            datetime.now(timezone.utc).astimezone().isoformat()
        )
        report["success"] = not report["failures"]
        _write_report(output, report)
    return 0 if report["success"] else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--first-frame-timeout", type=float, default=8.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("--cycles must be positive")
    return run_stress(
        cycles=args.cycles,
        first_frame_timeout=args.first_frame_timeout,
        output=args.out,
    )


if __name__ == "__main__":
    raise SystemExit(main())
