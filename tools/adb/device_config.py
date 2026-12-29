"""Shared Redfinger ADB endpoint configuration."""
from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "runtime" / "adb_devices.json"
DEVICE_NAMES = ("V1-4", "V1-5", "V1-6", "V1-7")
DEFAULT_DEVICES = {
    "V1-4": "127.0.0.1:60526",
    "V1-5": "127.0.0.1:60528",
    "V1-6": "127.0.0.1:60529",
    "V1-7": "127.0.0.1:60527",
}
SERIAL_PATTERN = re.compile(r"^127\.0\.0\.1:\d{4,5}$")


def load_devices(path: Path = CONFIG_PATH) -> dict[str, str]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return dict(DEFAULT_DEVICES)
    devices = payload.get("devices", payload)
    if set(devices) != set(DEVICE_NAMES):
        raise ValueError(f"ADB config must contain exactly {DEVICE_NAMES}")
    if any(
        not isinstance(serial, str) or not SERIAL_PATTERN.fullmatch(serial)
        for serial in devices.values()
    ):
        raise ValueError("ADB serials must look like 127.0.0.1:60526")
    return {name: devices[name] for name in DEVICE_NAMES}
