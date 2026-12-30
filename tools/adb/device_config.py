"""Shared Redfinger ADB endpoint configuration."""
from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "runtime" / "adb_devices.json"
DEVICE_NAMES = ("V1-4", "V1-5", "V1-6", "V1-7")
SINGLE_DEVICE_NAMES = (*DEVICE_NAMES, "V1-9")
DEFAULT_DEVICES = {
    "V1-4": "127.0.0.1:60526",
    "V1-5": "127.0.0.1:60528",
    "V1-6": "127.0.0.1:60529",
    "V1-7": "127.0.0.1:60527",
}
SERIAL_PATTERN = re.compile(r"^127\.0\.0\.1:\d{4,5}$")


def load_target(
    target: str, endpoint: str | None = None, *, path: Path = CONFIG_PATH,
) -> dict[str, str]:
    """Bind just one explicit local tunnel. Never guess from old audit ports."""
    if target not in SINGLE_DEVICE_NAMES:
        raise ValueError("Unknown device")
    if endpoint is None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            endpoint = data.get("devices", data)[target]
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError("请选择本次连接的云手机及本地端口") from exc
    if not isinstance(endpoint, str):
        raise ValueError("Invalid ADB endpoint")
    port = endpoint.removeprefix("127.0.0.1:")
    if not re.fullmatch(r"[0-9]{1,5}", port) or not 1 <= int(port) <= 65535:
        raise ValueError("仅允许 127.0.0.1 上的有效 ADB 端口")
    return {target: f"127.0.0.1:{int(port)}"}


def load_devices(path: Path = CONFIG_PATH) -> dict[str, str]:
    """Legacy four-device development tools only."""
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
