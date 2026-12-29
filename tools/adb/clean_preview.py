#!/usr/bin/env python3
"""Capture a clean, read-only frame for the Mayou panel.

Only cleanly completed H.264 streams are decoded. The state becomes
strategy-eligible only after consecutive screenshots agree. This sidecar never
writes commands itself.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.recognize.perception import snapshot_frame
from tools.adb.device_config import DEVICE_NAMES, load_devices
from tools.adb.frame_capture import capture_h264_frame

ADB = ROOT / "tools" / "platform-tools" / "adb.exe"
if not ADB.exists():
    ADB = Path("adb")
PREVIEW_DIR = ROOT / "runtime" / "preview"


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def capture_complete_frame(
    target: str,
    *,
    serial: str,
    output_dir: Path = PREVIEW_DIR,
    adb: Path = ADB,
    timeout: float = 30.0,
) -> Path:
    """Capture a complete H.264 stream and atomically publish its first frame."""
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"{target}.png"
    return capture_h264_frame(
        serial,
        destination,
        timeout=timeout,
        adb_path=adb,
    )


def build_preview_state(target: str, frame: Path) -> dict[str, Any]:
    started = time.perf_counter()
    perception = snapshot_frame(frame, include_hand=True)
    return {
        "schema": "mayou.clean-preview.v1",
        "captured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "target_device": target,
        "frame": str(frame),
        "source": "complete_h264",
        "perception": perception,
        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
    }


def preview_signature(state: dict[str, Any]) -> str:
    perception = state.get("perception") or {}
    hand = perception.get("hand") or {}
    actions = perception.get("actions") or {}
    offered = perception.get("response_offered_tile") or {}
    layouts = perception.get("meld_pile_layouts") or {}
    signals = perception.get("strategy_signals") or {}
    return json.dumps(
        {
            "hand": [item.get("code") for item in hand.get("tiles", [])],
            "top": [item.get("code") for item in hand.get("top", [])],
            "bottom": [item.get("code") for item in hand.get("bottom", [])],
            "hand_count": hand.get("count"),
            "hand_count_is_lower_bound": hand.get("count_is_lower_bound"),
            "screen": perception.get("screen"),
            "actions": sorted(name for name, visible in actions.items() if visible),
            "offered": {
                "visible": offered.get("visible"),
                "code": offered.get("code"),
                "seat": offered.get("seat"),
            },
            "melds": {
                seat: (
                    len((layouts.get(seat) or {}).get("columns", []))
                    if seat == "self"
                    else [{
                        "type": column.get("type_hint"),
                        "slots": column.get("visible_slots"),
                        "tiles": [
                            item.get("code")
                            for item in column.get("visible_tiles", [])
                        ],
                    } for column in (
                        (layouts.get(seat) or {}).get("columns", [])
                    )]
                )
                for seat in ("self", "left", "top", "right")
            },
            "visible_public_counts": signals.get("visible_public_counts", {}),
        },
        ensure_ascii=True,
        sort_keys=True,
    )


def matching_signature_count(
    history: list[str], signature: str, *, window: int = 3,
) -> int:
    """Count recurrences of the current state in a short recent window."""
    history.append(signature)
    del history[:-window]
    return sum(item == signature for item in history)


def capture_preview_once(
    target: str,
    *,
    serial: str,
    output_dir: Path = PREVIEW_DIR,
    adb: Path = ADB,
    publish: bool = True,
) -> dict[str, Any]:
    frame = capture_complete_frame(
        target, serial=serial, output_dir=output_dir, adb=adb,
    )
    state = build_preview_state(target, frame)
    if publish:
        atomic_write_json(output_dir / f"{target}.json", state)
    return state


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=DEVICE_NAMES, default="V1-5")
    parser.add_argument("--poll", type=float, default=0.5)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    serial = load_devices()[args.target]
    last_signature = None
    consecutive_frames = 0
    signature_history: list[str] = []
    while True:
        started = time.monotonic()
        try:
            state = capture_preview_once(
                args.target, serial=serial, publish=False,
            )
            signature = preview_signature(state)
            if signature == last_signature:
                consecutive_frames += 1
            else:
                last_signature = signature
                consecutive_frames = 1
            matching_frames = matching_signature_count(
                signature_history, signature,
            )
            state["stability"] = {
                "consecutive_frames": consecutive_frames,
                "matching_frames": matching_frames,
                "window_size": len(signature_history),
                "review_ready": matching_frames >= 2,
            }
            atomic_write_json(PREVIEW_DIR / f"{args.target}.json", state)
            print(
                f"{state['captured_at']} {args.target} "
                f"preview {state['latency_ms']:.0f}ms",
                flush=True,
            )
        except Exception as exc:
            error = {
                "schema": "mayou.clean-preview.v1",
                "captured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "target_device": args.target,
                "source": "complete_h264",
                "error": str(exc),
            }
            atomic_write_json(PREVIEW_DIR / f"{args.target}.json", error)
            print(f"{args.target} preview error: {exc}", flush=True)
        if args.once:
            return 0
        time.sleep(max(0.0, args.poll - (time.monotonic() - started)))


if __name__ == "__main__":
    raise SystemExit(main())
