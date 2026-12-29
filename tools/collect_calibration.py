#!/usr/bin/env python3
"""Passive calibration collector.

Copies the latest controller frames into a dated calibration folder and writes
the corresponding perception JSON. It does not send any phone input.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.recognize.perception import snapshot_frame


DEFAULT_DEVICES = ("V1-4", "V1-5", "V1-6", "V1-7")


def latest_frame(frames_dir: Path, device: str) -> Path | None:
    frames = []
    for frame in frames_dir.glob(f"{device}.*.png"):
        try:
            frames.append((frame.stat().st_mtime, frame))
        except FileNotFoundError:
            # The controller keeps only the newest frames and may rotate one
            # between glob() and stat(). That is expected during live capture.
            continue
    frames.sort(key=lambda item: item[0], reverse=True)
    return frames[0][1] if frames else None


def collect_once(out_dir: Path, seen: set[str], devices: tuple[str, ...]) -> list[dict]:
    frames_dir = ROOT / "runtime" / "frames"
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    collected = []
    for device in devices:
        frame = latest_frame(frames_dir, device)
        if frame is None or str(frame) in seen:
            continue
        seen.add(str(frame))
        try:
            frame_mtime = frame.stat().st_mtime
        except FileNotFoundError:
            seen.discard(str(frame))
            continue
        ts = time.strftime("%Y%m%d-%H%M%S", time.localtime(frame_mtime))
        stem = f"{ts}-{device}-{frame.stem.split('.', 1)[1]}"
        image_out = samples_dir / f"{stem}.png"
        json_out = samples_dir / f"{stem}.json"
        try:
            shutil.copy2(frame, image_out)
        except FileNotFoundError:
            seen.discard(str(frame))
            continue
        data = snapshot_frame(image_out)
        json_out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        summary = {
            "ts": ts,
            "device": device,
            "image": str(image_out),
            "json": str(json_out),
            "screen": data["screen"],
            "hand_count": data["hand"]["count"],
            "actions": [key for key, value in data["actions"].items() if value],
            "hand_avg_confidence": data["quality"]["hand_avg_confidence"],
            "hand_low_confidence": data["quality"]["hand_low_confidence"],
        }
        collected.append(summary)
    return collected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=1800.0)
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--out", default="")
    parser.add_argument("--devices", nargs="*", default=list(DEFAULT_DEVICES))
    args = parser.parse_args()

    out_dir = Path(args.out) if args.out else ROOT / "runtime" / "calibration" / f"live-{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.jsonl"
    seen: set[str] = set()
    deadline = time.time() + args.seconds
    devices = tuple(args.devices)
    print(out_dir, flush=True)
    while time.time() < deadline:
        rows = collect_once(out_dir, seen, devices)
        if rows:
            with summary_path.open("a", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), flush=True)
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
