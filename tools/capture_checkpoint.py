#!/usr/bin/env python3
"""Save a synchronized four-device checkpoint for autonomous play sessions."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.recognize.perception import snapshot_frame


DEVICES = ("V1-4", "V1-5", "V1-6", "V1-7")


def synchronized_frames(frames_dir: Path) -> dict[str, Path]:
    by_device: dict[str, dict[str, Path]] = {}
    for device in DEVICES:
        frames = {}
        for path in frames_dir.glob(f"{device}.*.png"):
            parts = path.stem.split(".", 1)
            if len(parts) == 2:
                frames[parts[1]] = path
        if not frames:
            raise FileNotFoundError(f"No controller frame for {device}")
        by_device[device] = frames

    common = set.intersection(*(set(frames) for frames in by_device.values()))
    if not common:
        raise RuntimeError("No synchronized four-device frame sequence available")
    sequence = max(common, key=int)
    return {device: frames[sequence] for device, frames in by_device.items()}


def make_montage(checkpoint: Path) -> Path:
    canvas = Image.new("RGB", (1280, 720), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    for index, device in enumerate(DEVICES):
        image = Image.open(checkpoint / f"{device}.png").convert("RGB")
        image.thumbnail((640, 360))
        x = (index % 2) * 640
        y = (index // 2) * 360
        canvas.paste(image, (x, y))
        draw.rectangle((x, y, x + 82, y + 26), fill="black")
        draw.text((x + 8, y + 6), device, fill="white")
    montage = checkpoint / "montage.png"
    canvas.save(montage)
    return montage


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="checkpoint")
    parser.add_argument("--run", default=time.strftime("run-%Y%m%d"))
    parser.add_argument("--note", default="")
    parser.add_argument("--decision", default="")
    args = parser.parse_args()

    frames_dir = ROOT / "runtime" / "frames"
    run_dir = ROOT / "runtime" / "autonomous" / args.run
    stamp = time.strftime("%Y%m%d-%H%M%S")
    checkpoint = run_dir / f"{args.tag}-{stamp}"
    checkpoint.mkdir(parents=True, exist_ok=True)

    source_frames = synchronized_frames(frames_dir)
    summaries = []
    for device in DEVICES:
        source = source_frames[device]
        image_out = checkpoint / f"{device}.png"
        json_out = checkpoint / f"{device}.json"
        shutil.copy2(source, image_out)
        data = snapshot_frame(image_out)
        json_out.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        summaries.append(
            {
                "device": device,
                "source_frame": source.name,
                "source_mtime": source.stat().st_mtime,
                "screen": data["screen"],
                "hand_count": data["hand"]["count"],
                "hand_tiles": [tile["code"] for tile in data["hand"]["tiles"]],
                "hand_avg_confidence": data["quality"]["hand_avg_confidence"],
                "actions": [name for name, active in data["actions"].items() if active],
            }
        )

    montage = make_montage(checkpoint)
    summary = {
        "schema": "mayou.autonomous.checkpoint.v1",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tag": args.tag,
        "note": args.note,
        "decision": args.decision,
        "devices": summaries,
        "montage": str(montage),
    }
    (checkpoint / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(checkpoint.resolve())
    print(json.dumps(summaries, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
