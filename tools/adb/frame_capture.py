"""Reliable one-shot ADB frame capture for coordinate-sensitive workflows."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import uuid

import cv2

from tools.adb.process_flags import NO_WINDOW


ROOT = Path(__file__).resolve().parents[2]
ADB = ROOT / "tools" / "platform-tools" / "adb.exe"


def capture_h264_frame(
    serial: str,
    destination: Path,
    *,
    timeout: float = 8.0,
    expected_size: tuple[int, int] = (1280, 720),
    adb_path: Path = ADB,
) -> Path:
    """Capture and atomically publish the first frame of a complete H.264 stream."""
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()}-{uuid.uuid4().hex}"
    raw_path = destination.with_name(f".{destination.name}.{token}.h264")
    png_temp = destination.with_name(f".{destination.name}.{token}.tmp")
    process = subprocess.Popen(
        [
            str(adb_path),
            "-s",
            serial,
            "exec-out",
            "screenrecord",
            "--output-format=h264",
            "--time-limit",
            "1",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=NO_WINDOW,
    )
    try:
        try:
            payload, raw_error = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            process.kill()
            process.communicate()
            raise RuntimeError(
                f"complete H.264 capture timed out after {timeout:g}s"
            ) from exc

        error = raw_error.decode("utf-8", "replace").strip()
        if process.returncode != 0 or not payload:
            raise RuntimeError(error or "ADB returned an incomplete H.264 stream")

        raw_path.write_bytes(payload)
        video = cv2.VideoCapture(str(raw_path))
        try:
            ok, frame = video.read()
        finally:
            video.release()
        if not ok or frame is None:
            raise RuntimeError("complete H.264 stream contained no decodable frame")

        height, width = frame.shape[:2]
        if (width, height) != expected_size:
            raise RuntimeError(
                f"unexpected frame size {width}x{height}; "
                f"expected {expected_size[0]}x{expected_size[1]}"
            )

        encoded, png = cv2.imencode(
            ".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 0],
        )
        if not encoded:
            raise RuntimeError("cv2.imencode failed")
        png_temp.write_bytes(png.tobytes())
        os.replace(png_temp, destination)
        return destination
    finally:
        for temporary in (raw_path, png_temp):
            try:
                temporary.unlink()
            except OSError:
                pass
