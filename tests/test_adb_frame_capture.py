import subprocess

import numpy as np
import pytest

import tools.adb.frame_capture as frame_capture


class _FinishedProcess:
    returncode = 0

    def communicate(self, timeout=None):
        return b"complete-h264", b""


class _TimedOutProcess:
    returncode = None

    def __init__(self):
        self.killed = False

    def communicate(self, timeout=None):
        if timeout is not None:
            raise subprocess.TimeoutExpired("adb", timeout)
        self.returncode = -9
        return b"partial-h264", b""

    def kill(self):
        self.killed = True


class _Video:
    def __init__(self, _path):
        self.released = False

    def read(self):
        return True, np.zeros((720, 1280, 3), dtype=np.uint8)

    def release(self):
        self.released = True


def test_complete_h264_capture_is_published_atomically(monkeypatch, tmp_path):
    monkeypatch.setattr(
        frame_capture.subprocess,
        "Popen",
        lambda *_args, **_kwargs: _FinishedProcess(),
    )
    monkeypatch.setattr(frame_capture.cv2, "VideoCapture", _Video)
    destination = tmp_path / "frame.png"

    result = frame_capture.capture_h264_frame("serial", destination)

    assert result == destination
    assert destination.read_bytes().startswith(b"\x89PNG")
    assert list(tmp_path.glob(".*")) == []


def test_timed_out_h264_is_never_decoded(monkeypatch, tmp_path):
    process = _TimedOutProcess()
    monkeypatch.setattr(
        frame_capture.subprocess,
        "Popen",
        lambda *_args, **_kwargs: process,
    )
    monkeypatch.setattr(
        frame_capture.cv2,
        "VideoCapture",
        lambda _path: (_ for _ in ()).throw(
            AssertionError("partial stream must not be decoded")
        ),
    )

    with pytest.raises(RuntimeError, match="timed out"):
        frame_capture.capture_h264_frame(
            "serial", tmp_path / "frame.png", timeout=0.1,
        )

    assert process.killed is True
    assert not (tmp_path / "frame.png").exists()
