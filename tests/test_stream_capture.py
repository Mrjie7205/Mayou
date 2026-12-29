from __future__ import annotations

import math
import subprocess
import time

import numpy as np
import pytest

from tools.adb.stream_capture import (
    CaptureMetrics,
    FrameQualityGate,
    FrameRingBuffer,
    PersistentH264Capture,
    QualityResult,
    READ_CHUNK,
    StreamCaptureManager,
    StreamFrame,
)


def _frame(value: int = 80) -> np.ndarray:
    image = np.full((720, 1280, 3), value, dtype=np.uint8)
    image[100:600, 100:1180] = (30, 120, 160)
    return image


def _quality() -> QualityResult:
    return QualityResult(True, "ok", 80, 20, 100, 1)


def test_quality_gate_accepts_normal_720p_frame():
    result = FrameQualityGate().evaluate(_frame())
    assert result.accepted is True
    assert result.reason == "ok"


def test_quality_gate_rejects_corrupt_and_wrong_size():
    gate = FrameQualityGate()
    assert gate.evaluate(_frame(), decoder_corrupt=True).reason == (
        "decoder_marked_corrupt"
    )
    assert gate.evaluate(np.zeros((10, 10, 3), dtype=np.uint8)).reason == (
        "unexpected_dimensions"
    )


def test_quality_gate_rejects_empty_decoder_frame():
    result = FrameQualityGate().evaluate(
        np.zeros((720, 1280, 3), dtype=np.uint8)
    )
    assert result.accepted is False
    assert result.reason == "empty_black_frame"


def test_quality_gate_rejects_strong_macroblock_discontinuity():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    for row in range(0, 720, 16):
        for column in range(0, 1280, 16):
            if (row // 16 + column // 16) % 2:
                frame[row:row + 16, column:column + 16] = 255

    result = FrameQualityGate().evaluate(frame)

    assert result.accepted is False
    assert result.reason == "macroblock_discontinuity"


def test_ring_buffer_retains_only_requested_time_window():
    ring = FrameRingBuffer(seconds=1.0, max_frames=10)
    for index, stamp in enumerate((1.0, 1.5, 2.2)):
        ring.append(StreamFrame(
            device="V1-5",
            frame_id=index,
            wall_time=stamp,
            monotonic_time=stamp,
            image=_frame(index + 50),
            quality=_quality(),
        ))
    assert len(ring) == 2
    assert [item.frame_id for item in ring.around(2.0)] == [1, 2]
    assert ring.latest().frame_id == 2


def test_ring_buffer_returns_bounded_ordered_frames_after_id():
    ring = FrameRingBuffer(seconds=10.0, max_frames=10)
    for frame_id in range(1, 6):
        ring.append(StreamFrame(
            device="V1-5",
            frame_id=frame_id,
            wall_time=float(frame_id),
            monotonic_time=float(frame_id),
            image=_frame(frame_id + 50),
            quality=_quality(),
        ))

    assert [item.frame_id for item in ring.after(2)] == [3, 4, 5]
    assert [
        item.frame_id for item in ring.after(2, limit=2)
    ] == [3, 4]
    assert ring.after(5) == []
    assert ring.after(0, limit=0) == []


def test_capture_metrics_report_fps_gap_and_staleness():
    metrics = CaptureMetrics(started_monotonic=0.0)
    for stamp in (10.0, 10.1, 10.2, 10.3):
        metrics.record_decoded()
        metrics.record_published(
            wall_time=1000 + stamp,
            monotonic_time=stamp,
            quality=_quality(),
        )
    payload = metrics.snapshot(now=10.4)
    assert payload["effective_fps_10s"] == 10.0
    assert payload["p95_gap_ms"] == 100.0
    assert payload["frame_age_seconds"] == 0.1


def test_capture_metrics_report_encoded_backlog_overflow():
    metrics = CaptureMetrics(started_monotonic=0.0)
    metrics.record_backlog_overflow(READ_CHUNK * 16)
    payload = metrics.snapshot(now=10.0)
    assert payload["backlog_overflows"] == 1
    assert payload["max_queued_bytes"] == READ_CHUNK * 16
    assert payload["last_backlog_wall_time"] is not None
    assert payload["last_error"] == "screenrecord decode backlog overflow"


def test_capture_metrics_distinguish_manual_restart_and_clean_exit():
    metrics = CaptureMetrics(started_monotonic=0.0)
    metrics.record_bytes(2048)
    metrics.record_manual_restart()
    metrics.record_process_exit(
        duration_seconds=4.5,
        return_code=0,
        stderr="ScreenRecord: success",
    )

    payload = metrics.snapshot()

    assert payload["encoded_bytes"] == 2048
    assert payload["byte_age_seconds"] is not None
    assert payload["reconnects"] == 1
    assert payload["manual_restarts"] == 1
    assert payload["clean_exits"] == 1
    assert payload["short_clean_exits"] == 1
    assert payload["last_process_return_code"] == 0
    assert payload["last_process_stderr"] == "ScreenRecord: success"


def test_capture_stop_requires_local_worker_to_exit(monkeypatch):
    class StuckThread:
        @staticmethod
        def join(timeout):
            assert timeout == 0.0

        @staticmethod
        def is_alive():
            return True

    capture = PersistentH264Capture(
        device="V1-6",
        serial="127.0.0.1:52928",
        adb_path="adb",
        publish_fps=8,
    )
    capture._thread = StuckThread()

    assert capture.stop(timeout=0.0) is False
    assert capture.start() is False
    health = capture.health()
    assert health["local_stop_timeouts"] == 1
    assert health["last_error"] == (
        "local capture worker remained alive after stop"
    )


def test_capture_reap_timeout_is_recorded_without_escaping_reconnect_loop():
    class Process:
        def poll(self):
            return None

        def kill(self):
            return None

        def wait(self, timeout):
            raise subprocess.TimeoutExpired("screenrecord", timeout)

    capture = PersistentH264Capture(
        device="V1-6",
        serial="127.0.0.1:52928",
        adb_path="adb",
        publish_fps=8,
    )

    assert capture._reap_local_process(Process()) is False
    assert capture.health()["last_error"] == (
        "local screenrecord process did not exit after kill"
    )


def test_capture_stop_reaps_worker_after_remote_encoder_exit(monkeypatch):
    calls = []

    class Process:
        killed = False

        def poll(self):
            return -9 if self.killed else None

        def kill(self):
            self.killed = True
            calls.append("kill")

    class Thread:
        alive = True
        joins = 0

        def join(self, timeout):
            assert timeout == 0.0
            self.joins += 1
            calls.append("join")
            if self.joins == 2:
                self.alive = False

        def is_alive(self):
            return self.alive

    capture = PersistentH264Capture(
        device="V1-6",
        serial="127.0.0.1:52928",
        adb_path="adb",
        publish_fps=8,
    )
    capture._process = Process()
    capture._thread = Thread()
    monkeypatch.setattr(
        capture,
        "_wait_and_record_remote_stop",
        lambda: calls.append("remote_stopped") or True,
    )

    assert capture.stop(timeout=0.0) is True
    assert capture._thread is None
    assert calls == ["kill", "join", "remote_stopped", "join"]


def test_capture_waits_for_remote_encoder_before_restart(monkeypatch):
    calls = []

    class Result:
        def __init__(self, stdout):
            self.stdout = stdout

    results = iter([Result("1234\n"), Result("1234\n"), Result("")])

    def run(command, **_kwargs):
        calls.append(command)
        return next(results)

    monkeypatch.setattr("tools.adb.stream_capture.subprocess.run", run)
    monkeypatch.setattr("tools.adb.stream_capture.time.sleep", lambda _: None)
    capture = PersistentH264Capture(
        device="V1-7",
        serial="127.0.0.1:52948",
        adb_path="adb",
        publish_fps=8,
    )

    assert capture._wait_for_remote_screenrecord_exit(timeout=1.0) is True
    assert len(calls) == 3
    assert calls[-1][-2:] == ["pidof", "screenrecord"]


def test_automatic_reconnect_never_overlaps_remote_encoder(monkeypatch):
    calls = []

    class Process:
        @staticmethod
        def poll():
            return 0

    capture = PersistentH264Capture(
        device="V1-7",
        serial="127.0.0.1:52948",
        adb_path="adb",
        publish_fps=8,
        restart_delay=0.05,
    )
    wait_results = iter([False, True])

    def decode():
        calls.append("decode")
        capture._process = Process()
        if calls.count("decode") == 2:
            capture._stop.set()

    def wait_and_record():
        calls.append("wait")
        return next(wait_results)

    monkeypatch.setattr(capture, "_decode_process", decode)
    monkeypatch.setattr(
        capture,
        "_wait_and_record_remote_stop",
        wait_and_record,
    )
    monkeypatch.setattr(capture.metrics, "record_failure", lambda _: calls.append("failure"))

    capture._run()

    assert calls == ["decode", "wait", "failure", "wait", "decode"]


def test_persistent_command_caps_uniform_h264_source_rate():
    capture = PersistentH264Capture(
        device="V1-5",
        serial="127.0.0.1:52920",
        adb_path="adb",
        publish_fps=8,
    )
    command = capture._command()
    assert command[command.index("--size") + 1] == "1280x720"
    assert command[command.index("--bit-rate") + 1] == "4000000"


@pytest.mark.parametrize("source_fps", [17, 25])
def test_publisher_keeps_absolute_eight_fps_cadence(source_fps):
    capture = PersistentH264Capture(
        device="V1-5",
        serial="127.0.0.1:52920",
        adb_path="adb",
        publish_fps=8,
    )
    source_times = [
        10.0 + index / source_fps
        for index in range(source_fps)
    ]

    published = [
        stamp for stamp in source_times
        if capture._publish_due(stamp)
    ]

    assert len(published) == 8
    assert max(
        right - left
        for left, right in zip(published, published[1:])
    ) <= math.ceil(source_fps / 8) / source_fps + 1e-9


def test_reader_kills_only_its_stream_when_encoded_backlog_is_full():
    class Stdout:
        def read(self, _size):
            return b"x" * READ_CHUNK

    class Process:
        stdout = Stdout()

        def __init__(self):
            self.killed = False

        def poll(self):
            return -9 if self.killed else None

        def kill(self):
            self.killed = True

    capture = PersistentH264Capture(
        device="V1-6",
        serial="127.0.0.1:52928",
        adb_path="adb",
        publish_fps=8,
        read_queue_chunks=2,
    )
    chunks = __import__("queue").Queue(maxsize=2)
    backlog = __import__("threading").Event()
    reader_done = __import__("threading").Event()
    process = Process()

    capture._pump_stdout(process, chunks, backlog, reader_done)

    assert backlog.is_set() is True
    assert reader_done.is_set() is True
    assert process.killed is True
    assert capture.metrics.snapshot()["backlog_overflows"] == 1


def test_manager_can_restart_only_one_stale_worker():
    calls = []

    class Metrics:
        def record_reconnect(self):
            calls.append("reconnect")

    class Worker:
        metrics = Metrics()

        def stop(self):
            calls.append("stop")

        def start(self):
            calls.append("start")

    manager = object.__new__(StreamCaptureManager)
    manager.workers = {"V1-5": Worker()}

    assert manager.restart("V1-5") is True
    assert manager.restart("missing") is False
    assert calls == ["stop", "start", "reconnect"]


def test_manager_does_not_count_restart_when_worker_refuses_start():
    calls = []

    class Metrics:
        def record_reconnect(self):
            calls.append("reconnect")

        def record_failure(self, message):
            calls.append(message)

    class Worker:
        metrics = Metrics()

        def stop(self):
            calls.append("stop")
            return True

        def start(self):
            calls.append("start")
            return False

    manager = object.__new__(StreamCaptureManager)
    manager.workers = {"V1-6": Worker()}

    assert manager.restart("V1-6") is False
    assert calls == [
        "stop",
        "start",
        "V1-6 capture worker refused restart",
    ]


def test_manager_never_overlaps_remote_encoder_after_stop_timeout():
    calls = []

    class Metrics:
        def record_reconnect(self):
            calls.append("reconnect")

    class Worker:
        metrics = Metrics()

        def stop(self):
            calls.append("stop")
            return False

        def start(self):
            calls.append("start")

    manager = object.__new__(StreamCaptureManager)
    manager.workers = {"V1-7": Worker()}

    assert manager.restart("V1-7") is False
    assert calls == ["stop"]


def test_manager_recovery_pauses_stream_during_fallback():
    calls = []

    class Metrics:
        def record_reconnect(self):
            calls.append("reconnect")

    class Worker:
        metrics = Metrics()

        def stop(self):
            calls.append("stop")

        def start(self):
            calls.append("start")

    manager = object.__new__(StreamCaptureManager)
    manager.workers = {"V1-6": Worker()}

    result = manager.recover(
        "V1-6",
        lambda: calls.append("fallback") or (True, "frame"),
    )

    assert result == (True, "frame")
    assert calls == ["stop", "fallback", "start", "reconnect"]


def test_manager_recovery_restarts_stream_after_fallback_error():
    calls = []

    class Metrics:
        def record_reconnect(self):
            calls.append("reconnect")

    class Worker:
        metrics = Metrics()

        def stop(self):
            calls.append("stop")

        def start(self):
            calls.append("start")

    def fail():
        calls.append("fallback")
        raise RuntimeError("capture failed")

    manager = object.__new__(StreamCaptureManager)
    manager.workers = {"V1-7": Worker()}

    with pytest.raises(RuntimeError, match="capture failed"):
        manager.recover("V1-7", fail)

    assert calls == ["stop", "fallback", "start", "reconnect"]
