"""Persistent ADB H.264 capture with quality gating and short frame history.

The legacy controller started a one-second ``screenrecord`` process for every
published frame.  That made the nominal 200 ms interval misleading: a real
frame arrived every several seconds.  This module keeps one screenrecord
process alive per device and incrementally decodes its Annex-B H.264 stream.

PyAV is deliberately isolated here.  The rest of Mayou consumes ordinary BGR
``numpy`` frames and can still fall back to the legacy complete-stream capture.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import queue
import subprocess
import threading
import time
from typing import Callable

import cv2
import numpy as np

from tools.adb.process_flags import NO_WINDOW

try:
    import av
except ImportError:  # pragma: no cover - exercised by controller fallback
    av = None


EXPECTED_SIZE = (1280, 720)
STREAM_SECONDS = 120
STREAM_BIT_RATE = 4_000_000
READ_CHUNK = 64 * 1024
READ_QUEUE_CHUNKS = 16
REMOTE_STOP_TIMEOUT = 3.0
REMOTE_STOP_SETTLE_SECONDS = 0.2


@dataclass(frozen=True)
class QualityResult:
    accepted: bool
    reason: str
    mean_luma: float
    luma_stddev: float
    sharpness: float
    block_edge_ratio: float

    def to_dict(self) -> dict:
        return {
            "accepted": self.accepted,
            "reason": self.reason,
            "mean_luma": round(self.mean_luma, 2),
            "luma_stddev": round(self.luma_stddev, 2),
            "sharpness": round(self.sharpness, 2),
            "block_edge_ratio": round(self.block_edge_ratio, 3),
        }


class FrameQualityGate:
    """Reject decoder damage without rejecting normal static game screens."""

    def __init__(
        self,
        expected_size: tuple[int, int] = EXPECTED_SIZE,
        *,
        max_block_edge_ratio: float = 8.0,
    ) -> None:
        self.expected_size = expected_size
        self.max_block_edge_ratio = float(max_block_edge_ratio)

    def evaluate(
        self,
        frame: np.ndarray | None,
        *,
        decoder_corrupt: bool = False,
    ) -> QualityResult:
        if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
            return QualityResult(False, "missing_or_invalid_frame", 0, 0, 0, 0)
        height, width = frame.shape[:2]
        if (width, height) != self.expected_size or frame.shape[2] != 3:
            return QualityResult(False, "unexpected_dimensions", 0, 0, 0, 0)
        if decoder_corrupt:
            return QualityResult(False, "decoder_marked_corrupt", 0, 0, 0, 0)
        if (
            not np.issubdtype(frame.dtype, np.integer)
            and not np.isfinite(frame).all()
        ):
            return QualityResult(False, "non_finite_pixels", 0, 0, 0, 0)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        stats_gray = gray[::2, ::2]
        mean, deviation = cv2.meanStdDev(stats_gray)
        mean_luma = float(mean[0, 0])
        luma_stddev = float(deviation[0, 0])
        _, laplacian_deviation = cv2.meanStdDev(
            cv2.Laplacian(stats_gray, cv2.CV_16S),
        )
        sharpness = float(laplacian_deviation[0, 0] ** 2)
        block_edge_ratio = self._block_edge_ratio(gray)

        if mean_luma <= 0.25 and luma_stddev <= 0.25:
            reason = "empty_black_frame"
            accepted = False
        elif mean_luma >= 254.75 and luma_stddev <= 0.25:
            reason = "empty_white_frame"
            accepted = False
        elif (
            block_edge_ratio > self.max_block_edge_ratio
            and sharpness > 80.0
        ):
            reason = "macroblock_discontinuity"
            accepted = False
        else:
            reason = "ok"
            accepted = True
        return QualityResult(
            accepted,
            reason,
            mean_luma,
            luma_stddev,
            sharpness,
            block_edge_ratio,
        )

    @staticmethod
    def _block_edge_ratio(gray: np.ndarray) -> float:
        """Compare 16-pixel H.264 block boundaries with ordinary gradients."""
        height, width = gray.shape
        if height < 17 or width < 17:
            return 0.0

        def difference_score(left, right) -> tuple[float, int]:
            difference = np.abs(
                np.subtract(left, right, dtype=np.int16),
            )
            return float(difference.mean()), int(difference.size)

        boundary_samples = [
            difference_score(gray[:, 15:-1:16], gray[:, 16::16]),
            difference_score(gray[15:-1:16, :], gray[16::16, :]),
        ]
        interior_samples = []
        for offset in (3, 7, 11):
            interior_samples.extend([
                difference_score(
                    gray[:, offset:-1:16],
                    gray[:, offset + 1::16],
                ),
                difference_score(
                    gray[offset:-1:16, :],
                    gray[offset + 1::16, :],
                ),
            ])

        def weighted_mean(samples) -> float:
            count = sum(size for _, size in samples)
            if not count:
                return 0.0
            return sum(score * size for score, size in samples) / count

        boundary_score = weighted_mean(boundary_samples)
        interior_score = weighted_mean(interior_samples)
        return boundary_score / max(interior_score, 0.5)


@dataclass(frozen=True)
class StreamFrame:
    device: str
    frame_id: int
    wall_time: float
    monotonic_time: float
    image: np.ndarray
    quality: QualityResult


class FrameRingBuffer:
    """Thread-safe short history used to recover events around transitions."""

    def __init__(self, *, seconds: float = 3.0, max_frames: int = 48) -> None:
        self.seconds = max(0.5, float(seconds))
        self.max_frames = max(2, int(max_frames))
        self._frames: deque[StreamFrame] = deque()
        self._lock = threading.Lock()

    def append(self, frame: StreamFrame) -> None:
        cutoff = frame.monotonic_time - self.seconds
        with self._lock:
            self._frames.append(frame)
            while (
                len(self._frames) > self.max_frames
                or (
                    len(self._frames) > 1
                    and self._frames[0].monotonic_time < cutoff
                )
            ):
                self._frames.popleft()

    def latest(self) -> StreamFrame | None:
        with self._lock:
            return self._frames[-1] if self._frames else None

    def after(
        self,
        frame_id: int,
        *,
        limit: int | None = None,
    ) -> list[StreamFrame]:
        """Return an ordered, bounded snapshot newer than ``frame_id``."""
        maximum = None if limit is None else max(0, int(limit))
        with self._lock:
            frames = [
                frame for frame in self._frames
                if frame.frame_id > int(frame_id)
            ]
        return frames if maximum is None else frames[:maximum]

    def around(
        self,
        monotonic_time: float,
        *,
        before: float = 1.0,
        after: float = 1.0,
    ) -> list[StreamFrame]:
        lower = float(monotonic_time) - max(0.0, float(before))
        upper = float(monotonic_time) + max(0.0, float(after))
        with self._lock:
            return [
                frame for frame in self._frames
                if lower <= frame.monotonic_time <= upper
            ]

    def __len__(self) -> int:
        with self._lock:
            return len(self._frames)


@dataclass
class CaptureMetrics:
    started_monotonic: float = field(default_factory=time.monotonic)
    decoded_frames: int = 0
    published_frames: int = 0
    rejected_frames: int = 0
    reconnects: int = 0
    manual_restarts: int = 0
    clean_exits: int = 0
    short_clean_exits: int = 0
    remote_stop_waits: int = 0
    remote_stop_timeouts: int = 0
    local_stop_waits: int = 0
    local_stop_timeouts: int = 0
    process_failures: int = 0
    backlog_overflows: int = 0
    encoded_bytes: int = 0
    max_queued_bytes: int = 0
    last_backlog_wall_time: float | None = None
    last_byte_wall_time: float | None = None
    last_byte_monotonic: float | None = None
    last_process_duration_seconds: float | None = None
    last_process_return_code: int | None = None
    last_process_stderr: str | None = None
    last_remote_stop_wait_ms: float | None = None
    last_local_stop_wait_ms: float | None = None
    last_frame_wall_time: float | None = None
    last_frame_monotonic: float | None = None
    last_error: str | None = None
    last_quality: dict | None = None
    _published_times: deque[float] = field(
        default_factory=lambda: deque(maxlen=300),
        repr=False,
    )
    _gaps: deque[float] = field(
        default_factory=lambda: deque(maxlen=300),
        repr=False,
    )
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record_decoded(self) -> None:
        with self._lock:
            self.decoded_frames += 1

    def record_rejected(self, quality: QualityResult) -> None:
        with self._lock:
            self.rejected_frames += 1
            self.last_quality = quality.to_dict()

    def record_published(
        self,
        *,
        wall_time: float,
        monotonic_time: float,
        quality: QualityResult,
    ) -> None:
        with self._lock:
            if self.last_frame_monotonic is not None:
                self._gaps.append(monotonic_time - self.last_frame_monotonic)
            self.last_frame_wall_time = wall_time
            self.last_frame_monotonic = monotonic_time
            self._published_times.append(monotonic_time)
            self.published_frames += 1
            self.last_quality = quality.to_dict()
            self.last_error = None

    def record_failure(self, message: str) -> None:
        with self._lock:
            self.process_failures += 1
            self.last_error = str(message)[:300]

    def record_reconnect(self) -> None:
        with self._lock:
            self.reconnects += 1

    def record_manual_restart(self) -> None:
        with self._lock:
            self.reconnects += 1
            self.manual_restarts += 1

    def record_bytes(self, count: int) -> None:
        with self._lock:
            self.encoded_bytes += max(0, int(count))
            self.last_byte_wall_time = time.time()
            self.last_byte_monotonic = time.monotonic()

    def record_process_exit(
        self,
        *,
        duration_seconds: float,
        return_code: int,
        stderr: str,
    ) -> None:
        with self._lock:
            duration_seconds = max(0.0, float(duration_seconds))
            self.last_process_duration_seconds = duration_seconds
            self.last_process_return_code = int(return_code)
            self.last_process_stderr = str(stderr)[-4000:] or None
            if return_code == 0:
                self.clean_exits += 1
                if duration_seconds < 30.0:
                    self.short_clean_exits += 1

    def record_remote_stop(
        self,
        *,
        wait_seconds: float,
        timed_out: bool,
    ) -> None:
        with self._lock:
            self.remote_stop_waits += 1
            if timed_out:
                self.remote_stop_timeouts += 1
            self.last_remote_stop_wait_ms = max(
                0.0, float(wait_seconds) * 1000,
            )

    def record_local_stop(
        self,
        *,
        wait_seconds: float,
        timed_out: bool,
    ) -> None:
        with self._lock:
            self.local_stop_waits += 1
            if timed_out:
                self.local_stop_timeouts += 1
            self.last_local_stop_wait_ms = max(
                0.0, float(wait_seconds) * 1000,
            )

    def record_backlog_overflow(self, queued_bytes: int) -> None:
        with self._lock:
            self.backlog_overflows += 1
            self.max_queued_bytes = max(
                self.max_queued_bytes,
                max(0, int(queued_bytes)),
            )
            self.last_backlog_wall_time = time.time()
            self.last_error = "screenrecord decode backlog overflow"

    def snapshot(self, *, now: float | None = None) -> dict:
        now = time.monotonic() if now is None else float(now)
        with self._lock:
            recent = [stamp for stamp in self._published_times if now - stamp <= 10]
            fps = (
                (len(recent) - 1) / max(recent[-1] - recent[0], 0.001)
                if len(recent) >= 2 else 0.0
            )
            gaps_ms = sorted(gap * 1000 for gap in self._gaps)
            p95 = self._percentile(gaps_ms, 0.95)
            age = (
                now - self.last_frame_monotonic
                if self.last_frame_monotonic is not None else None
            )
            byte_age = (
                now - self.last_byte_monotonic
                if self.last_byte_monotonic is not None else None
            )
            return {
                "backend": "persistent_h264_pyav",
                "available": av is not None,
                "decoded_frames": self.decoded_frames,
                "published_frames": self.published_frames,
                "rejected_frames": self.rejected_frames,
                "reconnects": self.reconnects,
                "manual_restarts": self.manual_restarts,
                "clean_exits": self.clean_exits,
                "short_clean_exits": self.short_clean_exits,
                "remote_stop_waits": self.remote_stop_waits,
                "remote_stop_timeouts": self.remote_stop_timeouts,
                "local_stop_waits": self.local_stop_waits,
                "local_stop_timeouts": self.local_stop_timeouts,
                "process_failures": self.process_failures,
                "backlog_overflows": self.backlog_overflows,
                "encoded_bytes": self.encoded_bytes,
                "max_queued_bytes": self.max_queued_bytes,
                "last_backlog_wall_time": self.last_backlog_wall_time,
                "byte_age_seconds": (
                    round(byte_age, 3) if byte_age is not None else None
                ),
                "last_byte_wall_time": self.last_byte_wall_time,
                "last_process_duration_seconds": (
                    round(self.last_process_duration_seconds, 3)
                    if self.last_process_duration_seconds is not None
                    else None
                ),
                "last_process_return_code": self.last_process_return_code,
                "last_process_stderr": self.last_process_stderr,
                "last_remote_stop_wait_ms": (
                    round(self.last_remote_stop_wait_ms, 1)
                    if self.last_remote_stop_wait_ms is not None
                    else None
                ),
                "last_local_stop_wait_ms": (
                    round(self.last_local_stop_wait_ms, 1)
                    if self.last_local_stop_wait_ms is not None
                    else None
                ),
                "effective_fps_10s": round(fps, 2),
                "p95_gap_ms": round(p95, 1) if p95 is not None else None,
                "max_gap_ms": (
                    round(max(gaps_ms), 1) if gaps_ms else None
                ),
                "frame_age_seconds": (
                    round(age, 3) if age is not None else None
                ),
                "last_frame_wall_time": self.last_frame_wall_time,
                "last_error": self.last_error,
                "last_quality": self.last_quality,
            }

    @staticmethod
    def _percentile(values: list[float], quantile: float) -> float | None:
        if not values:
            return None
        if len(values) == 1:
            return values[0]
        position = (len(values) - 1) * quantile
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return values[lower]
        fraction = position - lower
        return values[lower] * (1 - fraction) + values[upper] * fraction


class PersistentH264Capture:
    """One reconnecting screenrecord decoder for one ADB device."""

    def __init__(
        self,
        *,
        device: str,
        serial: str,
        adb_path: str,
        publish_fps: float,
        on_frame: Callable[[StreamFrame], None] | None = None,
        expected_size: tuple[int, int] = EXPECTED_SIZE,
        stream_seconds: int = STREAM_SECONDS,
        ring_seconds: float = 3.0,
        ring_frames: int = 48,
        restart_delay: float = 0.25,
        bit_rate: int = STREAM_BIT_RATE,
        read_queue_chunks: int = READ_QUEUE_CHUNKS,
    ) -> None:
        self.device = device
        self.serial = serial
        self.adb_path = adb_path
        self.publish_fps = max(0.5, float(publish_fps))
        self.on_frame = on_frame
        self.stream_seconds = max(10, min(180, int(stream_seconds)))
        self.restart_delay = max(0.05, float(restart_delay))
        self.bit_rate = max(500_000, int(bit_rate))
        self.read_queue_chunks = max(2, int(read_queue_chunks))
        self.expected_size = expected_size
        self.quality_gate = FrameQualityGate(expected_size)
        self.ring = FrameRingBuffer(
            seconds=ring_seconds,
            max_frames=ring_frames,
        )
        self.metrics = CaptureMetrics()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._process: subprocess.Popen | None = None
        self._frame_id = 0
        self._next_publish = 0.0

    @property
    def available(self) -> bool:
        return av is not None

    def start(self) -> bool:
        if not self.available:
            raise RuntimeError("PyAV is not installed")
        if self._thread and self._thread.is_alive():
            return False
        self._thread = None
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            name=f"mayou-stream-{self.device}",
            daemon=True,
        )
        self._thread.start()
        return True

    def stop(self, timeout: float = 3.0) -> bool:
        self._stop.set()
        process = self._process
        had_process = process is not None
        thread = self._thread
        local_wait_started = time.monotonic()
        if process is not None and process.poll() is None:
            process.kill()
        if thread is not None:
            thread.join(timeout=max(0.0, float(timeout)))
        remote_stopped = (
            self._wait_and_record_remote_stop()
            if had_process else True
        )
        # Decoder cleanup can outlive the first join while Android releases
        # screenrecord. Reap it once more before permitting a replacement.
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(0.0, float(timeout)))
        local_stopped = thread is None or not thread.is_alive()
        if thread is not None:
            self.metrics.record_local_stop(
                wait_seconds=time.monotonic() - local_wait_started,
                timed_out=not local_stopped,
            )
        if local_stopped:
            self._thread = None
        else:
            self.metrics.record_failure(
                "local capture worker remained alive after stop",
            )
        return remote_stopped and local_stopped

    def latest(self) -> StreamFrame | None:
        return self.ring.latest()

    def _wait_for_remote_screenrecord_exit(
        self,
        *,
        timeout: float,
    ) -> bool:
        """Do not overlap old and new Android encoder sessions."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        while time.monotonic() <= deadline:
            try:
                result = subprocess.run(
                    [
                        self.adb_path,
                        "-s",
                        self.serial,
                        "shell",
                        "pidof",
                        "screenrecord",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    timeout=1.0,
                    creationflags=NO_WINDOW,
                    check=False,
                    text=True,
                )
            except (OSError, subprocess.TimeoutExpired):
                result = None
            if result is not None and not result.stdout.strip():
                time.sleep(REMOTE_STOP_SETTLE_SECONDS)
                return True
            time.sleep(0.1)
        return False

    def _wait_and_record_remote_stop(self) -> bool:
        wait_started = time.monotonic()
        remote_stopped = self._wait_for_remote_screenrecord_exit(
            timeout=REMOTE_STOP_TIMEOUT,
        )
        self.metrics.record_remote_stop(
            wait_seconds=time.monotonic() - wait_started,
            timed_out=not remote_stopped,
        )
        return remote_stopped

    def health(self) -> dict:
        payload = self.metrics.snapshot()
        payload.update({
            "device": self.device,
            "serial": self.serial,
            "publish_fps": self.publish_fps,
            "bit_rate": self.bit_rate,
            "read_queue_chunks": self.read_queue_chunks,
            "ring_frames": len(self.ring),
            "thread_alive": bool(self._thread and self._thread.is_alive()),
        })
        return payload

    def _command(self) -> list[str]:
        return [
            self.adb_path,
            "-s",
            self.serial,
            "exec-out",
            "screenrecord",
            "--size",
            f"{self.expected_size[0]}x{self.expected_size[1]}",
            "--bit-rate",
            str(self.bit_rate),
            "--output-format=h264",
            "--time-limit",
            str(self.stream_seconds),
            "-",
        ]

    def _run(self) -> None:
        first_process = True
        remote_stop_pending = False
        while not self._stop.is_set():
            if remote_stop_pending:
                if not self._wait_and_record_remote_stop():
                    self.metrics.record_failure(
                        "remote screenrecord remained active after stream exit",
                    )
                    self._stop.wait(self.restart_delay)
                    continue
                remote_stop_pending = False
            if not first_process:
                self.metrics.record_reconnect()
            first_process = False
            try:
                self._decode_process()
            except Exception as exc:  # keep capture self-healing
                self.metrics.record_failure(repr(exc))
            finally:
                process = self._process
                self._process = None
                if process is not None:
                    self._reap_local_process(process)
                remote_stop_pending = (
                    process is not None and not self._stop.is_set()
                )
            self._stop.wait(self.restart_delay)

    def _reap_local_process(self, process: subprocess.Popen) -> bool:
        """Best-effort local cleanup must never kill the capture worker.

        A timed-out ``wait`` used to escape the reconnect loop from its
        ``finally`` block, leaving ``thread_alive=false`` until an external
        supervisor restarted the entire batch.  Record the failure and keep
        the reconnecting worker alive instead.
        """
        try:
            if process.poll() is not None:
                return True
            process.kill()
            process.wait(timeout=2)
            return True
        except subprocess.TimeoutExpired:
            self.metrics.record_failure(
                "local screenrecord process did not exit after kill",
            )
        except OSError as exc:
            self.metrics.record_failure(
                f"local screenrecord cleanup failed: {exc}",
            )
        return False

    def _decode_process(self) -> None:
        if av is None:  # pragma: no cover
            raise RuntimeError("PyAV is not installed")
        process = subprocess.Popen(
            self._command(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            creationflags=NO_WINDOW,
        )
        process_started = time.monotonic()
        self._process = process
        codec = av.CodecContext.create("h264", "r")
        if process.stdout is None:
            raise RuntimeError("screenrecord stdout pipe is unavailable")
        chunks: queue.Queue[bytes | None] = queue.Queue(
            maxsize=self.read_queue_chunks,
        )
        backlog = threading.Event()
        reader_done = threading.Event()
        stderr_tail: deque[bytes] = deque(maxlen=8)
        reader = threading.Thread(
            target=self._pump_stdout,
            args=(process, chunks, backlog, reader_done),
            name=f"mayou-stream-reader-{self.device}",
            daemon=True,
        )
        stderr_reader = threading.Thread(
            target=self._pump_stderr,
            args=(process, stderr_tail),
            name=f"mayou-stream-stderr-{self.device}",
            daemon=True,
        )
        reader.start()
        stderr_reader.start()
        try:
            while not self._stop.is_set():
                if backlog.is_set():
                    raise RuntimeError(
                        "screenrecord decode backlog overflow",
                    )
                try:
                    chunk = chunks.get(timeout=0.1)
                except queue.Empty:
                    if reader_done.is_set():
                        break
                    continue
                if chunk is None:
                    break
                for packet in codec.parse(chunk):
                    for decoded in codec.decode(packet):
                        self._handle_decoded(decoded)
        finally:
            if backlog.is_set() and process.poll() is None:
                process.kill()
            reader.join(timeout=1.0)
        for packet in codec.parse(b""):
            for decoded in codec.decode(packet):
                self._handle_decoded(decoded)
        return_code = process.wait(timeout=3)
        stderr_reader.join(timeout=1.0)
        if not self._stop.is_set():
            self.metrics.record_process_exit(
                duration_seconds=time.monotonic() - process_started,
                return_code=return_code,
                stderr=b"".join(stderr_tail).decode(
                    "utf-8", errors="replace",
                ),
            )
        if not self._stop.is_set() and return_code != 0:
            raise RuntimeError(f"screenrecord exited with {return_code}")

    def _pump_stdout(
        self,
        process,
        chunks: queue.Queue,
        backlog: threading.Event,
        reader_done: threading.Event,
    ) -> None:
        """Drain encoded bytes promptly or reconnect before latency grows."""
        try:
            while not self._stop.is_set():
                chunk = process.stdout.read(READ_CHUNK)
                if not chunk:
                    break
                self.metrics.record_bytes(len(chunk))
                try:
                    chunks.put_nowait(chunk)
                except queue.Full:
                    self.metrics.record_backlog_overflow(
                        chunks.qsize() * READ_CHUNK,
                    )
                    backlog.set()
                    if process.poll() is None:
                        process.kill()
                    break
        finally:
            reader_done.set()
            try:
                chunks.put_nowait(None)
            except queue.Full:
                pass

    @staticmethod
    def _pump_stderr(process, stderr_tail: deque[bytes]) -> None:
        if process.stderr is None:
            return
        while True:
            chunk = process.stderr.read(4096)
            if not chunk:
                return
            stderr_tail.append(chunk)

    def _handle_decoded(self, decoded) -> None:
        self.metrics.record_decoded()
        now = time.monotonic()
        if not self._publish_due(now):
            return
        image = decoded.to_ndarray(format="bgr24")
        quality = self.quality_gate.evaluate(
            image,
            decoder_corrupt=bool(getattr(decoded, "is_corrupt", False)),
        )
        if not quality.accepted:
            self.metrics.record_rejected(quality)
            return
        wall_time = time.time()
        self._frame_id = max(self._frame_id + 1, int(wall_time * 1000))
        frame = StreamFrame(
            device=self.device,
            frame_id=self._frame_id,
            wall_time=wall_time,
            monotonic_time=now,
            image=image,
            quality=quality,
        )
        self.ring.append(frame)
        self.metrics.record_published(
            wall_time=wall_time,
            monotonic_time=now,
            quality=quality,
        )
        if self.on_frame is not None:
            self.on_frame(frame)

    def _publish_due(self, now: float) -> bool:
        """Follow an absolute cadence instead of aliasing source frame rates."""
        now = float(now)
        interval = 1.0 / self.publish_fps
        if self._next_publish <= 0.0:
            self._next_publish = now + interval
            return True
        if now < self._next_publish:
            return False
        elapsed_intervals = math.floor(
            (now - self._next_publish) / interval,
        )
        self._next_publish += (elapsed_intervals + 1) * interval
        return True


class StreamCaptureManager:
    """Own capture workers and expose their latest independent frames."""

    def __init__(
        self,
        devices: dict[str, str],
        *,
        adb_path: str,
        target: str,
        target_fps: float = 10.0,
        audit_fps: float = 3.0,
        on_frame: Callable[[StreamFrame], None] | None = None,
    ) -> None:
        self.target = target
        self.workers = {
            device: PersistentH264Capture(
                device=device,
                serial=serial,
                adb_path=adb_path,
                publish_fps=(
                    target_fps if device == target else audit_fps
                ),
                ring_frames=48 if device == target else 16,
                on_frame=on_frame,
            )
            for device, serial in devices.items()
        }

    @property
    def available(self) -> bool:
        return bool(self.workers) and all(
            worker.available for worker in self.workers.values()
        )

    def start(self) -> None:
        for worker in self.workers.values():
            worker.start()

    def stop(self) -> None:
        for worker in self.workers.values():
            worker.stop()

    def restart(self, device: str) -> bool:
        """Restart one stale stream without disturbing the other devices."""
        worker = self.workers.get(device)
        if worker is None:
            return False
        if worker.stop() is False:
            return False
        return self._start_stopped_worker(device, worker)

    @staticmethod
    def _start_stopped_worker(device: str, worker) -> bool:
        started = worker.start()
        if started is False:
            record_failure = getattr(worker.metrics, "record_failure", None)
            if record_failure is not None:
                record_failure(
                    f"{device} capture worker refused restart",
                )
            return False
        record_restart = getattr(
            worker.metrics,
            "record_manual_restart",
            worker.metrics.record_reconnect,
        )
        record_restart()
        return True

    def recover(self, device: str, operation: Callable[[], object]) -> object:
        """Run fallback capture without a stale screenrecord holding ADB."""
        worker = self.workers.get(device)
        if worker is None:
            raise KeyError(f"unknown capture device: {device}")
        if worker.stop() is False:
            raise RuntimeError(
                f"{device} remote screenrecord did not stop",
            )
        try:
            result = operation()
        except BaseException as exc:
            if not self._start_stopped_worker(device, worker):
                exc.add_note(
                    f"{device} capture worker also failed to restart",
                )
            raise
        if not self._start_stopped_worker(device, worker):
            raise RuntimeError(f"{device} capture worker failed to restart")
        return result

    def latest(self, device: str) -> StreamFrame | None:
        worker = self.workers.get(device)
        return worker.latest() if worker is not None else None

    def after(
        self,
        device: str,
        frame_id: int,
        *,
        limit: int | None = None,
    ) -> list[StreamFrame]:
        worker = self.workers.get(device)
        if worker is None:
            return []
        return worker.ring.after(frame_id, limit=limit)

    def health(self) -> dict[str, dict]:
        return {
            device: worker.health()
            for device, worker in self.workers.items()
        }
