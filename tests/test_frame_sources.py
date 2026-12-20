"""Stage 2 frame-source tests: URL redaction, backoff, queue packets, worker."""

from __future__ import annotations

import threading
import time
from collections import deque

import pytest

from vms_vision.contracts import FrameSource as PacketSource
from vms_vision.frame_sources import (
    CaptureWorker,
    FrameReadError,
    FrameSource,
    PyAvReader,
    RawFrame,
    ReconnectPolicy,
    redact_url,
)
from vms_vision.queues import LatestFrameQueue, QueueClosedError


def frame(width: int = 640, height: int = 480, ts: float | None = 1.5) -> RawFrame:
    return RawFrame(image=object(), width=width, height=height, media_ts=ts)


class ScriptedReader:
    def __init__(self, actions=(), log=None, *, open_error: Exception | None = None):
        self._actions = deque(actions)
        self._log = log if log is not None else []
        self._open_error = open_error
        self.closed = False

    def open(self, url: str) -> None:
        self._log.append(("open", url))
        if self._open_error is not None:
            raise self._open_error

    def read(self):
        if not self._actions:
            self._log.append(("eof",))
            return None
        action = self._actions.popleft()
        if isinstance(action, Exception):
            self._log.append(("read_error", type(action).__name__))
            raise action
        self._log.append(("frame", action.width))
        return action

    def close(self) -> None:
        self.closed = True
        self._log.append(("close",))


def run_source(
    readers,
    *,
    maxsize: int = 2,
    delays_to_stop: int = 1,
    source: str = "sub",
):
    log: list = []
    delays: list[float] = []
    stop = threading.Event()
    iterator = iter(readers)

    def factory():
        try:
            return next(iterator)
        except StopIteration:
            return ScriptedReader([], log)

    def fake_sleep(delay: float) -> None:
        delays.append(delay)
        if len(delays) >= delays_to_stop:
            stop.set()

    tick = iter(range(1000))

    def clock() -> float:
        return 10.0 + 0.2 * next(tick)

    wall_tick = iter(range(1000))

    def wall_clock() -> float:
        return 1000.0 + 0.2 * next(wall_tick)

    queue: LatestFrameQueue = LatestFrameQueue(maxsize, name="frames:cam1")
    frame_source = FrameSource(
        camera_id="cam1",
        url="rtsp://user:secret@10.0.0.5:8554/cam1",
        source=source,
        queue=queue,
        reader_factory=factory,
        reconnect=ReconnectPolicy(initial_backoff_s=0.5, max_backoff_s=4.0, factor=2.0),
        clock=clock,
        wall_clock=wall_clock,
        sleep=fake_sleep,
    )
    frame_source.run(stop)
    return frame_source, queue, log, delays


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def test_redact_url_strips_credentials_everywhere():
    assert redact_url("rtsp://user:pass@10.0.0.5:8554/cam1") == "rtsp://<redacted>@10.0.0.5:8554/cam1"
    assert redact_url("rtsp://10.0.0.5:8554/cam1") == "rtsp://10.0.0.5:8554/cam1"
    message = "open failed for rtsp://admin:pw123@host/path and http://u:p@x/y"
    redacted = redact_url(message)
    assert "pw123" not in redacted and "u:p@" not in redacted
    assert "rtsp://<redacted>@host/path" in redacted
    assert "http://<redacted>@x/y" in redacted


def test_reconnect_policy_backoff_and_validation():
    policy = ReconnectPolicy(initial_backoff_s=0.5, max_backoff_s=4.0, factor=2.0)
    assert [policy.delay(n) for n in range(6)] == [0.5, 1.0, 2.0, 4.0, 4.0, 4.0]
    assert policy.delay(-3) == 0.5
    with pytest.raises(ValueError, match="initial_backoff_s"):
        ReconnectPolicy(initial_backoff_s=0.0)
    with pytest.raises(ValueError, match="max_backoff_s"):
        ReconnectPolicy(initial_backoff_s=2.0, max_backoff_s=1.0)
    with pytest.raises(ValueError, match="factor"):
        ReconnectPolicy(initial_backoff_s=0.5, max_backoff_s=4.0, factor=0.5)


def test_raw_frame_validation():
    with pytest.raises(ValueError, match="image"):
        RawFrame(image=None, width=10, height=10)
    with pytest.raises(ValueError, match="width"):
        RawFrame(image=object(), width=0, height=10)
    with pytest.raises(ValueError, match="media_ts"):
        RawFrame(image=object(), width=2, height=2, media_ts=float("nan"))


# ---------------------------------------------------------------------------
# FrameSource
# ---------------------------------------------------------------------------


def test_source_builds_packets_and_keeps_only_latest_frames():
    log: list = []
    readers = [
        ScriptedReader(
            [frame(640, 480, 1.0), frame(640, 480, 2.0), frame(640, 480, 3.0)],
            log,
        )
    ]
    source, queue, log, delays = run_source(readers, maxsize=2, delays_to_stop=1, source="main")
    # Three frames passed through a size-2 queue: oldest evicted as stale.
    assert queue.dropped_count == 1
    packet = queue.get_latest(timeout=0)
    assert packet.camera_id == "cam1"
    assert packet.frame_seq == 3
    assert packet.width == 640 and packet.height == 480
    assert packet.source is PacketSource.MAIN
    assert packet.media_ts == 3.0
    assert packet.clip_id is None
    assert packet.captured_at_monotonic == pytest.approx(10.4)
    assert packet.captured_at_wall == pytest.approx(1000.4)
    assert queue.depth == 0
    # The sources closed their readers and finished after one reconnect.
    assert source.stats_snapshot()["reconnects"] == 1
    assert source.stats_snapshot()["connected"] is False
    assert delays == [0.5]


def test_source_stats_and_reconnect_sequence():
    log: list = []
    readers = [
        ScriptedReader([], log, open_error=FrameReadError("open rtsp://admin:pw@host/x failed")),
        ScriptedReader([RuntimeError("decode rtsp://admin:pw@host failed")], log),
        ScriptedReader([frame()], log),
        ScriptedReader([], log),
    ]
    source, queue, run_log, delays = run_source(readers, maxsize=2, delays_to_stop=4)
    assert delays[:4] == [0.5, 1.0, 0.5, 0.5]
    stats = source.stats_snapshot()
    assert stats["frames"] == 1
    assert stats["open_errors"] == 1
    assert stats["read_errors"] == 1
    assert stats["reconnects"] == 4
    assert stats["connected"] is False
    assert stats["last_error"] is not None
    assert "rtsp://<redacted>@host" in stats["last_error"]
    assert "pw@host" not in stats["last_error"]
    assert "admin" not in stats["last_error"]
    assert stats["camera_id"] == "cam1"
    assert stats["source"] == "sub"
    assert "url" not in stats
    # Every reader closed after use; credentials never appear in status.
    assert log.count(("close",)) >= 4
    assert "secret" not in str(stats)
    assert source.redacted_url == "rtsp://<redacted>@10.0.0.5:8554/cam1"
    packet = queue.get_latest(timeout=0)
    assert packet.frame_seq == 1


def test_source_stops_when_queue_closed():
    log: list = []
    queue: LatestFrameQueue = LatestFrameQueue(2, name="frames:cam1")
    queue.close()
    source = FrameSource(
        camera_id="cam1",
        url="rtsp://host/cam1",
        source="sub",
        queue=queue,
        reader_factory=lambda: ScriptedReader([frame()], log),
        sleep=lambda _delay: (_ for _ in ()).throw(AssertionError("must not sleep")),
    )
    source.run(threading.Event())
    stats = source.stats_snapshot()
    assert stats["frames"] == 0
    assert stats["connected"] is False


def test_source_validation():
    queue: LatestFrameQueue = LatestFrameQueue(2)
    reader = lambda: ScriptedReader([])  # noqa: E731
    with pytest.raises(ValueError, match="camera_id"):
        FrameSource(camera_id="", url="rtsp://h/c", source="sub", queue=queue, reader_factory=reader)
    with pytest.raises(ValueError, match="url"):
        FrameSource(camera_id="c", url="", source="sub", queue=queue, reader_factory=reader)
    with pytest.raises(ValueError, match="source"):
        FrameSource(camera_id="c", url="rtsp://h/c", source="hdmi", queue=queue, reader_factory=reader)
    source = FrameSource(camera_id="c", url="rtsp://h/c", source="sub", queue=queue, reader_factory=reader)
    assert source.camera_id == "c"
    assert source.source is PacketSource.SUB


def test_pyav_reader_without_open_does_not_import_av():
    with pytest.raises(ValueError, match="timeout_s"):
        PyAvReader(timeout_s=0)
    reader = PyAvReader()
    with pytest.raises(FrameReadError, match="not open"):
        reader.read()
    reader.close()


# ---------------------------------------------------------------------------
# CaptureWorker
# ---------------------------------------------------------------------------


def test_capture_worker_start_and_stop():
    log: list = []
    calls = {"n": 0}

    def factory():
        calls["n"] += 1
        return ScriptedReader([frame()], log)

    queue: LatestFrameQueue = LatestFrameQueue(2, name="frames:cam1")
    source = FrameSource(
        camera_id="cam1",
        url="rtsp://host/cam1",
        source="sub",
        queue=queue,
        reader_factory=factory,
        reconnect=ReconnectPolicy(initial_backoff_s=0.01, max_backoff_s=0.02, factor=1.0),
    )
    worker = CaptureWorker(source, join_timeout_s=2.0)
    assert not worker.alive
    assert worker.stop() is True  # not started yet
    worker.start()
    assert worker.alive
    deadline = time.monotonic() + 2.0
    while source.stats_snapshot()["frames"] < 1 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert source.stats_snapshot()["frames"] >= 1
    with pytest.raises(RuntimeError, match="already running"):
        worker.start()
    assert worker.stop(timeout=2.0) is True
    assert not worker.alive
