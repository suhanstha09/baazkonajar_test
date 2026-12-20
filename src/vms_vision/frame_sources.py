"""RTSP frame capture — Stage 2 implementation.

One :class:`FrameSource` (optionally driven by a :class:`CaptureWorker` thread)
per enabled camera reads the camera's MediaMTX RTSP path and pushes
:class:`FramePacket` objects into a tiny latest-frame-wins
:class:`LatestFrameQueue` (default ``maxsize=2``). Capture never blocks on
inference: when the queue is full the oldest packet is evicted and counted.

Design:

- Real decoding uses PyAV (lazy import in :class:`PyAvReader`); unit tests
  inject a fake :class:`FrameReader` factory so they run without ``av``,
  NumPy, FFMpeg, or cameras.
- Reconnects use exponential backoff (initial 0.5 s, factor 2, cap 30 s by
  default). Any frame received resets the backoff.
- URLs with credentials are never logged or exposed in status/errors;
  :func:`redact_url` strips the userinfo component.
- When the queue is closed the capture loop exits promptly.

See ``docs/vision-pipeline/01-architecture.md`` and
``docs/vision-pipeline/03-runtime-queues-and-gpu.md``.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from .contracts import FramePacket, FrameSource as PacketSource
from .queues import LatestFrameQueue, PutStatus

__all__ = [
    "CaptureWorker",
    "FrameReadError",
    "FrameReader",
    "FrameSource",
    "FrameSourceStats",
    "PyAvReader",
    "RawFrame",
    "ReconnectPolicy",
    "redact_url",
]


_URL_CREDENTIALS = re.compile(r"(?i)\b((?:rtsps?|https?)://)([^/@\s]+)@")


def redact_url(url: str) -> str:
    """Remove userinfo (credentials) from a URL or message text.

    Safe to call on whole error strings: every URL-like substring with
    ``user:pass@`` is rewritten to ``scheme://<redacted>@host``.
    """

    if not isinstance(url, str):
        return "<invalid-url>"
    return _URL_CREDENTIALS.sub(r"\1<redacted>@", url)


class FrameReadError(RuntimeError):
    """Raised when a frame reader cannot open or decode its source."""


@dataclass(frozen=True, slots=True)
class RawFrame:
    """One decoded frame returned by a :class:`FrameReader`."""

    image: Any
    width: int
    height: int
    media_ts: float | None = None

    def __post_init__(self) -> None:
        if self.image is None:
            raise ValueError("image must not be None")
        if isinstance(self.width, bool) or not isinstance(self.width, int) or self.width < 1:
            raise ValueError("width must be a positive integer")
        if isinstance(self.height, bool) or not isinstance(self.height, int) or self.height < 1:
            raise ValueError("height must be a positive integer")
        if self.media_ts is not None:
            if isinstance(self.media_ts, bool) or not isinstance(self.media_ts, (int, float)):
                raise ValueError("media_ts must be a number or None")
            ts = float(self.media_ts)
            if not math.isfinite(ts):
                raise ValueError("media_ts must be finite")
            object.__setattr__(self, "media_ts", ts)


class FrameReader(Protocol):
    def open(self, url: str) -> None:
        ...

    def read(self) -> RawFrame | None:
        ...

    def close(self) -> None:
        ...


class PyAvReader:
    """Lazy PyAV/FFmpeg reader for RTSP sources (TCP transport, read timeout).

    ``av`` is imported only inside :meth:`open`, so importing this module never
    requires PyAV or NumPy. Decoded frames are converted to BGR ``uint8``
    NumPy arrays suitable for the detector.
    """

    name = "pyav"

    def __init__(self, *, timeout_s: float = 5.0) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")
        self._timeout_s = float(timeout_s)
        self._container: Any = None
        self._iterator: Any = None

    def open(self, url: str) -> None:
        self.close()
        try:
            import av  # type: ignore[import-not-found]
        except Exception as exc:  # pragma: no cover - optional dependency
            raise FrameReadError(
                "PyAV is not installed; install requirements/vision.txt"
            ) from exc
        timeout_us = str(int(self._timeout_s * 1_000_000))
        try:  # pragma: no cover - requires PyAV/FFmpeg
            container = av.open(
                url,
                options={"rtsp_transport": "tcp", "stimeout": timeout_us},
            )
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            self._container = container
            self._iterator = container.decode(stream)
        except Exception as exc:
            self.close()
            raise FrameReadError(
                f"failed to open {redact_url(url)}: {type(exc).__name__}"
            ) from exc

    def read(self) -> RawFrame | None:  # pragma: no cover - requires PyAV
        if self._iterator is None:
            raise FrameReadError("reader is not open")
        try:
            frame = next(self._iterator)
        except StopIteration:
            return None
        except Exception as exc:
            raise FrameReadError(f"frame read failed: {type(exc).__name__}") from exc
        try:
            image = frame.to_ndarray(format="bgr24")
            height, width = int(image.shape[0]), int(image.shape[1])
        except Exception as exc:
            raise FrameReadError(
                f"frame conversion failed: {type(exc).__name__}"
            ) from exc
        media_ts: float | None = None
        try:
            if frame.pts is not None and frame.time_base is not None:
                media_ts = float(frame.pts * frame.time_base)
        except (TypeError, ValueError):
            media_ts = None
        return RawFrame(image=image, width=width, height=height, media_ts=media_ts)

    def close(self) -> None:
        iterator = self._iterator
        container = self._container
        self._iterator = None
        self._container = None
        if iterator is not None:
            close_fn = getattr(iterator, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        if container is not None:
            try:
                container.close()
            except Exception:
                pass


@dataclass(frozen=True, slots=True)
class ReconnectPolicy:
    """Exponential backoff schedule for capture reconnects."""

    initial_backoff_s: float = 0.5
    max_backoff_s: float = 30.0
    factor: float = 2.0

    def __post_init__(self) -> None:
        if self.initial_backoff_s <= 0.0:
            raise ValueError("initial_backoff_s must be > 0")
        if self.max_backoff_s < self.initial_backoff_s:
            raise ValueError("max_backoff_s must be >= initial_backoff_s")
        if self.factor < 1.0:
            raise ValueError("factor must be >= 1.0")

    def delay(self, failures: int) -> float:
        """Delay before the next reconnect; ``failures=0`` is the first retry."""

        attempt = max(0, int(failures))
        raw = self.initial_backoff_s * (self.factor ** attempt)
        return float(min(self.max_backoff_s, raw))


@dataclass(slots=True)
class FrameSourceStats:
    """Mutable counters owned by a :class:`FrameSource` (read under its lock)."""

    frames: int = 0
    reconnects: int = 0
    open_errors: int = 0
    read_errors: int = 0
    connected: bool = False
    last_error: str | None = None
    last_frame_monotonic: float | None = None
    last_frame_wall: float | None = None
    last_media_ts: float | None = None


class FrameSource:
    """Capture loop for one camera's MediaMTX RTSP path."""

    def __init__(
        self,
        *,
        camera_id: str,
        url: str,
        source: PacketSource | str,
        queue: LatestFrameQueue[FramePacket],
        reader_factory: Callable[[], FrameReader],
        reconnect: ReconnectPolicy | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not isinstance(camera_id, str) or not camera_id.strip():
            raise ValueError("camera_id must be a non-empty string")
        if not isinstance(url, str) or not url.strip():
            raise ValueError("url must be a non-empty string")
        try:
            self._source = PacketSource(source)
        except ValueError as exc:
            raise ValueError(f"source must be 'sub' or 'main', got {source!r}") from exc
        self._camera_id = camera_id
        self._url = url
        self._queue = queue
        self._reader_factory = reader_factory
        self._reconnect = reconnect if reconnect is not None else ReconnectPolicy()
        self._clock = clock
        self._wall_clock = wall_clock
        self._sleep = sleep
        self._stats = FrameSourceStats()
        self._stats_lock = threading.Lock()
        self._frame_seq = 0

    @property
    def camera_id(self) -> str:
        return self._camera_id

    @property
    def source(self) -> PacketSource:
        return self._source

    @property
    def redacted_url(self) -> str:
        return redact_url(self._url)

    def stats_snapshot(self) -> dict[str, Any]:
        with self._stats_lock:
            stats = self._stats
            return {
                "camera_id": self._camera_id,
                "source": self._source.value,
                "frames": stats.frames,
                "reconnects": stats.reconnects,
                "open_errors": stats.open_errors,
                "read_errors": stats.read_errors,
                "connected": stats.connected,
                "last_error": stats.last_error,
                "last_frame_monotonic": stats.last_frame_monotonic,
                "last_frame_wall": stats.last_frame_wall,
                "last_media_ts": stats.last_media_ts,
            }

    def _update(self, **changes: Any) -> None:
        with self._stats_lock:
            for key, value in changes.items():
                setattr(self._stats, key, value)

    def run(self, stop_event: threading.Event | None = None) -> None:
        """Blocking capture loop with reconnect/backoff until stopped."""

        stop = stop_event if stop_event is not None else threading.Event()
        failures = 0
        while not stop.is_set():
            reader: FrameReader | None = None
            opened = False
            opened_ok = False
            try:
                reader = self._reader_factory()
                reader.open(self._url)
                opened = True
                self._update(connected=True)
                while not stop.is_set():
                    raw = reader.read()
                    if raw is None:
                        break
                    self._frame_seq += 1
                    now_monotonic = max(0.0, float(self._clock()))
                    now_wall = max(0.0, float(self._wall_clock()))
                    packet = FramePacket(
                        camera_id=self._camera_id,
                        frame_seq=self._frame_seq,
                        captured_at_monotonic=now_monotonic,
                        captured_at_wall=now_wall,
                        width=raw.width,
                        height=raw.height,
                        image=raw.image,
                        source=self._source,
                        media_ts=raw.media_ts,
                    )
                    status = self._queue.put(packet)
                    if status is PutStatus.CLOSED:
                        return
                    opened_ok = True
                    failures = 0
                    with self._stats_lock:
                        self._stats.frames += 1
                        self._stats.last_frame_monotonic = now_monotonic
                        self._stats.last_frame_wall = now_wall
                        self._stats.last_media_ts = raw.media_ts
            except Exception as exc:
                message = f"{type(exc).__name__}: {redact_url(str(exc))}"
                if not opened:
                    with self._stats_lock:
                        self._stats.open_errors += 1
                        self._stats.last_error = message
                else:
                    with self._stats_lock:
                        self._stats.read_errors += 1
                        self._stats.last_error = message
            finally:
                self._update(connected=False)
                if reader is not None:
                    try:
                        reader.close()
                    except Exception:
                        pass
            if stop.is_set():
                break
            delay = self._reconnect.delay(failures)
            if opened_ok:
                failures = 0
            else:
                failures += 1
            with self._stats_lock:
                self._stats.reconnects += 1
            try:
                self._sleep(delay)
            except Exception:
                # A sleep failing (e.g. interrupted) should not kill the loop.
                time.sleep(min(delay, 0.1))


class CaptureWorker:
    """Background thread host for a :class:`FrameSource`."""

    def __init__(self, source: FrameSource, *, join_timeout_s: float = 5.0) -> None:
        self._source = source
        self._join_timeout_s = float(join_timeout_s)
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    @property
    def source(self) -> FrameSource:
        return self._source

    @property
    def camera_id(self) -> str:
        return self._source.camera_id

    @property
    def alive(self) -> bool:
        thread = self._thread
        return bool(thread is not None and thread.is_alive())

    def start(self) -> None:
        if self.alive:
            raise RuntimeError(f"capture worker for {self.camera_id!r} is already running")
        self._stop_event = threading.Event()
        thread = threading.Thread(
            target=self._source.run,
            args=(self._stop_event,),
            name=f"capture-{self.camera_id}",
            daemon=True,
        )
        self._thread = thread
        thread.start()

    def request_stop(self) -> None:
        """Signal the capture thread to stop without joining it."""

        self._stop_event.set()

    def stop(self, timeout: float | None = None) -> bool:
        """Signal the worker to stop and join it; returns True when stopped."""

        self._stop_event.set()
        thread = self._thread
        if thread is None:
            return True
        thread.join(timeout=self._join_timeout_s if timeout is None else timeout)
        return not thread.is_alive()
