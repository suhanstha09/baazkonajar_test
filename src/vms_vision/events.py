"""Event sinks for the vision pipeline — Stage 2 implementation.

Event envelope (see ``docs/vision-pipeline/10-vms-integration.md`` §3)::

    {
      "schema_version": 1,
      "event_type": "tracked_detection",
      "camera_id": "cam1",
      "emitted_at_wall": 1790000000.0,
      "data": {...}
    }

Stage 2 provides:

- Envelope builders (:func:`build_event`, :func:`tracked_detection_event`,
  :func:`plate_ocr_result_event`, :func:`camera_status_event`,
  :func:`telemetry_alert_event`).
- Recursive :func:`sanitize_event_data` that drops raw frames/images and
  credential-like keys and strips userinfo from URLs in string values.
- :class:`JsonlEventSink` built on the rotating writer from ``telemetry.py``
  (size-bounded, fixed file count); plus :class:`NullEventSink` for tests.
- :class:`EventDispatcher`: a bounded queue (default from
  ``queues.event_maxsize``) consumed by one background thread. ``submit`` never
  blocks tracking; when full, the oldest pending event is dropped and counted.
- ``create_event_sink`` resolves ``events.sink``. Only ``jsonl`` is supported
  in Stage 2; ``sqlite`` and ``adapter_webhook`` fail loudly with
  :class:`EventError` until their approved stage.

No raw frames, crop bytes, credentials, or RTSP URLs with credentials are ever
written to events.
"""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from .config import EventsConfig
from .contracts import SCHEMA_VERSION, PlateOcrResult, TrackedDetection
from .frame_sources import redact_url
from .queues import BoundedQueue, PutStatus, QueueClosedError
from .telemetry import JsonlRotatingWriter

__all__ = [
    "EVENT_TYPES",
    "EventDispatcher",
    "EventError",
    "EventSink",
    "JsonlEventSink",
    "NullEventSink",
    "build_event",
    "camera_status_event",
    "create_event_sink",
    "plate_ocr_result_event",
    "sanitize_event_data",
    "telemetry_alert_event",
    "tracked_detection_event",
]

EVENT_TYPES = frozenset(
    {
        "tracked_detection",
        "plate_ocr_result",
        "camera_status",
        "telemetry_alert",
    }
)

_SENSITIVE_KEYS = frozenset(
    {
        "url",
        "uri",
        "rtsp",
        "rtsp_url",
        "source_url",
        "password",
        "passwd",
        "secret",
        "token",
        "authorization",
        "credentials",
        "api_key",
        "apikey",
        "image",
        "frame",
        "jpeg",
        "jpg",
        "png",
        "crop",
    }
)
_SENSITIVE_SUFFIXES = ("_password", "_passwd", "_secret", "_token", "_credentials", "_api_key")


class EventError(RuntimeError):
    """Raised for unsupported sinks or malformed event envelopes."""


_SENSITIVE_PARTS = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "token",
        "credential",
        "credentials",
        "authorization",
        "apikey",
    }
)


def _is_sensitive_key(key: str) -> bool:
    lowered = key.strip().lower()
    if lowered in _SENSITIVE_KEYS or lowered.endswith(_SENSITIVE_SUFFIXES):
        return True
    parts = [part for part in re.split(r"[^a-z0-9]+", lowered) if part]
    return any(part in _SENSITIVE_PARTS for part in parts)


def sanitize_event_data(value: Any) -> Any:
    """Recursively strip sensitive keys and redact credentials in strings.

    Mappings lose keys that look like URLs, credentials, or raw image payloads.
    Strings pass through :func:`redact_url` to remove ``user:pass@`` segments.
    Tuples become lists for JSON friendliness.
    """

    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if _is_sensitive_key(key_text):
                continue
            cleaned[key_text] = sanitize_event_data(item)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [sanitize_event_data(item) for item in value]
    if isinstance(value, str):
        return redact_url(value)
    if isinstance(value, (bool, int, float)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    return redact_url(str(value))


def build_event(
    event_type: str,
    camera_id: str,
    data: Mapping[str, Any],
    *,
    emitted_at_wall: float | None = None,
) -> dict[str, Any]:
    """Build and sanitize one event envelope."""

    if event_type not in EVENT_TYPES:
        raise EventError(
            f"event_type must be one of {sorted(EVENT_TYPES)}, got {event_type!r}"
        )
    if not isinstance(camera_id, str) or not camera_id.strip():
        raise EventError("camera_id must be a non-empty string")
    if not isinstance(data, Mapping):
        raise EventError(f"data must be a mapping, got {type(data).__name__}")
    emitted = time.time() if emitted_at_wall is None else float(emitted_at_wall)
    if emitted < 0.0 or emitted != emitted or emitted in (float("inf"), float("-inf")):
        raise EventError("emitted_at_wall must be a finite non-negative timestamp")
    return {
        "schema_version": SCHEMA_VERSION,
        "event_type": event_type,
        "camera_id": camera_id,
        "emitted_at_wall": emitted,
        "data": sanitize_event_data(data),
    }


def tracked_detection_event(
    tracked: TrackedDetection, *, emitted_at_wall: float | None = None
) -> dict[str, Any]:
    if not isinstance(tracked, TrackedDetection):
        raise EventError("tracked must be a TrackedDetection")
    data = {
        "track_id": tracked.track_id,
        "frame_seq": tracked.frame_seq,
        "label": tracked.label,
        "kind": tracked.kind.value if tracked.kind is not None else None,
        "x": tracked.x,
        "y": tracked.y,
        "w": tracked.w,
        "h": tracked.h,
        "confidence": tracked.confidence,
        "hits": tracked.hits,
        "lost": tracked.lost,
        "zone_hits": list(tracked.zone_hits),
        "captured_at_monotonic": tracked.captured_at_monotonic,
        "captured_at_wall": tracked.captured_at_wall,
        "clip_id": tracked.clip_id,
    }
    return build_event(
        "tracked_detection",
        tracked.camera_id,
        data,
        emitted_at_wall=emitted_at_wall,
    )


def plate_ocr_result_event(
    result: PlateOcrResult, *, emitted_at_wall: float | None = None
) -> dict[str, Any]:
    if not isinstance(result, PlateOcrResult):
        raise EventError("result must be a PlateOcrResult")
    data = result.to_dict()
    data.pop("schema_version", None)
    data.pop("camera_id", None)
    return build_event(
        "plate_ocr_result",
        result.camera_id,
        data,
        emitted_at_wall=emitted_at_wall,
    )


def camera_status_event(
    camera_id: str,
    status: Mapping[str, Any],
    *,
    emitted_at_wall: float | None = None,
) -> dict[str, Any]:
    if not isinstance(status, Mapping):
        raise EventError("status must be a mapping")
    return build_event(
        "camera_status", camera_id, dict(status), emitted_at_wall=emitted_at_wall
    )


def telemetry_alert_event(
    camera_id: str,
    alert: Mapping[str, Any],
    *,
    emitted_at_wall: float | None = None,
) -> dict[str, Any]:
    if not isinstance(alert, Mapping):
        raise EventError("alert must be a mapping")
    return build_event(
        "telemetry_alert", camera_id, dict(alert), emitted_at_wall=emitted_at_wall
    )


# ---------------------------------------------------------------------------
# Sinks
# ---------------------------------------------------------------------------


class EventSink(Protocol):
    def write(self, event: Mapping[str, Any]) -> None:
        ...

    def close(self) -> None:
        ...


class JsonlEventSink:
    """Append-only JSONL sink with size rotation and a bounded file count."""

    def __init__(
        self,
        path: str | Path,
        *,
        max_bytes: int = 64 * 1024 * 1024,
        keep_files: int = 20,
        fsync: bool = False,
    ) -> None:
        self._writer = JsonlRotatingWriter(
            path, max_bytes=max_bytes, keep_files=keep_files, fsync=fsync
        )

    @property
    def path(self) -> Path:
        return self._writer.path

    @property
    def current_size(self) -> int:
        return self._writer.current_size

    def write(self, event: Mapping[str, Any]) -> None:
        if not isinstance(event, Mapping):
            raise EventError(
                f"event must be a mapping, got {type(event).__name__}"
            )
        self._writer.write(event)

    def close(self) -> None:
        self._writer.close()


class NullEventSink:
    """Sink that discards events (useful for tests and disabled pipelines)."""

    def __init__(self) -> None:
        self.written = 0
        self.closed = False

    def write(self, event: Mapping[str, Any]) -> None:
        self.written += 1

    def close(self) -> None:
        self.closed = True


def create_event_sink(
    config: EventsConfig, *, root: str | Path = "."
) -> EventSink:
    """Build the configured sink, failing loudly for unimplemented sinks."""

    if not isinstance(config, EventsConfig):
        raise EventError("config must be an EventsConfig")
    if config.sink == "jsonl":
        path = Path(config.jsonl_path)
        if not path.is_absolute():
            path = Path(root) / path
        return JsonlEventSink(
            path,
            max_bytes=config.max_file_mb * 1024 * 1024,
            keep_files=config.keep_files,
        )
    raise EventError(
        f"events.sink={config.sink!r} is not implemented in Stage 2; "
        "supported sink is 'jsonl'"
    )


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


class EventDispatcher:
    """Bounded async event queue with a single writer thread.

    ``submit`` copies the envelope and enqueues it without blocking; when the
    queue is full the oldest pending event is dropped (and counted). One
    background thread drains it into the sink. ``close`` stops new submissions,
    drains remaining events, and closes the sink.
    """

    def __init__(
        self,
        sink: EventSink,
        *,
        maxsize: int = 512,
        name: str = "events",
    ) -> None:
        self._sink = sink
        self._queue: BoundedQueue[dict[str, Any]] = BoundedQueue(
            maxsize, name=name, drop_oldest=True
        )
        self._lock = threading.Lock()
        self._done = threading.Condition(self._lock)
        self._submitted = 0
        self._dropped = 0
        self._written = 0
        self._errors = 0
        self._last_error: str | None = None
        self._thread: threading.Thread | None = None
        self._closing = False
        self._closed = False

    @property
    def sink(self) -> EventSink:
        return self._sink

    @property
    def queue_depth(self) -> int:
        return self._queue.depth

    @property
    def queue_maxsize(self) -> int:
        return self._queue.maxsize

    @property
    def dropped_count(self) -> int:
        return self._queue.dropped_count

    @property
    def running(self) -> bool:
        thread = self._thread
        return bool(thread is not None and thread.is_alive())

    def start(self) -> "EventDispatcher":
        with self._lock:
            if self._closing or self._closed:
                raise EventError("dispatcher is closed")
            if self._thread is not None and self._thread.is_alive():
                return self
            self._thread = threading.Thread(
                target=self._run, name="event-writer", daemon=True
            )
            self._thread.start()
        return self

    def submit(self, event: Mapping[str, Any]) -> PutStatus:
        """Enqueue an event without blocking. Returns the queue put status."""

        if not isinstance(event, Mapping):
            raise EventError(f"event must be a mapping, got {type(event).__name__}")
        status = self._queue.put(dict(event))
        with self._lock:
            if status is PutStatus.INSERTED:
                self._submitted += 1
            elif status is PutStatus.REPLACED:
                self._submitted += 1
                self._dropped += 1
        return status

    def _run(self) -> None:
        while True:
            try:
                event = self._queue.get()
            except QueueClosedError:
                return
            try:
                self._sink.write(event)
            except Exception as exc:
                with self._done:
                    self._errors += 1
                    self._last_error = redact_url(
                        f"{type(exc).__name__}: {exc}"
                    )
                    self._done.notify_all()
            else:
                with self._done:
                    self._written += 1
                    self._done.notify_all()

    def flush(self, timeout: float = 2.0) -> bool:
        """Wait until all submitted events have been handled or timeout."""

        deadline = time.monotonic() + max(0.0, timeout)
        with self._done:
            target = self._submitted - self._dropped
            while self._written + self._errors < target:
                if not self.running:
                    target = self._submitted - self._dropped
                    if self._written + self._errors >= target:
                        return True
                    return False
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._done.wait(min(remaining, 0.05))
            return True

    def close(self, timeout: float = 5.0) -> bool:
        """Stop accepting events, drain the queue, and close the sink."""

        with self._lock:
            if self._closed:
                return True
            self._closing = True
            thread = self._thread
        self._queue.close()
        if thread is not None:
            thread.join(max(0.0, timeout))
            if thread.is_alive():
                return False
        try:
            self._sink.close()
        finally:
            with self._lock:
                self._closed = True
                self._done.notify_all()
        return True

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            submitted = self._submitted
            written = self._written
            errors = self._errors
            last_error = self._last_error
            running = bool(self._thread is not None and self._thread.is_alive())
            closed = self._closed
        return {
            "running": running,
            "closed": closed,
            "submitted": submitted,
            "written": written,
            "errors": errors,
            "dropped": self._queue.dropped_count,
            "depth": self._queue.depth,
            "maxsize": self._queue.maxsize,
            "last_error": last_error,
        }
