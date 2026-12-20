"""Boundary contracts for the vision pipeline.

Stage 1 implementation.

These dataclasses are the only types that cross module boundaries. They are
deliberately dependency-free: no NumPy import, no OpenCV, no CUDA, no OCR, no
network, and no filesystem side effects. ``FramePacket.image`` is typed as
``Any`` so tests and callers can supply a NumPy array without forcing a heavy
import here; when the object exposes a ``shape`` attribute it is validated
against ``height``/``width``.

Conventions (see ``docs/vision-pipeline/02-contracts.md``):

- Boxes are normalized floats in ``[0, 1]`` relative to the frame, origin
  top-left. Out-of-range boxes are clamped on construction and rejected if the
  result would be empty.
- Wall-clock timestamps are UTC epoch seconds. Durations use
  ``time.monotonic()`` seconds and must not be mixed with wall time.
- ``to_dict()`` never includes the raw frame or credentials.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "SCHEMA_VERSION",
    "FrameSource",
    "FramePacket",
    "KNOWN_LABELS",
    "PERSON_LABELS",
    "PLATE_LABELS",
    "PlateOcrResult",
    "PlateRead",
    "TrackKind",
    "TrackedDetection",
    "VEHICLE_LABELS",
    "kind_for_label",
]

SCHEMA_VERSION = 1

PERSON_LABELS = frozenset({"person"})
VEHICLE_LABELS = frozenset({"bicycle", "car", "motorcycle", "bus", "truck"})
PLATE_LABELS = frozenset({"license_plate"})
KNOWN_LABELS = PERSON_LABELS | VEHICLE_LABELS | PLATE_LABELS


class TrackKind(str, Enum):
    """Broad category used by events, gates, and UI filters."""

    PERSON = "person"
    VEHICLE = "vehicle"
    LICENSE_PLATE = "license_plate"
    OTHER = "other"


class FrameSource(str, Enum):
    """Which MediaMTX path a frame came from."""

    SUB = "sub"
    MAIN = "main"


def kind_for_label(label: str) -> TrackKind:
    """Map a detector label to its broad kind.

    Unknown labels map to ``TrackKind.OTHER``. ``TrackedDetection`` itself
    rejects labels outside :data:`KNOWN_LABELS`; this helper is exported for
    detector adapters that need to classify before constructing a contract.
    """

    if label in PERSON_LABELS:
        return TrackKind.PERSON
    if label in VEHICLE_LABELS:
        return TrackKind.VEHICLE
    if label in PLATE_LABELS:
        return TrackKind.LICENSE_PLATE
    return TrackKind.OTHER


def _require_str(value: Any, name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string, got {type(value).__name__}")
    if not allow_empty and not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_number(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {number}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {number}")
    return number


def _clamp01(value: Any, name: str) -> float:
    number = _require_number(value, name)
    return max(0.0, min(1.0, number))


def _normalized_box(
    x: Any, y: Any, w: Any, h: Any
) -> tuple[float, float, float, float]:
    """Validate and clamp a normalized box, rejecting empty results."""

    xf = _clamp01(x, "x")
    yf = _clamp01(y, "y")
    wf = _require_number(w, "w", minimum=0.0)
    hf = _require_number(h, "h", minimum=0.0)
    if wf <= 0.0:
        raise ValueError("w must be > 0")
    if hf <= 0.0:
        raise ValueError("h must be > 0")
    # Keep the box inside the frame without moving its origin.
    wf = min(wf, 1.0 - xf)
    hf = min(hf, 1.0 - yf)
    if wf <= 0.0 or hf <= 0.0:
        raise ValueError("box is empty after clamping to the frame")
    return xf, yf, wf, hf


def _optional_str(value: Any, name: str) -> str | None:
    if value is None:
        return None
    return _require_str(value, name)


def _str_tuple(value: Any, name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        raise ValueError(f"{name} must be an iterable of strings, not a string")
    if not isinstance(value, Iterable):
        raise ValueError(f"{name} must be an iterable of strings")
    result: list[str] = []
    for index, item in enumerate(value):
        result.append(_require_str(item, f"{name}[{index}]"))
    return tuple(result)


@dataclass(slots=True)
class FramePacket:
    """One decoded frame plus provenance.

    ``image`` is owned by the producer and must not be retained by consumers
    after processing. It is normally a BGR ``uint8`` NumPy array of shape
    ``(height, width, 3)``; the shape is checked when available.
    """

    camera_id: str
    frame_seq: int
    captured_at_monotonic: float
    captured_at_wall: float
    width: int
    height: int
    image: Any
    source: FrameSource | str = FrameSource.SUB
    media_ts: float | None = None
    clip_id: str | None = None

    def __post_init__(self) -> None:
        self.camera_id = _require_str(self.camera_id, "camera_id")
        self.frame_seq = _require_int(self.frame_seq, "frame_seq", minimum=0)
        self.captured_at_monotonic = _require_number(
            self.captured_at_monotonic, "captured_at_monotonic", minimum=0.0
        )
        self.captured_at_wall = _require_number(
            self.captured_at_wall, "captured_at_wall", minimum=0.0
        )
        self.width = _require_int(self.width, "width", minimum=1)
        self.height = _require_int(self.height, "height", minimum=1)
        if self.image is None:
            raise ValueError("image must not be None")

        shape = getattr(self.image, "shape", None)
        if shape is not None:
            try:
                image_height = int(shape[0])
                image_width = int(shape[1])
            except (TypeError, ValueError, IndexError) as exc:
                raise ValueError(
                    "image.shape must expose at least (height, width)"
                ) from exc
            if image_height != self.height or image_width != self.width:
                raise ValueError(
                    "image shape does not match FramePacket dimensions: "
                    f"got {(image_height, image_width)}, "
                    f"expected {(self.height, self.width)}"
                )

        try:
            self.source = FrameSource(self.source)
        except ValueError as exc:
            raise ValueError(
                f"source must be one of {[item.value for item in FrameSource]}"
            ) from exc

        if self.media_ts is not None:
            self.media_ts = _require_number(self.media_ts, "media_ts")
        self.clip_id = _optional_str(self.clip_id, "clip_id")

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata for events/logs. Never includes ``image``."""

        return {
            "schema_version": SCHEMA_VERSION,
            "camera_id": self.camera_id,
            "frame_seq": self.frame_seq,
            "captured_at_monotonic": self.captured_at_monotonic,
            "captured_at_wall": self.captured_at_wall,
            "width": self.width,
            "height": self.height,
            "source": self.source.value,
            "media_ts": self.media_ts,
            "clip_id": self.clip_id,
        }


@dataclass(slots=True)
class TrackedDetection:
    """A tracked detection emitted by the per-camera tracker.

    ``kind`` may be omitted; it is inferred from ``label``. Supplying an
    inconsistent ``kind`` is an error rather than silently relabeling.
    """

    camera_id: str
    track_id: int
    frame_seq: int
    captured_at_monotonic: float
    captured_at_wall: float
    label: str
    x: float
    y: float
    w: float
    h: float
    confidence: float
    hits: int
    lost: bool
    kind: TrackKind | None = None
    zone_hits: tuple[str, ...] = ()
    clip_id: str | None = None

    def __post_init__(self) -> None:
        self.camera_id = _require_str(self.camera_id, "camera_id")
        self.track_id = _require_int(self.track_id, "track_id", minimum=0)
        self.frame_seq = _require_int(self.frame_seq, "frame_seq", minimum=0)
        self.captured_at_monotonic = _require_number(
            self.captured_at_monotonic, "captured_at_monotonic", minimum=0.0
        )
        self.captured_at_wall = _require_number(
            self.captured_at_wall, "captured_at_wall", minimum=0.0
        )

        label = _require_str(self.label, "label").strip().lower()
        if label not in KNOWN_LABELS:
            raise ValueError(
                f"label must be one of {sorted(KNOWN_LABELS)}, got {self.label!r}"
            )
        self.label = label

        inferred = kind_for_label(label)
        if self.kind is None:
            self.kind = inferred
        else:
            try:
                self.kind = TrackKind(self.kind)
            except ValueError as exc:
                raise ValueError(
                    f"kind must be one of {[item.value for item in TrackKind]}"
                ) from exc
            if self.kind is not inferred:
                raise ValueError(
                    f"kind {self.kind.value!r} does not match label {label!r}"
                )

        self.x, self.y, self.w, self.h = _normalized_box(
            self.x, self.y, self.w, self.h
        )
        self.confidence = _require_number(
            self.confidence, "confidence", minimum=0.0, maximum=1.0
        )
        self.hits = _require_int(self.hits, "hits", minimum=0)
        if not isinstance(self.lost, bool):
            raise ValueError("lost must be a bool")
        self.zone_hits = _str_tuple(self.zone_hits, "zone_hits")
        self.clip_id = _optional_str(self.clip_id, "clip_id")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "camera_id": self.camera_id,
            "track_id": self.track_id,
            "frame_seq": self.frame_seq,
            "captured_at_monotonic": self.captured_at_monotonic,
            "captured_at_wall": self.captured_at_wall,
            "label": self.label,
            "kind": self.kind.value if self.kind is not None else None,
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "confidence": self.confidence,
            "hits": self.hits,
            "lost": self.lost,
            "zone_hits": list(self.zone_hits),
            "clip_id": self.clip_id,
        }


@dataclass(slots=True)
class PlateRead:
    """One OCR read for a plate crop.

    ``text`` may be empty when the engine returned no usable characters; such
    reads are still recorded for auditing but must not win aggregation.
    """

    text: str
    raw_text: str
    confidence: float
    sharpness: float
    detector_confidence: float
    captured_at_monotonic: float
    crop_path: str | None = None

    def __post_init__(self) -> None:
        self.text = _require_str(self.text, "text", allow_empty=True)
        self.raw_text = _require_str(self.raw_text, "raw_text", allow_empty=True)
        self.confidence = _require_number(
            self.confidence, "confidence", minimum=0.0, maximum=1.0
        )
        self.sharpness = _require_number(self.sharpness, "sharpness", minimum=0.0)
        self.detector_confidence = _require_number(
            self.detector_confidence, "detector_confidence", minimum=0.0, maximum=1.0
        )
        self.captured_at_monotonic = _require_number(
            self.captured_at_monotonic, "captured_at_monotonic", minimum=0.0
        )
        self.crop_path = _optional_str(self.crop_path, "crop_path")

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "raw_text": self.raw_text,
            "confidence": self.confidence,
            "sharpness": self.sharpness,
            "detector_confidence": self.detector_confidence,
            "captured_at_monotonic": self.captured_at_monotonic,
            "crop_path": self.crop_path,
        }


@dataclass(slots=True)
class PlateOcrResult:
    """Aggregated OCR output for one plate track."""

    camera_id: str
    track_id: int
    plate_text: str
    confidence: float
    reads: tuple[PlateRead, ...] | Sequence[PlateRead]
    first_seen_monotonic: float
    last_seen_monotonic: float
    captured_at_wall: float
    box: tuple[float, float, float, float] | Sequence[float]
    engine: str
    crop_path: str | None = None
    clip_id: str | None = None

    def __post_init__(self) -> None:
        self.camera_id = _require_str(self.camera_id, "camera_id")
        self.track_id = _require_int(self.track_id, "track_id", minimum=0)
        self.plate_text = _require_str(self.plate_text, "plate_text").strip()
        if not self.plate_text:
            raise ValueError("plate_text must be non-empty")
        self.confidence = _require_number(
            self.confidence, "confidence", minimum=0.0, maximum=1.0
        )

        if isinstance(self.reads, PlateRead):
            raise ValueError("reads must be a sequence of PlateRead, not a single read")
        reads = tuple(self.reads)
        if not reads:
            raise ValueError("reads must contain at least one PlateRead")
        for index, read in enumerate(reads):
            if not isinstance(read, PlateRead):
                raise ValueError(f"reads[{index}] must be a PlateRead")
        self.reads = reads

        self.first_seen_monotonic = _require_number(
            self.first_seen_monotonic, "first_seen_monotonic", minimum=0.0
        )
        self.last_seen_monotonic = _require_number(
            self.last_seen_monotonic, "last_seen_monotonic", minimum=0.0
        )
        if self.last_seen_monotonic < self.first_seen_monotonic:
            raise ValueError(
                "last_seen_monotonic must be >= first_seen_monotonic"
            )
        self.captured_at_wall = _require_number(
            self.captured_at_wall, "captured_at_wall", minimum=0.0
        )

        if isinstance(self.box, (str, bytes)) or len(self.box) != 4:
            raise ValueError("box must contain exactly four numbers (x, y, w, h)")
        self.box = _normalized_box(*self.box)

        self.engine = _require_str(self.engine, "engine").strip().lower()
        self.crop_path = _optional_str(self.crop_path, "crop_path")
        self.clip_id = _optional_str(self.clip_id, "clip_id")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "camera_id": self.camera_id,
            "track_id": self.track_id,
            "plate_text": self.plate_text,
            "confidence": self.confidence,
            "reads": [read.to_dict() for read in self.reads],
            "first_seen_monotonic": self.first_seen_monotonic,
            "last_seen_monotonic": self.last_seen_monotonic,
            "captured_at_wall": self.captured_at_wall,
            "box": list(self.box),
            "crop_path": self.crop_path,
            "engine": self.engine,
            "clip_id": self.clip_id,
        }
