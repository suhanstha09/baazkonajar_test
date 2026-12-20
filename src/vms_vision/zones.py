"""Polygon / region gating for the vision pipeline.

Stage 2 implementation.

Per-camera polygon zones live in ``config/vision.yaml`` (validated by
``config.py``). This module turns them into runtime matchers that decide whether
a tracked detection falls inside a configured zone.

Rules (see ``docs/vision-pipeline/04-detection-tracking.md`` §5):

- Zone coordinates are normalized ``(x, y)`` pairs in ``[0, 1]`` with origin at
  the top-left of the frame.
- Polygons must be simple (no self-intersection) with at least three points.
  :func:`validate_polygon` raises :class:`ZoneError` with a clear message.
- Point-in-polygon is boundary-inclusive: points on an edge or vertex count as
  inside.
- The box anchor defaults to ``bottom_center`` (feet/wheels touch the ground
  region) and can be switched to ``center`` through ``zones.anchor``.
- A zone with an empty ``labels`` tuple matches every label; otherwise only
  detections whose label is listed for that zone can match it.
- Cameras with no zones pass every detection. When a camera has zones, a
  detection must hit at least one zone if ``zones.require_match`` is true or the
  camera override sets ``zones_required: true``. Setting ``zones_required``
  without any zones for that camera is rejected when the matcher is built.
- Zone checks happen after tracking and before event emission / plate gating;
  the matcher is pure Python and stdlib-only.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from .config import ZoneConfig, ZonesConfig

__all__ = [
    "ANCHORS",
    "Zone",
    "ZoneError",
    "ZoneMatcher",
    "box_anchor",
    "point_in_polygon",
    "point_on_segment",
    "validate_polygon",
]

ANCHORS = ("bottom_center", "center")
_EPS = 1e-9


class ZoneError(ValueError):
    """Raised for an invalid polygon, zone definition, or matcher setup."""


def _as_point(value: Any, name: str) -> tuple[float, float]:
    if isinstance(value, (str, bytes)) or len(value) != 2:  # type: ignore[arg-type]
        raise ZoneError(f"{name} must be an (x, y) pair")
    x_raw, y_raw = value
    if isinstance(x_raw, bool) or not isinstance(x_raw, (int, float)):
        raise ZoneError(f"{name}.x must be a number")
    if isinstance(y_raw, bool) or not isinstance(y_raw, (int, float)):
        raise ZoneError(f"{name}.y must be a number")
    x = float(x_raw)
    y = float(y_raw)
    if not math.isfinite(x) or not math.isfinite(y):
        raise ZoneError(f"{name} must be finite")
    if not 0.0 <= x <= 1.0 or not 0.0 <= y <= 1.0:
        raise ZoneError(f"{name} must be within [0, 1], got ({x}, {y})")
    return x, y


def _polygon_area(points: Sequence[tuple[float, float]]) -> float:
    area = 0.0
    count = len(points)
    for index in range(count):
        x1, y1 = points[index]
        x2, y2 = points[(index + 1) % count]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def _cross(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def point_on_segment(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    *,
    eps: float = _EPS,
) -> bool:
    """Return True when ``(px, py)`` lies on segment ``(a, b)`` (inclusive)."""

    cross = _cross(ax, ay, bx, by, px, py)
    length = math.hypot(bx - ax, by - ay)
    if abs(cross) > eps * max(1.0, length):
        return False
    return (
        min(ax, bx) - eps <= px <= max(ax, bx) + eps
        and min(ay, by) - eps <= py <= max(ay, by) + eps
    )


def _segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    """Return True when closed segments ``ab`` and ``cd`` share any point."""

    if (
        point_on_segment(c[0], c[1], a[0], a[1], b[0], b[1])
        or point_on_segment(d[0], d[1], a[0], a[1], b[0], b[1])
        or point_on_segment(a[0], a[1], c[0], c[1], d[0], d[1])
        or point_on_segment(b[0], b[1], c[0], c[1], d[0], d[1])
    ):
        return True
    d1 = _cross(c[0], c[1], d[0], d[1], a[0], a[1])
    d2 = _cross(c[0], c[1], d[0], d[1], b[0], b[1])
    d3 = _cross(a[0], a[1], b[0], b[1], c[0], c[1])
    d4 = _cross(a[0], a[1], b[0], b[1], d[0], d[1])
    return ((d1 > _EPS and d2 < -_EPS) or (d1 < -_EPS and d2 > _EPS)) and (
        (d3 > _EPS and d4 < -_EPS) or (d3 < -_EPS and d4 > _EPS)
    )


def validate_polygon(
    points: Iterable[Sequence[float]], *, name: str = "polygon"
) -> tuple[tuple[float, float], ...]:
    """Validate a simple polygon and return immutable ``(x, y)`` points."""

    try:
        raw_points = list(points)
    except TypeError as exc:
        raise ZoneError(f"{name} must be an iterable of (x, y) points") from exc
    if len(raw_points) < 3:
        raise ZoneError(f"{name} must contain at least 3 points, got {len(raw_points)}")
    parsed = tuple(_as_point(point, f"{name}[{index}]") for index, point in enumerate(raw_points))

    count = len(parsed)
    for index in range(count):
        a = parsed[index]
        b = parsed[(index + 1) % count]
        if math.hypot(b[0] - a[0], b[1] - a[1]) <= _EPS:
            raise ZoneError(f"{name} has a zero-length edge at index {index}")
    for i in range(count):
        a = parsed[i]
        b = parsed[(i + 1) % count]
        for j in range(i + 2, count):
            if i == 0 and j == count - 1:
                continue  # adjacent closing edge shares vertex a
            c = parsed[j]
            d = parsed[(j + 1) % count]
            if _segments_intersect(a, b, c, d):
                raise ZoneError(
                    f"{name} is self-intersecting (edges {i} and {j})"
                )
    if _polygon_area(parsed) <= _EPS:
        raise ZoneError(f"{name} has zero area")
    return parsed


def point_in_polygon(
    x: float, y: float, points: Sequence[tuple[float, float]]
) -> bool:
    """Boundary-inclusive point-in-polygon test (even-odd ray casting)."""

    if not math.isfinite(x) or not math.isfinite(y):
        return False
    count = len(points)
    if count < 3:
        return False
    inside = False
    for index in range(count):
        ax, ay = points[index]
        bx, by = points[(index + 1) % count]
        if point_on_segment(x, y, ax, ay, bx, by):
            return True
        if (ay > y) != (by > y):
            # x coordinate of the edge intersection with the horizontal line y
            intersection_x = ax + (y - ay) * (bx - ax) / (by - ay)
            if x < intersection_x:
                inside = not inside
    return inside


def box_anchor(
    x: float, y: float, w: float, h: float, anchor: str = "bottom_center"
) -> tuple[float, float]:
    """Return the normalized anchor point for a normalized xywh box."""

    if anchor not in ANCHORS:
        raise ZoneError(f"anchor must be one of {list(ANCHORS)}, got {anchor!r}")
    cx = x + w / 2.0
    if anchor == "center":
        return min(1.0, max(0.0, cx)), min(1.0, max(0.0, y + h / 2.0))
    return min(1.0, max(0.0, cx)), min(1.0, max(0.0, y + h))


@dataclass(frozen=True, slots=True)
class Zone:
    """A validated polygon zone with an optional label allowlist."""

    name: str
    points: tuple[tuple[float, float], ...]
    labels: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ZoneError("zone name must be a non-empty string")
        validated = validate_polygon(self.points, name=f"zone {self.name!r}")
        object.__setattr__(self, "points", validated)
        if isinstance(self.labels, str):
            raise ZoneError("zone labels must be a collection of strings")
        labels = frozenset(self.labels)
        for label in labels:
            if not isinstance(label, str) or not label.strip():
                raise ZoneError("zone labels must be non-empty strings")
        object.__setattr__(self, "labels", labels)

    @classmethod
    def from_config(cls, config: ZoneConfig) -> "Zone":
        if not isinstance(config, ZoneConfig):
            raise ZoneError("config must be a ZoneConfig")
        return cls(
            name=config.name,
            points=config.points,
            labels=frozenset(config.labels),
        )

    def label_allowed(self, label: str) -> bool:
        return not self.labels or label in self.labels

    def contains_point(self, x: float, y: float) -> bool:
        return point_in_polygon(x, y, self.points)

    def matches(
        self,
        label: str,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        anchor: str = "bottom_center",
    ) -> bool:
        if not self.label_allowed(label):
            return False
        ax, ay = box_anchor(x, y, w, h, anchor)
        return self.contains_point(ax, ay)


class ZoneMatcher:
    """Per-camera zone gate built from validated :class:`Zone` objects."""

    def __init__(
        self,
        zones: Sequence[Zone],
        *,
        anchor: str = "bottom_center",
        require_match: bool = True,
        camera_zones_required: bool = False,
        camera_id: str | None = None,
    ) -> None:
        if anchor not in ANCHORS:
            raise ZoneError(f"anchor must be one of {list(ANCHORS)}, got {anchor!r}")
        parsed: list[Zone] = []
        seen: set[str] = set()
        for index, zone in enumerate(zones):
            if not isinstance(zone, Zone):
                raise ZoneError(f"zones[{index}] must be a Zone")
            if zone.name in seen:
                raise ZoneError(f"duplicate zone name {zone.name!r}")
            seen.add(zone.name)
            parsed.append(zone)
        if camera_zones_required and not parsed:
            raise ZoneError(
                f"camera {camera_id or '<unknown>'!r} sets zones_required but has no zones"
            )
        self._camera_id = camera_id
        self._zones = tuple(parsed)
        self._anchor = anchor
        self._require_match = bool(parsed) and (
            bool(require_match) or bool(camera_zones_required)
        )

    @classmethod
    def from_config(
        cls,
        config: ZonesConfig,
        camera_id: str,
        *,
        zones_required: bool = False,
    ) -> "ZoneMatcher":
        if not isinstance(config, ZonesConfig):
            raise ZoneError("config must be a ZonesConfig")
        raw_zones = config.cameras.get(camera_id, ())
        zones = [Zone.from_config(item) for item in raw_zones]
        return cls(
            zones,
            anchor=config.anchor,
            require_match=config.require_match,
            camera_zones_required=zones_required,
            camera_id=camera_id,
        )

    @property
    def camera_id(self) -> str | None:
        return self._camera_id

    @property
    def zones(self) -> tuple[Zone, ...]:
        return self._zones

    @property
    def anchor(self) -> str:
        return self._anchor

    @property
    def require_match(self) -> bool:
        return self._require_match

    def match(
        self,
        label: str,
        x: float,
        y: float,
        w: float,
        h: float,
    ) -> tuple[str, ...]:
        """Return names of zones hit by the detection box (possibly empty)."""

        return tuple(
            zone.name
            for zone in self._zones
            if zone.matches(label, x, y, w, h, anchor=self._anchor)
        )

    def allows(
        self,
        label: str,
        x: float,
        y: float,
        w: float,
        h: float,
    ) -> tuple[bool, tuple[str, ...]]:
        """Return ``(allowed, zone_hits)`` for one detection."""

        hits = self.match(label, x, y, w, h)
        if not self._zones or not self._require_match:
            return True, hits
        return bool(hits), hits

    def describe(self) -> dict[str, Any]:
        return {
            "camera_id": self._camera_id,
            "zones": [
                {
                    "name": zone.name,
                    "points": [list(point) for point in zone.points],
                    "labels": sorted(zone.labels),
                }
                for zone in self._zones
            ],
            "anchor": self._anchor,
            "require_match": self._require_match,
        }
