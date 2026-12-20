"""Per-camera multi-object tracking (ByteTrack-style) — Stage 2 implementation.

Baseline behavior (see ``docs/vision-pipeline/04-detection-tracking.md`` §4):

- One :class:`ByteTrackTracker` per camera. ``track_id`` values are stable,
  monotonic per camera starting at 1.
- Two-stage association: high-confidence detections (``>= track_high_thresh``)
  are matched first against all live tracks; low-confidence detections
  (``track_low_thresh <= conf < track_high_thresh``) are then used only to
  recover active confirmed tracks. Low-confidence detections never spawn new
  tracks.
- Association similarity is IoU, with a center-distance contribution for tiny
  boxes (distant people/vehicles). ``tracker.match_thresh`` is the maximum
  association cost (``1 - similarity``), matching ByteTrack's convention: the
  default 0.8 accepts IoU >= 0.2.
- Motion model: a constant-velocity Kalman filter per box coordinate
  (center-x, center-y, width, height), implemented with plain Python floats so
  the tracker stays stdlib-only and CPU-light.
- Lifecycle: tentative → confirmed → lost/coasting → removed. Tracks need
  ``min_hits`` observations before emission unless a detection is at least
  ``instant_confirm_confidence``. Lost tracks coast with predicted boxes and
  are removed once they exceed ``lost_ttl_ms`` or ``track_buffer`` missed
  frames, or leave the frame. Tentative tracks that miss a frame are dropped
  immediately.
- Output is a list of :class:`TrackedDetection` contract objects (confirmed and
  lost tracks; lost tracks carry ``lost=True``). Zone gating happens later in
  ``pipeline.py``.

BoT-SORT/ReID is intentionally not implemented in Stage 2; configuring
``tracker.kind: botsort`` fails loudly instead of silently degrading.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

from .config import TrackerConfig
from .contracts import KNOWN_LABELS, TrackedDetection
from .detector import RawDetection

__all__ = [
    "ByteTrackTracker",
    "TrackerError",
    "TrackState",
    "association_similarity",
    "box_iou",
    "create_tracker",
]

_SMALL_BOX_THRESHOLD = 0.03
_EPS = 1e-9


class TrackerError(ValueError):
    """Raised for unsupported tracker configuration or invalid input."""


class TrackState(str, Enum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"
    REMOVED = "removed"


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def box_iou(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """Intersection-over-union of two normalized ``(x, y, w, h)`` boxes."""

    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)
    iw = ix2 - ix1
    ih = iy2 - iy1
    if iw <= 1e-9 or ih <= 1e-9:
        return 0.0
    intersection = iw * ih
    union = aw * ah + bw * bh - intersection
    if union <= _EPS:
        return 0.0
    return max(0.0, min(1.0, intersection / union))


def association_similarity(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """Similarity in ``[0, 1]`` used for matching (IoU + tiny-box centers)."""

    iou = box_iou(a, b)
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    tiny = max(aw, ah) <= _SMALL_BOX_THRESHOLD or max(bw, bh) <= _SMALL_BOX_THRESHOLD
    if not tiny:
        return iou
    acx, acy = ax + aw / 2.0, ay + ah / 2.0
    bcx, bcy = bx + bw / 2.0, by + bh / 2.0
    dist = math.hypot(acx - bcx, acy - bcy)
    diag_a = math.hypot(aw, ah)
    diag_b = math.hypot(bw, bh)
    scale = max(0.5 * (diag_a + diag_b), 1e-6)
    center_similarity = max(0.0, 1.0 - dist / (2.0 * scale))
    return max(0.0, min(1.0, max(iou, 0.7 * center_similarity)))


def _clamp_box(x: float, y: float, w: float, h: float) -> tuple[float, float, float, float] | None:
    x1 = max(0.0, x)
    y1 = max(0.0, y)
    x2 = min(1.0, x + w)
    y2 = min(1.0, y + h)
    if x2 - x1 <= 1e-3 or y2 - y1 <= 1e-3:
        return None
    return x1, y1, x2 - x1, y2 - y1


# ---------------------------------------------------------------------------
# Constant-velocity Kalman filter (per box coordinate)
# ---------------------------------------------------------------------------


class _AxisKalman:
    """Two-state (position, velocity) linear Kalman filter for one axis.

    Covariance entries are kept as scalars ``p00`` (position), ``p01``
    (position/velocity) and ``p11`` (velocity). All math is plain Python.
    """

    __slots__ = ("pos", "vel", "p00", "p01", "p11", "_q_pos", "_q_vel", "_r")

    def __init__(
        self,
        value: float,
        *,
        q_pos: float,
        q_vel: float,
        r: float,
        p00: float = 0.01,
        p11: float = 1.0,
    ) -> None:
        self.pos = float(value)
        self.vel = 0.0
        self.p00 = float(p00)
        self.p01 = 0.0
        self.p11 = float(p11)
        self._q_pos = float(q_pos)
        self._q_vel = float(q_vel)
        self._r = float(r)

    def predict(self, dt: float) -> None:
        if dt <= 0.0:
            return
        self.pos = self.pos + self.vel * dt
        p00 = self.p00 + 2.0 * dt * self.p01 + dt * dt * self.p11 + self._q_pos * dt
        p01 = self.p01 + dt * self.p11
        p11 = self.p11 + self._q_vel * dt
        self.p00 = max(p00, 1e-9)
        self.p01 = p01
        self.p11 = max(p11, 1e-9)

    def update(self, measurement: float) -> None:
        innovation = float(measurement) - self.pos
        s = self.p00 + self._r
        if s <= _EPS:
            self.pos = float(measurement)
            return
        k0 = self.p00 / s
        k1 = self.p01 / s
        self.pos = self.pos + k0 * innovation
        self.vel = self.vel + k1 * innovation
        new_p00 = (1.0 - k0) * self.p00
        new_p01 = (1.0 - k0) * self.p01
        new_p11 = self.p11 - k1 * self.p01
        self.p00 = max(new_p00, 1e-9)
        self.p01 = new_p01
        self.p11 = max(new_p11, 1e-9)


def _make_axis_filters(
    cx: float, cy: float, w: float, h: float
) -> dict[str, _AxisKalman]:
    # Normalized coordinates: positions vary on a ~0.1 scale per frame,
    # velocities on a ~0.5-2.0 per second scale.
    position = dict(q_pos=1e-4, q_vel=2e-2, r=1e-4, p00=2.5e-3, p11=1.0)
    size = dict(q_pos=1e-5, q_vel=2e-3, r=2.5e-4, p00=2.5e-3, p11=0.05)
    return {
        "cx": _AxisKalman(cx, **position),
        "cy": _AxisKalman(cy, **position),
        "w": _AxisKalman(w, **size),
        "h": _AxisKalman(h, **size),
    }


# ---------------------------------------------------------------------------
# Track
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _Track:
    track_id: int
    label: str
    created_monotonic: float
    last_predict_monotonic: float
    filters: dict[str, _AxisKalman]
    state: TrackState = TrackState.TENTATIVE
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    last_seen_monotonic: float = 0.0
    last_seen_wall: float = 0.0
    last_frame_seq: int = 0
    confidence: float = 0.0
    box: tuple[float, float, float, float] = field(default=(0.0, 0.0, 0.0, 0.0))
    clip_id: str | None = None

    @classmethod
    def create(
        cls,
        *,
        track_id: int,
        detection: RawDetection,
        frame_seq: int,
        now_monotonic: float,
        now_wall: float,
        clip_id: str | None,
    ) -> "_Track":
        filters = _make_axis_filters(
            detection.x + detection.w / 2.0,
            detection.y + detection.h / 2.0,
            detection.w,
            detection.h,
        )
        return cls(
            track_id=track_id,
            label=detection.label,
            created_monotonic=now_monotonic,
            last_predict_monotonic=now_monotonic,
            filters=filters,
            hits=1,
            age=1,
            time_since_update=0,
            last_seen_monotonic=now_monotonic,
            last_seen_wall=now_wall,
            last_frame_seq=frame_seq,
            confidence=detection.confidence,
            box=(detection.x, detection.y, detection.w, detection.h),
            clip_id=clip_id,
        )

    def predict(self, now_monotonic: float) -> None:
        dt = now_monotonic - self.last_predict_monotonic
        if dt <= 0.0:
            return
        dt = min(dt, 2.0)
        for axis in self.filters.values():
            axis.predict(dt)
        self.last_predict_monotonic = now_monotonic

    def predicted_box(self) -> tuple[float, float, float, float] | None:
        f = self.filters
        cx = min(1.5, max(-0.5, f["cx"].pos))
        cy = min(1.5, max(-0.5, f["cy"].pos))
        w = min(1.0, max(0.005, f["w"].pos))
        h = min(1.0, max(0.005, f["h"].pos))
        return _clamp_box(cx - w / 2.0, cy - h / 2.0, w, h)

    def mark_matched(
        self,
        detection: RawDetection,
        *,
        frame_seq: int,
        now_monotonic: float,
        now_wall: float,
        clip_id: str | None,
        min_hits: int,
        instant_confirm_confidence: float,
    ) -> None:
        f = self.filters
        f["cx"].update(detection.x + detection.w / 2.0)
        f["cy"].update(detection.y + detection.h / 2.0)
        f["w"].update(detection.w)
        f["h"].update(detection.h)
        self.hits += 1
        self.time_since_update = 0
        self.last_seen_monotonic = now_monotonic
        self.last_seen_wall = now_wall
        self.last_frame_seq = frame_seq
        self.confidence = detection.confidence
        self.clip_id = clip_id
        self.box = (detection.x, detection.y, detection.w, detection.h)
        if self.state in (TrackState.TENTATIVE, TrackState.LOST):
            if self.hits >= min_hits or detection.confidence >= instant_confirm_confidence:
                self.state = TrackState.CONFIRMED
        elif self.state == TrackState.CONFIRMED:
            self.state = TrackState.CONFIRMED

    def mark_missed(self) -> None:
        self.time_since_update += 1
        if self.state == TrackState.TENTATIVE:
            self.state = TrackState.REMOVED
        elif self.state == TrackState.CONFIRMED:
            self.state = TrackState.LOST

    def to_detection(
        self,
        *,
        camera_id: str,
        frame_seq: int,
        now_monotonic: float,
        now_wall: float,
    ) -> TrackedDetection | None:
        box = self.box
        if self.time_since_update > 0:
            predicted = self.predicted_box()
            if predicted is not None:
                box = predicted
        x, y, w, h = box
        try:
            return TrackedDetection(
                camera_id=camera_id,
                track_id=self.track_id,
                frame_seq=frame_seq,
                captured_at_monotonic=now_monotonic,
                captured_at_wall=now_wall,
                label=self.label,
                x=x,
                y=y,
                w=w,
                h=h,
                confidence=self.confidence,
                hits=self.hits,
                lost=self.state == TrackState.LOST,
                clip_id=self.clip_id,
            )
        except ValueError:
            return None


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------


class ByteTrackTracker:
    """Per-camera ByteTrack-style multi-object tracker."""

    def __init__(self, config: TrackerConfig) -> None:
        if config.kind != "bytetrack":
            raise TrackerError(
                f"tracker.kind={config.kind!r} is not implemented; only 'bytetrack' "
                "is supported in Stage 2"
            )
        self._config = config
        self._tracks: list[_Track] = []
        self._next_track_id = 1
        self._removed_total = 0
        self._last_removed_ids: tuple[int, ...] = ()

    @property
    def config(self) -> TrackerConfig:
        return self._config

    @property
    def tracks_count(self) -> int:
        return len(self._tracks)

    @property
    def removed_total(self) -> int:
        return self._removed_total

    @property
    def last_removed_ids(self) -> tuple[int, ...]:
        return self._last_removed_ids

    def reset(self) -> None:
        self._tracks.clear()
        self._last_removed_ids = ()

    def _similarity_cost(
        self, box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]
    ) -> float:
        return 1.0 - association_similarity(box_a, box_b)

    def _greedy_match(
        self,
        detections: Sequence[RawDetection],
        detection_indices: Sequence[int],
        tracks: Sequence[_Track],
    ) -> list[tuple[_Track, int]]:
        threshold = self._config.match_thresh + 1e-9
        candidates: list[tuple[float, int, int]] = []
        for det_index in detection_indices:
            detection = detections[det_index]
            det_box = (detection.x, detection.y, detection.w, detection.h)
            for track in tracks:
                if track.label != detection.label:
                    continue
                cost = self._similarity_cost(track.box, det_box)
                if cost <= threshold:
                    candidates.append((cost, track.track_id, det_index))
        candidates.sort()
        used_tracks: set[int] = set()
        used_detections: set[int] = set()
        matches: list[tuple[_Track, int]] = []
        track_by_id = {track.track_id: track for track in tracks}
        for _cost, track_id, det_index in candidates:
            if track_id in used_tracks or det_index in used_detections:
                continue
            used_tracks.add(track_id)
            used_detections.add(det_index)
            matches.append((track_by_id[track_id], det_index))
        return matches

    def update(
        self,
        detections: Sequence[RawDetection],
        *,
        camera_id: str,
        frame_seq: int,
        captured_at_monotonic: float,
        captured_at_wall: float,
        clip_id: str | None = None,
    ) -> list[TrackedDetection]:
        """Advance the tracker by one frame and return confirmed tracks."""

        if not isinstance(camera_id, str) or not camera_id.strip():
            raise TrackerError("camera_id must be a non-empty string")
        if isinstance(frame_seq, bool) or not isinstance(frame_seq, int) or frame_seq < 0:
            raise TrackerError("frame_seq must be a non-negative integer")
        now = float(captured_at_monotonic)
        wall = float(captured_at_wall)
        if not math.isfinite(now) or now < 0.0 or not math.isfinite(wall) or wall < 0.0:
            raise TrackerError("timestamps must be finite and non-negative")

        dets: list[RawDetection] = []
        for index, detection in enumerate(detections):
            if not isinstance(detection, RawDetection):
                raise TrackerError(
                    f"detections[{index}] must be RawDetection, "
                    f"got {type(detection).__name__}"
                )
            if detection.label in KNOWN_LABELS:
                dets.append(detection)

        self._last_removed_ids = ()
        removed_this_frame: list[int] = []

        # 1. Predict all live tracks; remove any predicted outside the frame.
        live: list[_Track] = []
        for track in self._tracks:
            if track.state == TrackState.REMOVED:
                continue
            track.predict(now)
            predicted = track.predicted_box()
            if predicted is None:
                track.state = TrackState.REMOVED
                removed_this_frame.append(track.track_id)
                continue
            track.box = predicted
            live.append(track)

        high = [d for d in dets if d.confidence >= self._config.track_high_thresh]
        low = [
            d
            for d in dets
            if self._config.track_low_thresh <= d.confidence < self._config.track_high_thresh
        ]
        high_indices = list(range(len(high)))
        low_indices = list(range(len(low)))

        matched_track_ids: set[int] = set()
        matched_high: set[int] = set()
        matched_low: set[int] = set()

        # 2. First stage: high-confidence detections vs all live tracks.
        stage_one = self._greedy_match(high, high_indices, live)
        for track, det_index in stage_one:
            detection = high[det_index]
            track.mark_matched(
                detection,
                frame_seq=frame_seq,
                now_monotonic=now,
                now_wall=wall,
                clip_id=clip_id,
                min_hits=self._config.min_hits,
                instant_confirm_confidence=self._config.instant_confirm_confidence,
            )
            matched_track_ids.add(track.track_id)
            matched_high.add(det_index)

        # 3. Second stage: low-confidence detections recover only active
        #    confirmed tracks that were not matched in stage one.
        active_confirmed = [
            track
            for track in live
            if track.track_id not in matched_track_ids
            and track.state == TrackState.CONFIRMED
            and track.time_since_update == 0
        ]
        stage_two = self._greedy_match(low, low_indices, active_confirmed)
        for track, det_index in stage_two:
            detection = low[det_index]
            track.mark_matched(
                detection,
                frame_seq=frame_seq,
                now_monotonic=now,
                now_wall=wall,
                clip_id=clip_id,
                min_hits=self._config.min_hits,
                instant_confirm_confidence=self._config.instant_confirm_confidence,
            )
            matched_track_ids.add(track.track_id)
            matched_low.add(det_index)

        # 4. Missed tracks: tentative removed immediately; confirmed coast.
        for track in live:
            if track.track_id in matched_track_ids:
                track.age += 1
                continue
            track.mark_missed()
            track.age += 1
            if track.state == TrackState.REMOVED:
                removed_this_frame.append(track.track_id)

        # 5. Expire lost tracks by TTL and max missed frames.
        for track in live:
            if track.state != TrackState.LOST:
                continue
            missed_ms = (now - track.last_seen_monotonic) * 1000.0
            if (
                missed_ms >= float(self._config.lost_ttl_ms)
                or track.time_since_update > self._config.track_buffer
            ):
                track.state = TrackState.REMOVED
                removed_this_frame.append(track.track_id)

        remaining = [track for track in live if track.state != TrackState.REMOVED]

        # 6. Spawn new tracks from unmatched high-confidence detections.
        for index, detection in enumerate(high):
            if index in matched_high:
                continue
            if detection.confidence < self._config.new_track_thresh:
                continue
            track = _Track.create(
                track_id=self._next_track_id,
                detection=detection,
                frame_seq=frame_seq,
                now_monotonic=now,
                now_wall=wall,
                clip_id=clip_id,
            )
            self._next_track_id += 1
            if (
                self._config.min_hits <= 1
                or detection.confidence >= self._config.instant_confirm_confidence
            ):
                track.state = TrackState.CONFIRMED
            remaining.append(track)

        self._tracks = remaining
        if removed_this_frame:
            self._removed_total += len(removed_this_frame)
        self._last_removed_ids = tuple(removed_this_frame)

        # 7. Emit contracts for confirmed and lost tracks.
        output: list[TrackedDetection] = []
        for track in self._tracks:
            if track.state not in (TrackState.CONFIRMED, TrackState.LOST):
                continue
            emitted = track.to_detection(
                camera_id=camera_id,
                frame_seq=frame_seq,
                now_monotonic=now,
                now_wall=wall,
            )
            if emitted is not None:
                output.append(emitted)
        return output

    def snapshot(self) -> dict[str, object]:
        counts = {state.value: 0 for state in TrackState}
        for track in self._tracks:
            counts[track.state.value] += 1
        return {
            "tracker": self._config.kind,
            "active": len(self._tracks),
            "tentative": counts[TrackState.TENTATIVE.value],
            "confirmed": counts[TrackState.CONFIRMED.value],
            "lost": counts[TrackState.LOST.value],
            "removed_total": self._removed_total,
            "next_track_id": self._next_track_id,
            "last_removed_ids": list(self._last_removed_ids),
        }


def create_tracker(config: TrackerConfig) -> ByteTrackTracker:
    """Create the configured tracker, failing loudly for unsupported kinds."""

    if config.kind != "bytetrack":
        raise TrackerError(
            f"tracker.kind={config.kind!r} is not implemented in Stage 2; "
            "only 'bytetrack' is supported"
        )
    return ByteTrackTracker(config)
