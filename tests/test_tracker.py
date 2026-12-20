"""Stage 2 tracker tests: lifecycle, two-stage association, TTL, Kalman coasting."""

from __future__ import annotations

import pytest

from vms_vision.config import DEFAULT_CONFIG, parse_config
from vms_vision.detector import RawDetection
from vms_vision.tracker import (
    ByteTrackTracker,
    TrackerError,
    TrackState,
    association_similarity,
    box_iou,
    create_tracker,
)


def tracker_config(**tracker_overrides):
    tracker = {**DEFAULT_CONFIG["tracker"], **tracker_overrides}
    config = parse_config({**DEFAULT_CONFIG, "tracker": tracker})
    return config.tracker


def det(
    x: float,
    y: float = 0.4,
    w: float = 0.1,
    h: float = 0.2,
    *,
    label: str = "person",
    confidence: float = 0.9,
) -> RawDetection:
    return RawDetection(label=label, confidence=confidence, x=x, y=y, w=w, h=h)


def step(
    tracker: ByteTrackTracker,
    detections,
    *,
    frame_seq: int,
    now: float,
    clip_id: str | None = None,
):
    return tracker.update(
        detections,
        camera_id="cam1",
        frame_seq=frame_seq,
        captured_at_monotonic=now,
        captured_at_wall=1000.0 + now,
        clip_id=clip_id,
    )


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def test_box_iou_and_similarity():
    a = (0.1, 0.1, 0.2, 0.2)
    b = (0.2, 0.1, 0.2, 0.2)
    assert box_iou(a, a) == pytest.approx(1.0)
    assert box_iou(a, b) == pytest.approx(0.2 / 0.6)
    assert box_iou((0.0, 0.0, 0.1, 0.1), (0.5, 0.5, 0.1, 0.1)) == 0.0
    assert box_iou(a, (0.3, 0.1, 0.2, 0.2)) == 0.0

    # Normal-size boxes use pure IoU.
    assert association_similarity(a, b) == pytest.approx(box_iou(a, b))
    # Tiny boxes with no overlap still get center-distance similarity.
    tiny_a = (0.500, 0.500, 0.01, 0.01)
    tiny_b = (0.515, 0.500, 0.01, 0.01)
    assert box_iou(tiny_a, tiny_b) == 0.0
    assert association_similarity(tiny_a, tiny_b) > 0.2


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


def test_high_confidence_detection_confirms_immediately():
    tracker = create_tracker(tracker_config())
    out = step(tracker, [det(0.2, confidence=0.9)], frame_seq=1, now=1.0)
    assert len(out) == 1
    tracked = out[0]
    assert tracked.track_id == 1
    assert tracked.label == "person"
    assert tracked.hits == 1
    assert tracked.lost is False
    assert (tracked.x, tracked.y, tracked.w, tracked.h) == pytest.approx((0.2, 0.4, 0.1, 0.2))
    assert tracker.snapshot()["confirmed"] == 1


def test_tentative_track_needs_min_hits_then_emits_confirmed():
    tracker = create_tracker(tracker_config())
    first = step(tracker, [det(0.2, confidence=0.65)], frame_seq=1, now=1.0)
    assert first == []
    assert tracker.snapshot()["tentative"] == 1
    second = step(tracker, [det(0.2, confidence=0.65)], frame_seq=2, now=1.2)
    assert len(second) == 1
    assert second[0].track_id == 1
    assert second[0].hits == 2
    assert second[0].lost is False


def test_tentative_track_is_dropped_after_one_miss():
    tracker = create_tracker(tracker_config())
    step(tracker, [det(0.2, confidence=0.65)], frame_seq=1, now=1.0)
    out = step(tracker, [], frame_seq=2, now=1.2)
    assert out == []
    assert tracker.snapshot()["tentative"] == 0
    assert tracker.last_removed_ids == (1,)
    assert tracker.removed_total == 1


def test_lost_track_coasts_and_expires_after_ttl():
    tracker = create_tracker(tracker_config(lost_ttl_ms=500))
    step(tracker, [det(0.2)], frame_seq=1, now=1.0)
    lost = step(tracker, [], frame_seq=2, now=1.2)
    assert len(lost) == 1
    assert lost[0].track_id == 1
    assert lost[0].lost is True
    assert lost[0].hits == 1
    # 400 ms after last seen: still inside TTL.
    still = step(tracker, [], frame_seq=3, now=1.4)
    assert len(still) == 1 and still[0].lost is True
    # 500 ms after last seen: expired.
    expired = step(tracker, [], frame_seq=4, now=1.5)
    assert expired == []
    assert tracker.last_removed_ids == (1,)
    assert tracker.snapshot()["lost"] == 0


def test_lost_track_removed_after_track_buffer_misses():
    tracker = create_tracker(tracker_config(lost_ttl_ms=100_000, track_buffer=2))
    step(tracker, [det(0.2)], frame_seq=1, now=1.0)
    assert len(step(tracker, [], frame_seq=2, now=1.2)) == 1  # misses=1
    assert len(step(tracker, [], frame_seq=3, now=1.4)) == 1  # misses=2
    assert step(tracker, [], frame_seq=4, now=1.6) == []  # misses=3 > buffer
    assert tracker.last_removed_ids == (1,)


def test_lost_track_recovered_with_same_id_and_moving_box():
    tracker = create_tracker(tracker_config())
    ids = []
    for seq, x in enumerate((0.10, 0.13, 0.16), start=1):
        out = step(tracker, [det(x)], frame_seq=seq, now=1.0 + 0.2 * (seq - 1))
        assert len(out) == 1
        ids.append(out[0].track_id)
    # Occlusion frame: box coasts on predicted motion.
    lost = step(tracker, [], frame_seq=4, now=1.6)
    assert len(lost) == 1 and lost[0].lost is True
    assert lost[0].track_id == ids[0]
    # Detection near the predicted position re-associates the same track.
    recovered = step(tracker, [det(0.22)], frame_seq=5, now=1.8)
    assert len(recovered) == 1
    assert recovered[0].track_id == ids[0]
    assert recovered[0].lost is False
    assert recovered[0].hits == 4


def test_track_leaving_frame_is_removed_promptly():
    tracker = create_tracker(tracker_config(lost_ttl_ms=100_000, track_buffer=100))
    # Moving right continuously, then coasting off the frame edge.
    step(tracker, [det(0.60)], frame_seq=1, now=1.0)
    step(tracker, [det(0.66)], frame_seq=2, now=1.2)
    out = step(tracker, [det(0.72)], frame_seq=3, now=1.4)
    assert len(out) == 1 and out[0].track_id == 1
    removed_ids = []
    for index in range(10):
        out = step(tracker, [], frame_seq=4 + index, now=1.6 + 0.2 * index)
        removed_ids.extend(tracker.last_removed_ids)
        if not out:
            break
    assert 1 in removed_ids or not out
    assert tracker.tracks_count == 0


# ---------------------------------------------------------------------------
# Two-stage association and classes
# ---------------------------------------------------------------------------


def test_low_confidence_detection_recovers_confirmed_track():
    tracker = create_tracker(tracker_config())
    step(tracker, [det(0.2, confidence=0.9)], frame_seq=1, now=1.0)
    recovered = step(tracker, [det(0.2, confidence=0.3)], frame_seq=2, now=1.2)
    assert len(recovered) == 1
    assert recovered[0].track_id == 1
    assert recovered[0].lost is False
    assert recovered[0].hits == 2
    assert recovered[0].confidence == pytest.approx(0.3)


def test_low_confidence_detection_never_creates_track():
    tracker = create_tracker(tracker_config())
    out = step(tracker, [det(0.2, confidence=0.3)], frame_seq=1, now=1.0)
    assert out == []
    assert tracker.tracks_count == 0
    # Below track_low_thresh is ignored entirely.
    out = step(tracker, [det(0.2, confidence=0.05)], frame_seq=2, now=1.2)
    assert out == [] and tracker.tracks_count == 0


def test_low_confidence_does_not_revive_long_lost_track():
    tracker = create_tracker(tracker_config())
    step(tracker, [det(0.2, confidence=0.9)], frame_seq=1, now=1.0)
    lost = step(tracker, [], frame_seq=2, now=1.2)
    assert lost[0].lost is True
    # Lost tracks are only matched in stage one (high confidence).
    out = step(tracker, [det(0.2, confidence=0.3)], frame_seq=3, now=1.4)
    assert len(out) == 1 and out[0].lost is True and out[0].hits == 1


def test_confirmed_track_ignores_unrelated_new_detection_until_new_track():
    tracker = create_tracker(tracker_config())
    tracker.update(
        [det(0.2, confidence=0.9)],
        camera_id="cam1",
        frame_seq=1,
        captured_at_monotonic=1.0,
        captured_at_wall=1.0,
    )
    out = step(
        tracker,
        [det(0.2, confidence=0.9), det(0.7, confidence=0.9)],
        frame_seq=2,
        now=1.2,
    )
    assert sorted(item.track_id for item in out) == [1, 2]
    first = next(item for item in out if item.track_id == 1)
    second = next(item for item in out if item.track_id == 2)
    assert first.x == pytest.approx(0.2)
    assert second.x == pytest.approx(0.7)


def test_class_aware_association_keeps_ids_separate():
    tracker = create_tracker(tracker_config())
    out = step(
        tracker,
        [det(0.2, label="person", confidence=0.9), det(0.22, label="car", w=0.2, h=0.15, confidence=0.9)],
        frame_seq=1,
        now=1.0,
    )
    assert {item.label for item in out} == {"person", "car"}
    mapping = {item.label: item.track_id for item in out}
    out2 = step(
        tracker,
        [det(0.22, label="car", w=0.2, h=0.15, confidence=0.9), det(0.22, label="person", confidence=0.9)],
        frame_seq=2,
        now=1.2,
    )
    mapping2 = {item.label: item.track_id for item in out2}
    assert mapping2 == mapping


def test_unknown_label_is_ignored_and_clip_id_propagates():
    tracker = create_tracker(tracker_config())
    out = step(
        tracker,
        [RawDetection(label="dog", confidence=0.9, x=0.1, y=0.1, w=0.1, h=0.1)],
        frame_seq=1,
        now=1.0,
    )
    assert out == []
    out = step(tracker, [det(0.2)], frame_seq=2, now=1.2, clip_id="clip-7")
    assert len(out) == 1 and out[0].clip_id == "clip-7"


def test_multiple_tracks_ids_monotonic_and_snapshot():
    tracker = create_tracker(tracker_config())
    step(tracker, [det(0.1), det(0.6, label="car", w=0.2, h=0.15)], frame_seq=1, now=1.0)
    snapshot = tracker.snapshot()
    assert snapshot["tracker"] == "bytetrack"
    assert snapshot["active"] == 2
    assert snapshot["confirmed"] == 2
    assert snapshot["next_track_id"] == 3
    tracker.reset()
    assert tracker.tracks_count == 0
    out = step(tracker, [det(0.1)], frame_seq=3, now=1.4)
    # IDs keep increasing after reset (never reuse).
    assert out[0].track_id == 3


def test_tracker_validation_and_unsupported_kind():
    with pytest.raises(TrackerError, match="botsort"):
        create_tracker(tracker_config(kind="botsort"))
    tracker = create_tracker(tracker_config())
    with pytest.raises(TrackerError, match="camera_id"):
        tracker.update([], camera_id="", frame_seq=1, captured_at_monotonic=1.0, captured_at_wall=1.0)
    with pytest.raises(TrackerError, match="frame_seq"):
        tracker.update([], camera_id="cam1", frame_seq=-1, captured_at_monotonic=1.0, captured_at_wall=1.0)
    with pytest.raises(TrackerError, match="timestamps"):
        tracker.update([], camera_id="cam1", frame_seq=0, captured_at_monotonic=-1.0, captured_at_wall=1.0)
    with pytest.raises(TrackerError, match="RawDetection"):
        tracker.update(["bad"], camera_id="cam1", frame_seq=1, captured_at_monotonic=1.0, captured_at_wall=1.0)


def test_state_enum_values():
    assert TrackState.CONFIRMED.value == "confirmed"
    assert ByteTrackTracker(tracker_config()).config.kind == "bytetrack"
