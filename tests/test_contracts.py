"""Stage 1 contract tests: validation, clamping, serialization."""

from __future__ import annotations

import pytest

from vms_vision.contracts import (
    SCHEMA_VERSION,
    FramePacket,
    FrameSource,
    PlateOcrResult,
    PlateRead,
    TrackKind,
    TrackedDetection,
)


class FakeImage:
    def __init__(self, height: int, width: int) -> None:
        self.shape = (height, width, 3)


def make_frame(**overrides):
    values = {
        "camera_id": "cam1",
        "frame_seq": 7,
        "captured_at_monotonic": 10.0,
        "captured_at_wall": 1_700_000_000.0,
        "width": 640,
        "height": 360,
        "image": FakeImage(360, 640),
        "source": "sub",
    }
    values.update(overrides)
    return FramePacket(**values)


def test_frame_packet_to_dict_omits_image_and_has_schema():
    packet = make_frame()
    payload = packet.to_dict()
    assert "image" not in payload
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["camera_id"] == "cam1"
    assert payload["source"] == "sub"
    assert payload["width"] == 640


def test_frame_packet_validates_image_shape():
    with pytest.raises(ValueError, match="shape does not match"):
        make_frame(width=1280)


def test_frame_packet_rejects_bad_source():
    with pytest.raises(ValueError, match="source"):
        make_frame(source="nvr")


def test_frame_packet_accepts_enum_source():
    packet = make_frame(source=FrameSource.MAIN)
    assert packet.source is FrameSource.MAIN
    assert packet.to_dict()["source"] == "main"


def test_tracked_detection_infers_kind_and_clamps_box():
    detection = TrackedDetection(
        camera_id="cam1",
        track_id=3,
        frame_seq=7,
        captured_at_monotonic=10.0,
        captured_at_wall=1_700_000_000.0,
        label="car",
        x=0.9,
        y=0.95,
        w=0.5,
        h=0.5,
        confidence=0.8,
        hits=4,
        lost=False,
    )
    assert detection.kind is TrackKind.VEHICLE
    assert detection.x == pytest.approx(0.9)
    assert detection.w == pytest.approx(0.1)
    assert detection.h == pytest.approx(0.05)
    payload = detection.to_dict()
    assert payload["kind"] == "vehicle"
    assert payload["zone_hits"] == []


def test_tracked_detection_rejects_kind_mismatch():
    with pytest.raises(ValueError, match="does not match label"):
        TrackedDetection(
            camera_id="cam1",
            track_id=3,
            frame_seq=7,
            captured_at_monotonic=10.0,
            captured_at_wall=1_700_000_000.0,
            label="person",
            kind=TrackKind.VEHICLE,
            x=0.1,
            y=0.1,
            w=0.1,
            h=0.1,
            confidence=0.8,
            hits=1,
            lost=False,
        )


def test_tracked_detection_rejects_unknown_label():
    with pytest.raises(ValueError, match="label must be one of"):
        TrackedDetection(
            camera_id="cam1",
            track_id=3,
            frame_seq=7,
            captured_at_monotonic=10.0,
            captured_at_wall=1_700_000_000.0,
            label="dog",
            x=0.1,
            y=0.1,
            w=0.1,
            h=0.1,
            confidence=0.8,
            hits=1,
            lost=False,
        )


def test_tracked_detection_rejects_out_of_range_confidence():
    with pytest.raises(ValueError, match="confidence"):
        TrackedDetection(
            camera_id="cam1",
            track_id=3,
            frame_seq=7,
            captured_at_monotonic=10.0,
            captured_at_wall=1_700_000_000.0,
            label="person",
            x=0.1,
            y=0.1,
            w=0.1,
            h=0.1,
            confidence=1.5,
            hits=1,
            lost=False,
        )


def make_read(**overrides):
    values = {
        "text": "BA 12 PA 1234",
        "raw_text": "BA 12 PA 1234",
        "confidence": 0.91,
        "sharpness": 120.0,
        "detector_confidence": 0.88,
        "captured_at_monotonic": 12.0,
        "crop_path": None,
    }
    values.update(overrides)
    return PlateRead(**values)


def test_plate_result_serializes_reads_and_box():
    read = make_read()
    result = PlateOcrResult(
        camera_id="cam1",
        track_id=9,
        plate_text="BA 12 PA 1234",
        confidence=0.9,
        reads=(read,),
        first_seen_monotonic=12.0,
        last_seen_monotonic=13.0,
        captured_at_wall=1_700_000_000.0,
        box=(0.1, 0.2, 0.3, 0.4),
        engine="fake",
    )
    payload = result.to_dict()
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["plate_text"] == "BA 12 PA 1234"
    assert payload["reads"][0]["text"] == "BA 12 PA 1234"
    assert payload["box"] == [0.1, 0.2, 0.3, 0.4]
    assert "image" not in payload


def test_plate_result_requires_at_least_one_read():
    with pytest.raises(ValueError, match="at least one PlateRead"):
        PlateOcrResult(
            camera_id="cam1",
            track_id=9,
            plate_text="BA 12 PA 1234",
            confidence=0.9,
            reads=(),
            first_seen_monotonic=12.0,
            last_seen_monotonic=13.0,
            captured_at_wall=1_700_000_000.0,
            box=(0.1, 0.2, 0.3, 0.4),
            engine="fake",
        )


def test_plate_result_rejects_time_reversal():
    with pytest.raises(ValueError, match="last_seen_monotonic"):
        PlateOcrResult(
            camera_id="cam1",
            track_id=9,
            plate_text="BA 12 PA 1234",
            confidence=0.9,
            reads=(make_read(),),
            first_seen_monotonic=13.0,
            last_seen_monotonic=12.0,
            captured_at_wall=1_700_000_000.0,
            box=(0.1, 0.2, 0.3, 0.4),
            engine="fake",
        )
