"""Stage 2 event tests: envelope, sanitization, JSONL rotation, dispatcher."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vms_vision.config import ConfigError, DEFAULT_CONFIG, parse_config
from vms_vision.contracts import PlateOcrResult, PlateRead, TrackedDetection
from vms_vision.events import (
    EventDispatcher,
    EventError,
    JsonlEventSink,
    NullEventSink,
    build_event,
    camera_status_event,
    create_event_sink,
    plate_ocr_result_event,
    sanitize_event_data,
    telemetry_alert_event,
    tracked_detection_event,
)
from vms_vision.queues import PutStatus
from vms_vision.telemetry import iter_jsonl


def tracked() -> TrackedDetection:
    return TrackedDetection(
        camera_id="cam1",
        track_id=42,
        frame_seq=7,
        captured_at_monotonic=12.5,
        captured_at_wall=1790000000.0,
        label="car",
        x=0.1,
        y=0.2,
        w=0.3,
        h=0.25,
        confidence=0.91,
        hits=6,
        lost=False,
        zone_hits=("main_road",),
        clip_id="clip-1",
    )


def test_build_event_envelope_and_validation():
    event = build_event(
        "camera_status",
        "cam1",
        {"state": "online", "rtsp_url": "rtsp://user:pass@host/cam1"},
        emitted_at_wall=123.0,
    )
    assert event == {
        "schema_version": 1,
        "event_type": "camera_status",
        "camera_id": "cam1",
        "emitted_at_wall": 123.0,
        "data": {"state": "online"},
    }
    with pytest.raises(EventError, match="event_type"):
        build_event("bogus", "cam1", {})
    with pytest.raises(EventError, match="camera_id"):
        build_event("camera_status", "", {})
    with pytest.raises(EventError, match="data"):
        build_event("camera_status", "cam1", ["not", "mapping"])  # type: ignore[arg-type]
    with pytest.raises(EventError, match="emitted_at_wall"):
        build_event("camera_status", "cam1", {}, emitted_at_wall=float("nan"))


def test_sanitize_event_data_recursive_redaction():
    raw = {
        "label": "person",
        "url": "rtsp://u:p@host/x",
        "rtsp_url": "rtsp://host/x",
        "password": "secret",
        "api_key": "abc",
        "nested": {
            "token": "t",
            "source_url": "rtsp://h/c",
            "note": "connected to rtsp://admin:pw@10.0.0.1:554/live",
            "image": b"jpeg-bytes",
            "keep": 5,
        },
        "items": [{"secret_value": 1, "ok": "http://u:p@host/a"}, (2, 3)],
    }
    cleaned = sanitize_event_data(raw)
    assert cleaned["label"] == "person"
    for key in ("url", "rtsp_url", "password", "api_key"):
        assert key not in cleaned
    assert "token" not in cleaned["nested"]
    assert "source_url" not in cleaned["nested"] and "image" not in cleaned["nested"]
    assert cleaned["nested"]["keep"] == 5
    assert cleaned["nested"]["note"] == "connected to rtsp://<redacted>@10.0.0.1:554/live"
    assert cleaned["items"][0]["ok"] == "http://<redacted>@host/a"
    assert cleaned["items"][1] == [2, 3]
    assert "secret" not in json.dumps(cleaned)


def test_tracked_detection_and_plate_events():
    event = tracked_detection_event(tracked(), emitted_at_wall=99.0)
    assert event["event_type"] == "tracked_detection"
    assert event["camera_id"] == "cam1"
    data = event["data"]
    assert data["track_id"] == 42
    assert data["label"] == "car"
    assert data["kind"] == "vehicle"
    assert data["zone_hits"] == ["main_road"]
    assert data["hits"] == 6 and data["lost"] is False
    assert data["clip_id"] == "clip-1"
    assert "image" not in data
    with pytest.raises(EventError):
        tracked_detection_event("not-tracked")  # type: ignore[arg-type]

    read = PlateRead(
        text="BA1234",
        raw_text="BA1234",
        confidence=0.9,
        sharpness=120.0,
        detector_confidence=0.8,
        captured_at_monotonic=5.0,
        crop_path="data/vision/crops/p.jpg",
    )
    result = PlateOcrResult(
        camera_id="cam1",
        track_id=5,
        plate_text="BA1234",
        confidence=0.9,
        reads=(read,),
        first_seen_monotonic=4.0,
        last_seen_monotonic=6.0,
        captured_at_wall=1790000000.0,
        box=(0.1, 0.2, 0.1, 0.05),
        engine="fake",
    )
    plate_event = plate_ocr_result_event(result, emitted_at_wall=100.0)
    assert plate_event["event_type"] == "plate_ocr_result"
    assert plate_event["data"]["plate_text"] == "BA1234"
    assert "schema_version" not in plate_event["data"]
    assert "camera_id" not in plate_event["data"]
    assert plate_event["data"]["reads"][0]["text"] == "BA1234"
    with pytest.raises(EventError):
        plate_ocr_result_event("nope")  # type: ignore[arg-type]


def test_camera_status_and_telemetry_alert_events():
    status_event = camera_status_event("cam1", {"state": "online", "reconnects": 2})
    assert status_event["event_type"] == "camera_status"
    assert status_event["data"]["state"] == "online"
    alert = telemetry_alert_event("system", {"kind": "vram_warn", "used_mb": 6500})
    assert alert["event_type"] == "telemetry_alert"
    assert alert["camera_id"] == "system"
    assert alert["data"]["kind"] == "vram_warn"
    with pytest.raises(EventError):
        camera_status_event("cam1", "bad")  # type: ignore[arg-type]
    with pytest.raises(EventError):
        telemetry_alert_event("system", [])  # type: ignore[arg-type]


def test_jsonl_sink_rotation_bounds_files(tmp_path: Path):
    path = tmp_path / "events.jsonl"
    sink = JsonlEventSink(path, max_bytes=260, keep_files=2)
    try:
        for index in range(8):
            sink.write(build_event("camera_status", "cam1", {"seq": index, "pad": "x" * 60}))
    finally:
        sink.close()
    files = sorted(tmp_path.iterdir())
    names = sorted(item.name for item in files)
    assert names == ["events.jsonl", "events.jsonl.1"]
    records = list(iter_jsonl(path)) + list(iter_jsonl(tmp_path / "events.jsonl.1"))
    seqs = sorted(record["data"]["seq"] for record in records)
    assert seqs and max(seqs) == 7
    assert len(records) < 8  # older records rotated out


def test_create_event_sink_jsonl_and_unsupported(tmp_path: Path):
    config = parse_config(
        {
            **DEFAULT_CONFIG,
            "events": {
                **DEFAULT_CONFIG["events"],
                "jsonl_path": "data/vision/events/events.jsonl",
                "max_file_mb": 1,
                "keep_files": 3,
            },
        }
    )
    sink = create_event_sink(config.events, root=tmp_path)
    try:
        assert isinstance(sink, JsonlEventSink)
        assert sink.path == tmp_path / "data/vision/events/events.jsonl"
        assert sink.path.parent.is_dir()
        sink.write(build_event("camera_status", "cam1", {"state": "ok"}, emitted_at_wall=1.0))
    finally:
        sink.close()
    records = list(iter_jsonl(sink.path))
    assert records[0]["data"]["state"] == "ok"

    sqlite_config = parse_config(
        {**DEFAULT_CONFIG, "events": {**DEFAULT_CONFIG["events"], "sink": "sqlite"}}
    )
    with pytest.raises(EventError, match="sqlite"):
        create_event_sink(sqlite_config.events, root=tmp_path)
    webhook_config = parse_config(
        {
            **DEFAULT_CONFIG,
            "events": {
                **DEFAULT_CONFIG["events"],
                "sink": "adapter_webhook",
                "webhook_url": "http://127.0.0.1:3002/hook",
            },
        }
    )
    with pytest.raises(EventError, match="adapter_webhook"):
        create_event_sink(webhook_config.events, root=tmp_path)
    with pytest.raises(EventError):
        create_event_sink("not-config")  # type: ignore[arg-type]


def test_event_config_track_emit_interval():
    config = parse_config(None)
    assert config.events.track_emit_interval_ms == 1000
    zero = parse_config(
        {**DEFAULT_CONFIG, "events": {**DEFAULT_CONFIG["events"], "track_emit_interval_ms": 0}}
    )
    assert zero.events.track_emit_interval_ms == 0
    with pytest.raises(ConfigError, match="track_emit_interval_ms"):
        parse_config(
            {**DEFAULT_CONFIG, "events": {**DEFAULT_CONFIG["events"], "track_emit_interval_ms": -1}}
        )


def test_dispatcher_writes_in_order_and_closes_sink(tmp_path: Path):
    sink = JsonlEventSink(tmp_path / "events.jsonl", max_bytes=1024 * 1024, keep_files=3)
    dispatcher = EventDispatcher(sink, maxsize=8)
    assert dispatcher.snapshot()["running"] is False
    dispatcher.start()
    for index in range(5):
        status = dispatcher.submit(
            build_event("camera_status", "cam1", {"seq": index}, emitted_at_wall=float(index))
        )
        assert status is PutStatus.INSERTED
    assert dispatcher.flush(timeout=2.0)
    snapshot = dispatcher.snapshot()
    assert snapshot["submitted"] == 5
    assert snapshot["written"] == 5
    assert snapshot["errors"] == 0
    assert snapshot["dropped"] == 0
    assert snapshot["maxsize"] == 8
    assert dispatcher.close(timeout=2.0) is True
    assert dispatcher.close() is True  # idempotent
    assert dispatcher.submit(build_event("camera_status", "cam1", {})) is PutStatus.CLOSED
    records = list(iter_jsonl(tmp_path / "events.jsonl"))
    assert [record["data"]["seq"] for record in records] == [0, 1, 2, 3, 4]
    assert dispatcher.snapshot()["closed"] is True
    assert dispatcher.snapshot()["running"] is False


def test_dispatcher_drops_oldest_when_full_before_start():
    sink = NullEventSink()
    dispatcher = EventDispatcher(sink, maxsize=2)
    events = [build_event("camera_status", "cam1", {"seq": i}) for i in range(4)]
    statuses = [dispatcher.submit(event) for event in events]
    assert statuses == [PutStatus.INSERTED, PutStatus.INSERTED, PutStatus.REPLACED, PutStatus.REPLACED]
    assert dispatcher.dropped_count == 2
    assert dispatcher.queue_depth == 2
    assert dispatcher.flush(timeout=0.01) is False  # not running yet
    dispatcher.start()
    assert dispatcher.flush(timeout=2.0)
    assert dispatcher.close(timeout=2.0) is True
    assert sink.written == 2
    assert sink.closed is True
    snapshot = dispatcher.snapshot()
    assert snapshot["submitted"] == 4
    assert snapshot["written"] == 2
    assert snapshot["dropped"] == 2


def test_dispatcher_counts_sink_errors_and_continues():
    class FlakySink:
        def __init__(self) -> None:
            self.seen: list[int] = []
            self.closed = False

        def write(self, event) -> None:
            seq = event["data"]["seq"]
            if seq == 1:
                raise OSError("disk full rtsp://user:pw@host/x")
            self.seen.append(seq)

        def close(self) -> None:
            self.closed = True

    sink = FlakySink()
    dispatcher = EventDispatcher(sink, maxsize=4).start()
    for index in range(3):
        dispatcher.submit(build_event("camera_status", "cam1", {"seq": index}))
    assert dispatcher.flush(timeout=2.0)
    assert dispatcher.close(timeout=2.0) is True
    snapshot = dispatcher.snapshot()
    assert sink.seen == [0, 2]
    assert snapshot["written"] == 2
    assert snapshot["errors"] == 1
    assert "pw@host" not in (snapshot["last_error"] or "")
    assert "OSError" in (snapshot["last_error"] or "")
    assert sink.closed is True


def test_dispatcher_close_without_start_closes_sink():
    sink = NullEventSink()
    dispatcher = EventDispatcher(sink, maxsize=2)
    assert dispatcher.close() is True
    assert sink.closed is True
    assert dispatcher.submit(build_event("camera_status", "cam1", {})) is PutStatus.CLOSED
    with pytest.raises(EventError):
        dispatcher.start()
    with pytest.raises(EventError):
        dispatcher.submit("not-mapping")  # type: ignore[arg-type]
