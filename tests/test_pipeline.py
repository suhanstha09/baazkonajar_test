"""Stage 2 pipeline tests: camera processing, zones, throttling, batching, VRAM."""

from __future__ import annotations

import copy
import threading
import time
from pathlib import Path

import pytest

from vms_vision.config import DEFAULT_CONFIG, VisionConfig, parse_config
from vms_vision.contracts import FramePacket, FrameSource
from vms_vision.detector import (
    DegradationLevel,
    Detector,
    DetectorError,
    FakeDetectorBackend,
    RawDetection,
)
from vms_vision.events import EventDispatcher, JsonlEventSink
from vms_vision.pipeline import (
    CameraPipeline,
    PipelineError,
    VisionPipeline,
)
from vms_vision.queues import PutStatus
from vms_vision.telemetry import FakeVramProvider, MetricsRegistry, VramSample, iter_jsonl
from vms_vision.zones import ZoneError

ROAD_ZONE = {
    "name": "road",
    "points": [[0.0, 0.5], [1.0, 0.5], [1.0, 1.0], [0.0, 1.0]],
    "labels": ["car", "truck"],
}


class RecordingDispatcher:
    def __init__(self, status: PutStatus = PutStatus.INSERTED) -> None:
        self.events: list[dict] = []
        self.status = status

    def submit(self, event):
        self.events.append(dict(event))
        return self.status


class _Image:
    def __init__(self, name: str = "img") -> None:
        self.name = name


def make_config(**overrides) -> VisionConfig:
    raw = copy.deepcopy(DEFAULT_CONFIG)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(raw.get(key), dict):
            raw[key] = {**raw[key], **value}
        else:
            raw[key] = value
    return parse_config(raw)


def write_model(tmp_path: Path) -> None:
    path = tmp_path / "data/vision/models/person_vehicle.engine"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fake-engine")


def make_detector(tmp_path: Path, config: VisionConfig, results=None) -> tuple[Detector, FakeDetectorBackend]:
    write_model(tmp_path)
    backend = FakeDetectorBackend(results)
    detector = Detector(
        config.detector,
        root=tmp_path,
        backend=backend,
        gpu_config=config.gpu,
    )
    detector.ensure_ready()
    return detector, backend


def make_frame(
    camera_id: str = "cam1",
    seq: int = 1,
    monotonic: float = 1.0,
    wall: float | None = None,
    *,
    clip_id: str | None = "clip-1",
) -> FramePacket:
    return FramePacket(
        camera_id=camera_id,
        frame_seq=seq,
        captured_at_monotonic=monotonic,
        captured_at_wall=10.0 + monotonic if wall is None else wall,
        width=640,
        height=480,
        image=_Image(camera_id),
        clip_id=clip_id,
    )


def det(
    x: float = 0.4,
    y: float = 0.55,
    w: float = 0.1,
    h: float = 0.2,
    *,
    label: str = "car",
    confidence: float = 0.9,
) -> RawDetection:
    return RawDetection(label=label, confidence=confidence, x=x, y=y, w=w, h=h)


# ---------------------------------------------------------------------------
# CameraPipeline
# ---------------------------------------------------------------------------


def test_camera_pipeline_tracks_and_emits_throttled_events():
    config = make_config(events={"track_emit_interval_ms": 1000})
    dispatcher = RecordingDispatcher()
    camera = CameraPipeline("cam1", config, dispatcher=dispatcher, wall_clock=lambda: 50.0)
    assert camera.camera_id == "cam1"
    assert camera.preferred_source is FrameSource.SUB
    assert camera.detection_fps == 5.0

    out1 = camera.process([det()], make_frame(seq=1, monotonic=1.0))
    assert len(out1) == 1
    assert out1[0].track_id == 1
    assert out1[0].zone_hits == ()
    assert out1[0].clip_id == "clip-1"
    assert len(dispatcher.events) == 1
    event = dispatcher.events[0]
    assert event["event_type"] == "tracked_detection"
    assert event["emitted_at_wall"] == 50.0
    assert event["data"]["track_id"] == 1
    assert event["data"]["zone_hits"] == []

    # Same car + new person 200 ms later: car throttled, new person emitted.
    out2 = camera.process(
        [det(), det(0.1, label="person", confidence=0.9)],
        make_frame(seq=2, monotonic=1.2),
    )
    assert sorted(item.track_id for item in out2) == [1, 2]
    assert len(dispatcher.events) == 2
    assert dispatcher.events[1]["data"]["track_id"] == 2
    assert dispatcher.events[1]["data"]["label"] == "person"

    # At +1000 ms from the car's first emit, the car is emitted again while
    # the person (800 ms since its emit) stays throttled.
    out3 = camera.process(
        [det(), det(0.1, label="person", confidence=0.9)],
        make_frame(seq=3, monotonic=2.0),
    )
    assert len(out3) == 2
    assert len(dispatcher.events) == 3
    emitted_ids = [e["data"]["track_id"] for e in dispatcher.events]
    assert emitted_ids == [1, 2, 1]
    snapshot = camera.snapshot()
    assert snapshot["frames_processed"] == 3
    assert snapshot["events_submitted"] == 3
    assert snapshot["tracked_out"] == 5


def test_camera_pipeline_zero_interval_emits_every_frame():
    config = make_config(events={"track_emit_interval_ms": 0})
    dispatcher = RecordingDispatcher()
    camera = CameraPipeline("cam1", config, dispatcher=dispatcher)
    for seq in range(1, 4):
        camera.process([det()], make_frame(seq=seq, monotonic=1.0 + 0.1 * seq))
    assert len(dispatcher.events) == 3
    assert [e["data"]["frame_seq"] for e in dispatcher.events] == [1, 2, 3]


def test_camera_pipeline_emits_on_lost_and_recovered_transitions():
    config = make_config(
        events={"track_emit_interval_ms": 1000},
        tracker={"lost_ttl_ms": 300},
    )
    dispatcher = RecordingDispatcher()
    camera = CameraPipeline("cam1", config, dispatcher=dispatcher)
    camera.process([det(y=0.6)], make_frame(seq=1, monotonic=1.0))
    assert len(dispatcher.events) == 1 and dispatcher.events[0]["data"]["lost"] is False

    # Miss 100 ms later -> lost transition emits immediately.
    lost = camera.process([], make_frame(seq=2, monotonic=1.1))
    assert len(lost) == 1 and lost[0].lost is True
    assert len(dispatcher.events) == 2 and dispatcher.events[1]["data"]["lost"] is True

    # Recovered within interval -> emits immediately as not lost.
    recovered = camera.process([det(y=0.6)], make_frame(seq=3, monotonic=1.2))
    assert recovered[0].lost is False
    assert len(dispatcher.events) == 3 and dispatcher.events[2]["data"]["lost"] is False

    # Every frame in between is throttled while still visible.
    camera.process([det(y=0.6)], make_frame(seq=4, monotonic=1.3))
    assert len(dispatcher.events) == 3

    # Lost transition then TTL expiry removes track and prunes emit state.
    camera.process([], make_frame(seq=5, monotonic=1.4))
    assert len(dispatcher.events) == 4 and dispatcher.events[3]["data"]["lost"] is True
    assert camera.emit_state_size == 1
    camera.process([], make_frame(seq=6, monotonic=1.8))
    assert camera.emit_state_size == 0
    assert camera.tracker.tracks_count == 0


def test_camera_pipeline_dispatcher_backpressure_counts_drops():
    config = make_config(events={"track_emit_interval_ms": 0})
    dispatcher = RecordingDispatcher(status=PutStatus.REPLACED)
    camera = CameraPipeline("cam1", config, dispatcher=dispatcher)
    camera.process([det()], make_frame(seq=1, monotonic=1.0))
    snapshot = camera.snapshot()
    assert snapshot["events_submitted"] == 1
    assert snapshot["events_dropped"] == 1

    closed = RecordingDispatcher(status=PutStatus.CLOSED)
    closed_camera = CameraPipeline("cam1", config, dispatcher=closed)
    closed_camera.process([det()], make_frame(seq=1, monotonic=1.0))
    assert closed_camera.snapshot()["events_submitted"] == 0
    assert closed_camera.snapshot()["events_dropped"] == 1


def test_camera_pipeline_zone_filtering_and_zone_hits():
    zones = {
        "require_match": True,
        "anchor": "bottom_center",
        "cameras": {"cam1": [ROAD_ZONE]},
    }
    config = make_config(zones=zones, events={"track_emit_interval_ms": 0})
    dispatcher = RecordingDispatcher()
    camera = CameraPipeline("cam1", config, dispatcher=dispatcher)
    assert camera.matcher.require_match is True

    # Person: zone label allowlist excludes person -> filtered, no event.
    person_pipeline = CameraPipeline("cam1", config, dispatcher=dispatcher)
    out = person_pipeline.process(
        [det(y=0.1, h=0.2, label="person")],
        make_frame(seq=1, monotonic=1.0),
    )
    assert out == []
    assert person_pipeline.zone_filtered == 1
    assert dispatcher.events == []

    # Car above the road line (bottom at 0.3) -> filtered by require_match.
    outside_pipeline = CameraPipeline("cam1", config, dispatcher=dispatcher)
    out = outside_pipeline.process(
        [det(y=0.1, h=0.2, label="car")],
        make_frame(seq=1, monotonic=1.0),
    )
    assert out == []
    assert outside_pipeline.zone_filtered == 1
    assert dispatcher.events == []

    # Car whose bottom-center lies inside the road zone -> kept with zone_hits.
    inside_pipeline = CameraPipeline("cam1", config, dispatcher=dispatcher)
    out = inside_pipeline.process(
        [det(x=0.4, y=0.55, w=0.1, h=0.2, label="car")],
        make_frame(seq=1, monotonic=1.0),
    )
    assert len(out) == 1
    assert out[0].zone_hits == ("road",)
    assert len(dispatcher.events) == 1
    assert dispatcher.events[0]["data"]["zone_hits"] == ["road"]
    assert inside_pipeline.zone_filtered == 0

    # Cameras without configured zones pass detections unfiltered.
    camera2 = CameraPipeline("cam2", config, dispatcher=dispatcher)
    out2 = camera2.process([det(y=0.0, h=0.05, label="person")], make_frame("cam2", 1, 1.0))
    assert len(out2) == 1
    assert out2[0].zone_hits == ()
    assert camera2.zone_filtered == 0

    # zones_required without zones for the camera fails loudly.
    required = make_config(
        cameras={
            "include": [],
            "exclude": [],
            "defaults": {
                **DEFAULT_CONFIG["cameras"]["defaults"],
                "zones_required": True,
            },
            "overrides": {},
        }
    )
    with pytest.raises(ZoneError, match="zones_required"):
        CameraPipeline("cam-lonely", required)


def test_camera_pipeline_validation_and_queue_overflow():
    config = make_config()
    with pytest.raises(PipelineError, match="camera_id"):
        CameraPipeline("", config)
    with pytest.raises(PipelineError, match="VisionConfig"):
        CameraPipeline("cam1", "not-config")  # type: ignore[arg-type]
    camera = CameraPipeline("cam1", config)
    with pytest.raises(PipelineError, match="FramePacket"):
        camera.process([], "not-frame")  # type: ignore[arg-type]
    with pytest.raises(PipelineError, match="cam1"):
        camera.process([], make_frame("cam2", 1, 1.0))
    with pytest.raises(PipelineError, match="cam1"):
        camera.enqueue(make_frame("cam2", 1, 1.0))
    # enqueue accepts FramePacket; queue keeps only newest (maxsize=2 default).
    for seq in (1, 2, 3):
        assert camera.enqueue(make_frame("cam1", seq, 1.0 + seq)) is PutStatus.INSERTED
    assert camera.queue.depth == 2
    assert camera.queue.dropped_count == 1
    assert camera.queue.try_get_latest().frame_seq == 3
    assert camera.queue.depth == 0
    camera.close()
    assert camera.queue.closed
    assert camera.enqueue(make_frame("cam1", 4, 2.0)) is PutStatus.CLOSED


# ---------------------------------------------------------------------------
# VisionPipeline
# ---------------------------------------------------------------------------


def test_vision_pipeline_batches_cameras_and_honors_fps_cadence(tmp_path: Path):
    config = make_config(
        cameras={
            "include": [],
            "exclude": [],
            "defaults": {**DEFAULT_CONFIG["cameras"]["defaults"], "detection_fps": 5.0},
            "overrides": {
                "cam2": {
                    "detection_fps": 5.0,
                    "source": "main",
                    "plate_enabled": False,
                }
            },
        },
        gpu={**DEFAULT_CONFIG["gpu"], "batch_size": 8},
    )
    detector, backend = make_detector(
        tmp_path, config, lambda images: [[det(x=0.3)] for _ in images]
    )
    now = [1.0]
    metrics = MetricsRegistry()
    pipeline = VisionPipeline(
        config,
        detector,
        metrics=metrics,
        clock=lambda: now[0],
        wall_clock=lambda: 100.0,
        perf_counter=lambda: 1.0,
    )
    cam1 = pipeline.register_camera("cam1")
    cam2 = pipeline.register_camera("cam2")
    assert cam2.preferred_source is FrameSource.MAIN
    assert cam2.plate_enabled is False
    assert cam1.plate_enabled is True

    # Two queued frames for cam1: only the newest is inferred.
    pipeline.enqueue(make_frame("cam1", 1, 1.0))
    pipeline.enqueue(make_frame("cam1", 2, 1.0))
    pipeline.enqueue(make_frame("cam2", 1, 1.0))

    result = pipeline.step()
    assert result.frames_processed == 2
    assert result.batch_size == 2
    assert set(result.cameras) == {"cam1", "cam2"}
    assert result.cameras["cam1"][0].frame_seq == 2
    assert result.cameras["cam2"][0].frame_seq == 1
    assert backend.infer_calls == 1
    assert backend.last_batch_size == 2
    assert cam1.queue.depth == 0

    # At +100 ms neither camera is due (5 FPS = 200 ms): frames stay queued.
    now[0] = 1.1
    pipeline.enqueue(make_frame("cam1", 3, 1.1))
    idle = pipeline.step()
    assert idle.frames_processed == 0
    assert idle.cameras == {}
    assert cam1.queue.depth == 1
    assert backend.infer_calls == 1

    # At +200 ms cam1 is due again and picks up the freshest frame.
    now[0] = 1.2
    second = pipeline.step()
    assert second.frames_processed == 1
    assert second.cameras["cam1"][0].frame_seq == 3
    assert backend.infer_calls == 2

    snapshot = metrics.snapshot()
    counters = snapshot["counters"]
    assert counters["frames_inferred_total"] == 3.0
    assert counters["frames_inferred_total{camera_id=cam1}"] == 2.0
    assert counters["frames_inferred_total{camera_id=cam2}"] == 1.0
    assert counters["detections_total{camera_id=cam1}"] == 2.0
    assert snapshot["histograms"]["inference_latency_ms"]["count"] == 2
    assert snapshot["histograms"]["pipeline_latency_ms"]["count"] == 3
    info = pipeline.snapshot()
    assert info["steps"] == 3
    assert info["batch_size_configured"] == 8
    assert info["batch_size_effective"] == 8
    assert info["detector"]["state"] == "ready"
    assert set(info["cameras"]) == {"cam1", "cam2"}
    assert info["vram"]["name"] == "normal"


def test_vision_pipeline_vram_guard_degrades_batch_size(tmp_path: Path):
    config = make_config(
        cameras={
            "include": [],
            "exclude": [],
            "defaults": {**DEFAULT_CONFIG["cameras"]["defaults"], "detection_fps": 100.0},
            "overrides": {},
        },
        gpu={
            **DEFAULT_CONFIG["gpu"],
            "batch_size": 4,
            "guard_interval_s": 1.0,
        },
    )
    detector, backend = make_detector(
        tmp_path, config, lambda images: [[] for _ in images]
    )
    provider = FakeVramProvider(
        [
            VramSample(used_mb=3000, total_mb=8192),
            VramSample(used_mb=6500, total_mb=8192),
            VramSample(used_mb=7300, total_mb=8192),
        ]
    )
    now = [0.0]
    metrics = MetricsRegistry()
    pipeline = VisionPipeline(
        config,
        detector,
        metrics=metrics,
        vram_provider=provider,
        clock=lambda: now[0],
        perf_counter=lambda: 1.0,
    )
    for index in range(4):
        pipeline.register_camera(f"cam{index}")

    def push_all(seq: int, at: float) -> None:
        for index in range(4):
            pipeline.enqueue(make_frame(f"cam{index}", seq, at))

    push_all(1, 0.0)
    normal = pipeline.step()
    assert normal.frames_processed == 4
    assert normal.batch_size == 4
    assert backend.infer_calls == 1 and backend.last_batch_size == 4
    assert pipeline.guard.level is DegradationLevel.NORMAL

    # Guard check is throttled by guard_interval_s: +0.5 s does not resample.
    now[0] = 0.5
    push_all(2, 0.5)
    pipeline.step()
    assert provider._index == 1  # noqa: SLF001 - inspect fake provider reads

    # At +1.0 s the provider returns a warning-level sample.
    now[0] = 1.0
    push_all(3, 1.0)
    backend.infer_calls = 0
    warn = pipeline.step()
    assert pipeline.guard.level is DegradationLevel.WARN
    assert warn.frames_processed == 4
    assert warn.batch_size == 2
    assert backend.infer_calls == 2
    assert backend.last_batch_size == 2

    # At +2.0 s the provider returns a hard-limit sample: single-frame chunks.
    now[0] = 2.0
    push_all(4, 2.0)
    backend.infer_calls = 0
    hard = pipeline.step()
    assert pipeline.guard.level is DegradationLevel.HARD
    assert hard.frames_processed == 4
    assert hard.batch_size == 1
    assert backend.infer_calls == 4
    assert backend.last_batch_size == 1
    snapshot = pipeline.snapshot()
    assert snapshot["vram"]["name"] == "hard"
    assert snapshot["batch_size_effective"] == 1
    counters = metrics.snapshot()["counters"]
    assert counters["vram_alert_total"] == 2.0
    assert metrics.snapshot()["gauges"]["vram_used_mb"] == 7300.0
    assert metrics.snapshot()["gauges"]["batch_size_effective"] == 1.0


def test_vision_pipeline_detector_error_propagates_and_counts(tmp_path: Path):
    config = make_config()
    write_model(tmp_path)
    detector = Detector(
        config.detector,
        root=tmp_path,
        backend=FakeDetectorBackend(fail_infer=True),
        gpu_config=config.gpu,
    )
    detector.ensure_ready()
    metrics = MetricsRegistry()
    pipeline = VisionPipeline(config, detector, metrics=metrics)
    pipeline.register_camera("cam1")
    pipeline.enqueue(make_frame("cam1", 1, 1.0))
    with pytest.raises(DetectorError, match="simulated"):
        pipeline.step()
    assert "DetectorError" in (pipeline.last_error or "")
    counters = metrics.snapshot()["counters"]
    assert counters["detector_errors_total{camera_id=cam1}"] == 1.0
    assert pipeline.steps == 1
    assert "cam1" in pipeline.camera_ids


def test_vision_pipeline_registration_errors_and_close(tmp_path: Path):
    config = make_config()
    detector, _backend = make_detector(tmp_path, config)
    pipeline = VisionPipeline(config, detector)
    cam1 = pipeline.register_camera("cam1")
    with pytest.raises(PipelineError, match="already registered"):
        pipeline.register_camera("cam1")
    with pytest.raises(PipelineError, match="not registered"):
        pipeline.enqueue(make_frame("camX", 1, 1.0))
    with pytest.raises(PipelineError, match="not registered"):
        pipeline.camera("camX")
    pipeline.remove_camera("camX")  # no-op
    pipeline.remove_camera("cam1")
    assert cam1.queue.closed is True
    assert pipeline.camera_ids == ()
    with pytest.raises(PipelineError, match="VisionConfig"):
        VisionPipeline("bad", detector)  # type: ignore[arg-type]
    with pytest.raises(PipelineError, match="detector"):
        VisionPipeline(config, None)  # type: ignore[arg-type]
    cam2 = pipeline.register_camera("cam2")
    pipeline.close()
    assert cam2.queue.closed is True
    assert pipeline.camera_ids == ()


def test_pipeline_with_real_dispatcher_writes_jsonl(tmp_path: Path):
    config = make_config(events={"track_emit_interval_ms": 0})
    detector, _backend = make_detector(
        tmp_path, config, lambda images: [[det()] for _ in images]
    )
    sink = JsonlEventSink(tmp_path / "events.jsonl", max_bytes=1024 * 1024, keep_files=2)
    dispatcher = EventDispatcher(sink, maxsize=8).start()
    try:
        pipeline = VisionPipeline(config, detector, dispatcher=dispatcher)
        pipeline.register_camera("cam1")
        pipeline.enqueue(make_frame("cam1", 1, 1.0))
        result = pipeline.step()
        assert result.frames_processed == 1
        assert dispatcher.flush(timeout=2.0)
    finally:
        assert dispatcher.close(timeout=2.0) is True
    records = list(iter_jsonl(tmp_path / "events.jsonl"))
    assert len(records) == 1
    assert records[0]["event_type"] == "tracked_detection"
    assert records[0]["camera_id"] == "cam1"
    assert records[0]["data"]["track_id"] == 1
    assert records[0]["data"]["label"] == "car"
    assert "image" not in records[0]["data"]


def test_vision_pipeline_run_forever_processes_and_stops(tmp_path: Path):
    config = make_config(
        cameras={
            "include": [],
            "exclude": [],
            "defaults": {**DEFAULT_CONFIG["cameras"]["defaults"], "detection_fps": 100.0},
            "overrides": {},
        }
    )
    detector, _backend = make_detector(
        tmp_path, config, lambda images: [[det()] for _ in images]
    )
    pipeline = VisionPipeline(config, detector)
    pipeline.register_camera("cam1")
    pipeline.enqueue(make_frame("cam1", 1, 1.0))
    stop = threading.Event()
    thread = threading.Thread(
        target=pipeline.run_forever, args=(stop,), kwargs={"idle_sleep_s": 0.005}
    )
    thread.start()
    try:
        deadline = time.monotonic() + 2.0
        while pipeline.camera("cam1").frames_processed < 1 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert pipeline.camera("cam1").frames_processed >= 1
    finally:
        stop.set()
        thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert pipeline.steps >= 1
