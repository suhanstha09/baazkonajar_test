"""Stage 2 detector tests: RawDetection, model resolution, filtering, VRAM guard."""

from __future__ import annotations

from pathlib import Path

import pytest

from vms_vision.config import DEFAULT_CONFIG, parse_config
from vms_vision.contracts import FramePacket
from vms_vision.detector import (
    DegradationLevel,
    Detector,
    DetectorError,
    FakeDetectorBackend,
    ModelNotFoundError,
    RawDetection,
    VramGuard,
    resolve_model_path,
)
from vms_vision.telemetry import FakeVramProvider, VramSample


def make_frame(seq: int = 0, width: int = 640, height: int = 480) -> FramePacket:
    return FramePacket(
        camera_id="cam1",
        frame_seq=seq,
        captured_at_monotonic=1.0 + seq,
        captured_at_wall=1000.0 + seq,
        width=width,
        height=height,
        image=object(),
    )


def make_config(**overrides):
    data = {**DEFAULT_CONFIG}
    if overrides:
        data = {**DEFAULT_CONFIG, **overrides}
    return parse_config(data)


def write_model(root: Path, relative: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fake-engine")
    return path


# ---------------------------------------------------------------------------
# RawDetection
# ---------------------------------------------------------------------------


def test_raw_detection_validates_and_clamps():
    det = RawDetection(label=" Person ", confidence=0.9, x=-0.1, y=0.2, w=0.5, h=0.4)
    assert det.label == "person"
    assert det.x == 0.0
    assert det.y == 0.2
    assert det.w == pytest.approx(0.5)
    assert det.h == pytest.approx(0.4)
    with pytest.raises(ValueError, match="label"):
        RawDetection(label="  ", confidence=0.5, x=0.1, y=0.1, w=0.1, h=0.1)
    with pytest.raises(ValueError, match="confidence"):
        RawDetection(label="car", confidence=1.2, x=0.1, y=0.1, w=0.1, h=0.1)
    with pytest.raises(ValueError, match="empty"):
        RawDetection(label="car", confidence=0.5, x=1.0, y=0.1, w=0.1, h=0.1)
    with pytest.raises(ValueError, match="class_id"):
        RawDetection(label="car", confidence=0.5, x=0.1, y=0.1, w=0.1, h=0.1, class_id=-1)


# ---------------------------------------------------------------------------
# Model path resolution
# ---------------------------------------------------------------------------


def test_resolve_model_path_prefers_engine_then_fallback(tmp_path: Path):
    engine = write_model(tmp_path, "models/person.engine")
    onnx = write_model(tmp_path, "models/person.onnx")
    assert resolve_model_path("models/person.engine", "models/person.onnx", tmp_path) == engine
    engine.unlink()
    assert resolve_model_path("models/person.engine", "models/person.onnx", tmp_path) == onnx
    onnx.unlink()
    with pytest.raises(ModelNotFoundError, match="searched"):
        resolve_model_path("models/person.engine", "models/person.onnx", tmp_path)
    with pytest.raises(ModelNotFoundError, match="no engine"):
        resolve_model_path(None, None, tmp_path)


# ---------------------------------------------------------------------------
# Detector lifecycle and filtering
# ---------------------------------------------------------------------------


def test_detector_load_warmup_and_describe(tmp_path: Path):
    write_model(tmp_path, "data/vision/models/person_vehicle.engine")
    config = make_config()
    backend = FakeDetectorBackend()
    detector = Detector(config.detector, root=tmp_path, backend=backend, gpu_config=config.gpu)
    assert detector.state == "unloaded"
    assert not detector.ready
    with pytest.raises(DetectorError, match="not ready"):
        detector.detect_batch([make_frame()])

    detector.load()
    assert detector.state == "ready"
    assert backend.loaded_path and backend.loaded_path.endswith("person_vehicle.engine")
    assert backend.load_kwargs["input_size"] == 640
    assert backend.load_kwargs["use_fp16"] is True
    assert backend.load_kwargs["device"] == 0
    assert "license_plate" not in backend.load_kwargs["classes"]

    detector.warmup()
    assert backend.warmup_calls == 1
    assert detector.ready

    info = detector.describe()
    assert info["state"] == "ready"
    assert info["warmed_up"] is True
    assert info["backend"]["backend"] == "fake"
    assert info["classes"] == sorted(config.detector.classes)
    assert info["model_path"].endswith("person_vehicle.engine")
    assert info["input_size"] == 640
    detector.close()
    assert backend.closed
    assert not detector.ready


def test_detector_load_error_sets_degraded_and_fallback_path(tmp_path: Path):
    write_model(tmp_path, "models/person.engine")
    write_model(tmp_path, "models/person.onnx")
    config = make_config()
    detector = Detector(
        config.detector,
        root=tmp_path,
        backend=FakeDetectorBackend(),
        model_path="models/person.engine",
    )
    detector.load()
    assert detector.describe()["model_path"].endswith("person.engine")

    # Engine missing, fallback ONNX exists -> fallback is loaded.
    fallback_config = parse_config(
        {
            **DEFAULT_CONFIG,
            "detector": {
                **DEFAULT_CONFIG["detector"],
                "engine_path": "models/missing.engine",
                "fallback_onnx_path": "models/person.onnx",
            },
        }
    )
    fallback_detector = Detector(
        fallback_config.detector, root=tmp_path, backend=FakeDetectorBackend()
    )
    fallback_detector.load()
    assert fallback_detector.describe()["model_path"].endswith("person.onnx")

    failing = Detector(
        config.detector,
        root=tmp_path,
        backend=FakeDetectorBackend(fail_load=True),
        model_path="models/person.engine",
    )
    with pytest.raises(DetectorError, match="simulated detector load failure"):
        failing.load()
    assert failing.state == "degraded"
    assert "simulated" in (failing.last_error or "")
    assert "last_error" in failing.describe()

    missing = Detector(config.detector, root=tmp_path, backend=FakeDetectorBackend())
    with pytest.raises(ModelNotFoundError):
        missing.load()
    assert missing.state == "degraded"


def test_detector_filters_by_confidence_class_and_limit(tmp_path: Path):
    write_model(tmp_path, "models/m.engine")
    config = make_config()
    batch = [
        RawDetection("car", 0.92, 0.1, 0.1, 0.2, 0.2, 2),
        RawDetection("person", 0.86, 0.3, 0.3, 0.1, 0.3, 0),
        RawDetection("license_plate", 0.99, 0.1, 0.1, 0.05, 0.02, 7),
        RawDetection("car", 0.20, 0.5, 0.5, 0.2, 0.2, 2),  # below 0.35
        RawDetection("car", 0.80, 0.6, 0.6, 0.2, 0.2, 2),
    ]
    backend = FakeDetectorBackend(lambda images: [batch for _ in images])
    detector = Detector(config.detector, root=tmp_path, backend=backend, model_path="models/m.engine")
    detector.ensure_ready()
    result = detector.detect_batch([make_frame(0), make_frame(1)])
    assert len(result) == 2
    labels = [det.label for det in result[0]]
    confidences = [det.confidence for det in result[0]]
    assert labels == ["car", "person", "car"]
    assert confidences == sorted(confidences, reverse=True)
    assert all(det.label != "license_plate" for det in result[0])
    assert all(det.confidence >= 0.35 for det in result[0])

    # max_detections cap
    limited_config = parse_config(
        {**DEFAULT_CONFIG, "detector": {**DEFAULT_CONFIG["detector"], "max_detections": 1}}
    )
    limited = Detector(
        limited_config.detector,
        root=tmp_path,
        backend=FakeDetectorBackend(lambda images: [batch for _ in images]),
        model_path="models/m.engine",
    )
    limited.ensure_ready()
    assert len(limited.detect_batch([make_frame()])[0]) == 1
    assert limited.detect_batch([make_frame()])[0][0].confidence == 0.92


def test_detector_backend_failures_and_bad_shapes(tmp_path: Path):
    write_model(tmp_path, "models/m.engine")
    config = make_config()

    failing = Detector(
        config.detector,
        root=tmp_path,
        backend=FakeDetectorBackend(fail_infer=True),
        model_path="models/m.engine",
    )
    failing.ensure_ready()
    with pytest.raises(DetectorError, match="simulated detector inference failure"):
        failing.detect_batch([make_frame()])

    mismatched = Detector(
        config.detector,
        root=tmp_path,
        backend=FakeDetectorBackend([[]]),  # 0 frames returned for 2 input frames
        model_path="models/m.engine",
    )
    mismatched.ensure_ready()
    with pytest.raises(DetectorError, match="mismatched"):
        mismatched.detect_batch([make_frame(0), make_frame(1)])

    # empty input never touches the backend
    good = Detector(
        config.detector,
        root=tmp_path,
        backend=FakeDetectorBackend(),
        model_path="models/m.engine",
    )
    good.ensure_ready()
    calls = good.backend.infer_calls  # type: ignore[attr-defined]
    assert good.detect_batch([]) == []
    assert good.backend.infer_calls == calls  # type: ignore[attr-defined]


def test_fake_backend_iterable_plans_and_per_frame_counts():
    backend = FakeDetectorBackend(
        [
            [[RawDetection("car", 0.9, 0.1, 0.1, 0.2, 0.2)]],
            [[], [RawDetection("person", 0.9, 0.2, 0.2, 0.1, 0.2)]],
        ]
    )
    backend.load(
        "m",
        input_size=640,
        confidence=0.35,
        nms_iou=0.5,
        classes=("car",),
        max_detections=10,
        use_fp16=True,
        device=0,
    )
    first = backend.infer([object()], input_size=640, confidence=0.35, nms_iou=0.5, max_detections=10)
    second = backend.infer([object(), object()], input_size=640, confidence=0.35, nms_iou=0.5, max_detections=10)
    third = backend.infer([object()], input_size=640, confidence=0.35, nms_iou=0.5, max_detections=10)
    assert len(first) == 1 and len(second) == 2 and third == [[]]


# ---------------------------------------------------------------------------
# VRAM guard
# ---------------------------------------------------------------------------


def vram(used: float, total: float = 8192.0) -> VramSample:
    return VramSample(used_mb=used, total_mb=total)


def test_vram_guard_degrades_batch_and_recovers_with_hysteresis():
    guard = VramGuard(budget_mb=5120, warn_mb=6144, hard_mb=7168, max_batch_size=8)
    assert guard.level == DegradationLevel.NORMAL
    assert guard.effective_batch_size() == 8
    assert guard.effective_batch_size(4) == 4
    assert guard.observe(vram(3000)) == DegradationLevel.NORMAL
    assert guard.alerts == 0

    assert guard.observe(vram(6500)) == DegradationLevel.WARN
    assert guard.degraded
    assert guard.alerts == 1
    assert guard.effective_batch_size(8) == 4
    assert guard.effective_batch_size(1) == 1

    assert guard.observe(vram(7300)) == DegradationLevel.HARD
    assert guard.alerts == 2
    assert guard.effective_batch_size(8) == 1

    # One low sample is not enough to recover.
    assert guard.observe(vram(4000)) == DegradationLevel.HARD
    assert guard.effective_batch_size(8) == 1
    assert guard.observe(vram(4000)) == DegradationLevel.NORMAL
    assert guard.recoveries == 1
    assert guard.effective_batch_size(8) == 8

    # WARN recovers to NORMAL after two samples; None keeps state.
    guard.observe(vram(6300))
    assert guard.level == DegradationLevel.WARN
    assert guard.observe(None) == DegradationLevel.WARN
    guard.observe(vram(5000))
    assert guard.level == DegradationLevel.WARN
    guard.observe(vram(5000))
    assert guard.level == DegradationLevel.NORMAL


def test_vram_guard_from_config_and_validation(tmp_path: Path):
    config = make_config()
    guard = VramGuard.from_gpu_config(config.gpu)
    assert guard.effective_batch_size() == config.gpu.batch_size

    with pytest.raises(ValueError, match="thresholds"):
        VramGuard(budget_mb=6000, warn_mb=5000, hard_mb=7000, max_batch_size=4)
    with pytest.raises(ValueError, match="max_batch_size"):
        VramGuard(budget_mb=100, warn_mb=200, hard_mb=300, max_batch_size=0)
    with pytest.raises(ValueError, match="recover_samples"):
        VramGuard(budget_mb=100, warn_mb=200, hard_mb=300, max_batch_size=2, recover_samples=0)

    # Fake provider works with guard loop.
    provider = FakeVramProvider([vram(3000), vram(6500)])
    assert guard.observe(provider.read()) == DegradationLevel.NORMAL
    assert guard.observe(provider.read()) == DegradationLevel.WARN
