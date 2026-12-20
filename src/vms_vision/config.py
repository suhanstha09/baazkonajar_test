"""Configuration loading and validation.

Stage 1 implementation.

The loader merges a user config over :data:`DEFAULT_CONFIG`, validates every
section, and returns an immutable :class:`VisionConfig`. Invalid values raise
:class:`ConfigError` with the exact key path so startup fails loudly instead of
running with a silently partial configuration.

YAML requires PyYAML (``requirements/vision.txt``). JSON is also supported
without extra dependencies, which keeps unit tests and small deployments
stdlib-only. Paths are stored as written; the runtime resolves them against the
repository root at startup.

See ``config/vision.example.yaml`` and
``docs/vision-pipeline/01-architecture.md``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .contracts import KNOWN_LABELS, PLATE_LABELS

__all__ = [
    "CameraDefaults",
    "CameraOverride",
    "CamerasConfig",
    "ConfigError",
    "DatasetConfig",
    "DetectorConfig",
    "DEFAULT_CONFIG",
    "EventsConfig",
    "GpuConfig",
    "OcrAggregateConfig",
    "OcrConfig",
    "OcrPaddleConfig",
    "OcrTesseractConfig",
    "PathsConfig",
    "PlateConfig",
    "PlateCropConfig",
    "PlateDetectorConfig",
    "PlateGateConfig",
    "QueuesConfig",
    "RetentionCategoryConfig",
    "RetentionConfig",
    "RuntimeConfig",
    "TelemetryConfig",
    "TrackerConfig",
    "TrainingConfig",
    "VisionConfig",
    "ZoneConfig",
    "ZonesConfig",
    "load_config",
    "parse_config",
]

LOG_LEVELS = ("debug", "info", "warning", "error")
SOURCES = ("sub", "main")
TRACKER_KINDS = ("bytetrack", "botsort")
OCR_ENGINES = ("paddleocr", "tesseract", "fake")
EVENT_SINKS = ("jsonl", "sqlite", "adapter_webhook")
ZONE_ANCHORS = ("bottom_center", "center")


class ConfigError(ValueError):
    """Raised when a configuration file is missing, malformed, or invalid."""


# ---------------------------------------------------------------------------
# Defaults (mirror config/vision.example.yaml; comments live in that file)
# ---------------------------------------------------------------------------

DEFAULT_CONFIG: dict[str, Any] = {
    "version": 1,
    "paths": {
        "data_root": "data/vision",
        "clips_dir": "data/vision/clips",
        "crops_dir": "data/vision/crops",
        "plates_dir": "data/vision/plates",
        "events_dir": "data/vision/events",
        "datasets_dir": "data/vision/datasets",
        "runs_dir": "data/vision/runs",
        "models_dir": "data/vision/models",
        "logs_dir": "logs/vision",
    },
    "runtime": {
        "status_host": "127.0.0.1",
        "status_port": 3010,
        "adapter_url": "http://127.0.0.1:3002",
        "mediamtx_rtsp_base": "rtsp://127.0.0.1:8554",
        "camera_poll_seconds": 30.0,
        "log_level": "info",
    },
    "cameras": {
        "include": [],
        "exclude": ["fleet_01_vehicle_live"],
        "defaults": {
            "enabled": True,
            "detection_fps": 5.0,
            "source": "sub",
            "plate_source": "main",
            "plate_enabled": True,
            "zones_required": False,
        },
        "overrides": {},
    },
    "queues": {
        "frame_maxsize": 2,
        "inference_ready_maxsize": 32,
        "ocr_maxsize": 64,
        "crop_save_maxsize": 32,
        "event_maxsize": 512,
        "dataset_maxsize": 16,
        "telemetry_maxsize": 128,
    },
    "gpu": {
        "device": 0,
        "vram_budget_mb": 5120,
        "vram_warn_mb": 6144,
        "vram_hard_mb": 7168,
        "guard_interval_s": 5.0,
        "batch_size": 8,
        "batch_timeout_ms": 15.0,
        "enable_fp16": True,
        "fallback_cpu_on_error": False,
    },
    "detector": {
        "engine_path": "data/vision/models/person_vehicle.engine",
        "fallback_onnx_path": None,
        "input_size": 640,
        "confidence": 0.35,
        "nms_iou": 0.5,
        "max_detections": 100,
        "classes": ["person", "bicycle", "car", "motorcycle", "bus", "truck"],
    },
    "plate_detector": {
        "enabled": True,
        "engine_path": "data/vision/models/plate.engine",
        "fallback_onnx_path": "web/public/models/plates/plate-small-quantized.onnx",
        "input_size": 640,
        "confidence": 0.35,
    },
    "tracker": {
        "kind": "bytetrack",
        "track_high_thresh": 0.5,
        "track_low_thresh": 0.1,
        "new_track_thresh": 0.6,
        "match_thresh": 0.8,
        "track_buffer": 30,
        "min_hits": 2,
        "lost_ttl_ms": 1500,
        "instant_confirm_confidence": 0.75,
    },
    "zones": {
        "require_match": True,
        "anchor": "bottom_center",
        "cameras": {},
    },
    "plate": {
        "enabled": True,
        "label": "license_plate",
        "gate": {
            "min_confidence": 0.55,
            "min_pixel_width": 48,
            "min_pixel_height": 16,
            "min_sharpness": 80.0,
            "min_track_hits": 3,
            "cooldown_ms": 15000,
            "per_camera_per_minute": 60,
            "dedupe_pending_per_track": True,
        },
        "crop": {
            "padding_fraction": 0.12,
            "upscale_min_width": 320,
            "jpeg_quality": 90,
            "save_crops": True,
            "ttl_hours": 72,
        },
    },
    "ocr": {
        "enabled": True,
        "engine": "paddleocr",
        "device": "cpu",
        "languages": ["en", "ne"],
        "timeout_ms": 4000,
        "max_attempts": 2,
        "circuit_breaker_failures": 10,
        "circuit_breaker_cooldown_s": 60.0,
        "aggregate": {
            "min_reads": 2,
            "min_agreement": 0.6,
            "emit_confidence": 0.75,
            "flush_on_track_end": True,
            "window_ms": 20000,
            "dedupe_ms": 60000,
        },
        "tesseract": {"psm": 7},
        "paddleocr": {"use_angle_cls": True},
    },
    "events": {
        "sink": "jsonl",
        "jsonl_path": "data/vision/events/events.jsonl",
        "max_file_mb": 64,
        "keep_files": 20,
        "sqlite_path": "data/vision/events/vision.sqlite",
        "webhook_url": None,
        "track_emit_interval_ms": 1000,
    },
    "retention": {
        "enabled": True,
        "sweep_interval_s": 60.0,
        "min_free_gb": 50.0,
        "emergency_free_gb": 20.0,
        "max_deletes_per_sweep": 500,
        "keep_model_versions": 2,
        "categories": {
            "crops": {
                "path": "data/vision/crops",
                "max_gb": 40.0,
                "ttl_hours": 72.0,
            },
            "plates": {
                "path": "data/vision/plates",
                "max_gb": 20.0,
                "ttl_hours": 720.0,
            },
            "events": {
                "path": "data/vision/events",
                "max_gb": 5.0,
                "ttl_hours": 2160.0,
            },
            "logs": {
                "path": "logs/vision",
                "max_gb": 5.0,
                "ttl_hours": 168.0,
            },
            "datasets": {
                "path": "data/vision/datasets",
                "max_gb": 150.0,
                "ttl_hours": 0.0,
                "keep": True,
            },
            "runs": {
                "path": "data/vision/runs",
                "max_gb": 100.0,
                "ttl_hours": 0.0,
                "keep": True,
            },
        },
    },
    "telemetry": {
        "log_interval_s": 5.0,
        "log_path": "logs/vision/telemetry.jsonl",
        "max_file_mb": 32,
        "keep_files": 10,
        "latency_p95_warn_ms": 300.0,
        "vram_warn_mb": 6144,
        "vram_hard_mb": 7168,
        "sample_queue_depth": True,
    },
    "training": {
        "gpu_lock_path": "data/vision/models/.gpu.lock",
        "base_model": "yolo11s.pt",
        "imgsz": 640,
        "batch": 8,
        "epochs": 150,
        "patience": 30,
        "workers": 6,
        "amp": True,
        "keep_runs": 3,
    },
    "dataset": {
        "sample_fps": 1.0,
        "max_frames_per_camera_per_day": 5000,
        "split_ratios": [0.70, 0.15, 0.15],
        "split_seed": 42,
        "class_names": ["person", "bicycle", "car", "motorcycle", "bus", "truck"],
    },
}


# ---------------------------------------------------------------------------
# Parsed sections
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PathsConfig:
    data_root: str
    clips_dir: str
    crops_dir: str
    plates_dir: str
    events_dir: str
    datasets_dir: str
    runs_dir: str
    models_dir: str
    logs_dir: str


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    status_host: str
    status_port: int
    adapter_url: str
    mediamtx_rtsp_base: str
    camera_poll_seconds: float
    log_level: str


@dataclass(frozen=True, slots=True)
class CameraDefaults:
    enabled: bool
    detection_fps: float
    source: str
    plate_source: str
    plate_enabled: bool
    zones_required: bool


@dataclass(frozen=True, slots=True)
class CameraOverride:
    enabled: bool | None = None
    detection_fps: float | None = None
    source: str | None = None
    plate_source: str | None = None
    plate_enabled: bool | None = None
    zones_required: bool | None = None


@dataclass(frozen=True, slots=True)
class CamerasConfig:
    include: tuple[str, ...]
    exclude: tuple[str, ...]
    defaults: CameraDefaults
    overrides: Mapping[str, CameraOverride]


@dataclass(frozen=True, slots=True)
class QueuesConfig:
    frame_maxsize: int
    inference_ready_maxsize: int
    ocr_maxsize: int
    crop_save_maxsize: int
    event_maxsize: int
    dataset_maxsize: int
    telemetry_maxsize: int


@dataclass(frozen=True, slots=True)
class GpuConfig:
    device: int
    vram_budget_mb: int
    vram_warn_mb: int
    vram_hard_mb: int
    guard_interval_s: float
    batch_size: int
    batch_timeout_ms: float
    enable_fp16: bool
    fallback_cpu_on_error: bool


@dataclass(frozen=True, slots=True)
class DetectorConfig:
    engine_path: str
    fallback_onnx_path: str | None
    input_size: int
    confidence: float
    nms_iou: float
    max_detections: int
    classes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PlateDetectorConfig:
    enabled: bool
    engine_path: str
    fallback_onnx_path: str | None
    input_size: int
    confidence: float


@dataclass(frozen=True, slots=True)
class TrackerConfig:
    kind: str
    track_high_thresh: float
    track_low_thresh: float
    new_track_thresh: float
    match_thresh: float
    track_buffer: int
    min_hits: int
    lost_ttl_ms: int
    instant_confirm_confidence: float


@dataclass(frozen=True, slots=True)
class ZoneConfig:
    name: str
    points: tuple[tuple[float, float], ...]
    labels: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ZonesConfig:
    require_match: bool
    anchor: str
    cameras: Mapping[str, tuple[ZoneConfig, ...]]


@dataclass(frozen=True, slots=True)
class PlateGateConfig:
    min_confidence: float
    min_pixel_width: int
    min_pixel_height: int
    min_sharpness: float
    min_track_hits: int
    cooldown_ms: int
    per_camera_per_minute: int
    dedupe_pending_per_track: bool


@dataclass(frozen=True, slots=True)
class PlateCropConfig:
    padding_fraction: float
    upscale_min_width: int
    jpeg_quality: int
    save_crops: bool
    ttl_hours: float


@dataclass(frozen=True, slots=True)
class PlateConfig:
    enabled: bool
    label: str
    gate: PlateGateConfig
    crop: PlateCropConfig


@dataclass(frozen=True, slots=True)
class OcrAggregateConfig:
    min_reads: int
    min_agreement: float
    emit_confidence: float
    flush_on_track_end: bool
    window_ms: int
    dedupe_ms: int


@dataclass(frozen=True, slots=True)
class OcrTesseractConfig:
    psm: int


@dataclass(frozen=True, slots=True)
class OcrPaddleConfig:
    use_angle_cls: bool


@dataclass(frozen=True, slots=True)
class OcrConfig:
    enabled: bool
    engine: str
    device: str
    languages: tuple[str, ...]
    timeout_ms: int
    max_attempts: int
    circuit_breaker_failures: int
    circuit_breaker_cooldown_s: float
    aggregate: OcrAggregateConfig
    tesseract: OcrTesseractConfig
    paddleocr: OcrPaddleConfig


@dataclass(frozen=True, slots=True)
class EventsConfig:
    sink: str
    jsonl_path: str
    max_file_mb: int
    keep_files: int
    sqlite_path: str
    webhook_url: str | None
    track_emit_interval_ms: int


@dataclass(frozen=True, slots=True)
class RetentionCategoryConfig:
    name: str
    path: str
    max_gb: float
    ttl_hours: float
    keep: bool


@dataclass(frozen=True, slots=True)
class RetentionConfig:
    enabled: bool
    sweep_interval_s: float
    min_free_gb: float
    emergency_free_gb: float
    max_deletes_per_sweep: int
    keep_model_versions: int
    categories: tuple[RetentionCategoryConfig, ...]


@dataclass(frozen=True, slots=True)
class TelemetryConfig:
    log_interval_s: float
    log_path: str
    max_file_mb: int
    keep_files: int
    latency_p95_warn_ms: float
    vram_warn_mb: int
    vram_hard_mb: int
    sample_queue_depth: bool


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    gpu_lock_path: str
    base_model: str
    imgsz: int
    batch: int
    epochs: int
    patience: int
    workers: int
    amp: bool
    keep_runs: int


@dataclass(frozen=True, slots=True)
class DatasetConfig:
    sample_fps: float
    max_frames_per_camera_per_day: int
    split_ratios: tuple[float, float, float]
    split_seed: int
    class_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class VisionConfig:
    version: int
    paths: PathsConfig
    runtime: RuntimeConfig
    cameras: CamerasConfig
    queues: QueuesConfig
    gpu: GpuConfig
    detector: DetectorConfig
    plate_detector: PlateDetectorConfig
    tracker: TrackerConfig
    zones: ZonesConfig
    plate: PlateConfig
    ocr: OcrConfig
    events: EventsConfig
    retention: RetentionConfig
    telemetry: TelemetryConfig
    training: TrainingConfig
    dataset: DatasetConfig
    source_path: str | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def camera_settings(self, camera_id: str) -> dict[str, Any]:
        """Return defaults merged with the camera's override.

        Unknown camera ids are allowed here (the adapter inventory decides
        which cameras exist); they simply receive the defaults.
        """

        if not isinstance(camera_id, str) or not camera_id.strip():
            raise ConfigError("camera_id must be a non-empty string")
        settings = asdict(self.cameras.defaults)
        override = self.cameras.overrides.get(camera_id)
        if override is not None:
            for key, value in asdict(override).items():
                if value is not None:
                    settings[key] = value
        settings["camera_id"] = camera_id
        return settings

    def is_camera_enabled(self, camera_id: str) -> bool:
        return bool(self.camera_settings(camera_id)["enabled"])

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical parsed config (without raw/source metadata)."""

        data = asdict(self)
        data.pop("raw", None)
        data.pop("source_path", None)
        return data

    def sha256(self) -> str:
        """Stable hash used by telemetry/soak reports and model run metadata."""

        payload = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _where(where: str, key: str) -> str:
    return f"{where}.{key}" if where else key


def _expect_mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{where} must be a mapping, got {type(value).__name__}")
    return value


def _check_keys(mapping: Mapping[str, Any], allowed: Sequence[str], where: str) -> None:
    unknown = sorted(set(mapping) - set(allowed))
    if unknown:
        raise ConfigError(
            f"{where} has unknown key(s) {unknown}; allowed keys are {sorted(allowed)}"
        )


def _require_key(mapping: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise ConfigError(f"{where}.{key} is required")
    return mapping[key]


def _as_bool(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{where} must be a bool, got {type(value).__name__}")
    return value


def _as_int(
    value: Any,
    where: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{where} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{where} must be <= {maximum}, got {value}")
    return value


def _as_float(
    value: Any,
    where: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ConfigError(f"{where} must be finite, got {value!r}")
    if minimum is not None and number < minimum:
        raise ConfigError(f"{where} must be >= {minimum}, got {number}")
    if maximum is not None and number > maximum:
        raise ConfigError(f"{where} must be <= {maximum}, got {number}")
    return number


def _as_str(
    value: Any,
    where: str,
    *,
    choices: Sequence[str] | None = None,
    allow_empty: bool = False,
) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{where} must be a string, got {type(value).__name__}")
    if not allow_empty and not value.strip():
        raise ConfigError(f"{where} must be a non-empty string")
    if choices is not None and value not in choices:
        raise ConfigError(f"{where} must be one of {list(choices)}, got {value!r}")
    return value


def _as_str_list(value: Any, where: str) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ConfigError(f"{where} must be a list of strings")
    result: list[str] = []
    for index, item in enumerate(value):
        result.append(_as_str(item, f"{where}[{index}]"))
    return tuple(result)


def _as_optional_str(value: Any, where: str) -> str | None:
    if value is None:
        return None
    return _as_str(value, where)


def _as_ratio_triplet(value: Any, where: str) -> tuple[float, float, float]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ConfigError(f"{where} must be a list of three numbers")
    if len(value) != 3:
        raise ConfigError(f"{where} must contain exactly three ratios")
    ratios = tuple(_as_float(item, f"{where}[{index}]", minimum=0.0) for index, item in enumerate(value))
    if any(item <= 0.0 for item in ratios):
        raise ConfigError(f"{where} ratios must all be > 0")
    total = sum(ratios)
    if abs(total - 1.0) > 0.01:
        raise ConfigError(f"{where} must sum to 1.0 (got {total:.4f})")
    return ratios  # type: ignore[return-value]


def _polygon_area(points: Sequence[tuple[float, float]]) -> float:
    area = 0.0
    for index, (x1, y1) in enumerate(points):
        x2, y2 = points[(index + 1) % len(points)]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def _as_points(value: Any, where: str) -> tuple[tuple[float, float], ...]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ConfigError(f"{where} must be a list of [x, y] points")
    if len(value) < 3:
        raise ConfigError(f"{where} must contain at least 3 points")
    points: list[tuple[float, float]] = []
    for index, point in enumerate(value):
        point_where = f"{where}[{index}]"
        if isinstance(point, str) or not isinstance(point, Sequence) or len(point) != 2:
            raise ConfigError(f"{point_where} must be a two-number [x, y] pair")
        x = _as_float(point[0], f"{point_where}[0]", minimum=0.0, maximum=1.0)
        y = _as_float(point[1], f"{point_where}[1]", minimum=0.0, maximum=1.0)
        points.append((x, y))
    if _polygon_area(points) <= 0.0:
        raise ConfigError(f"{where} polygon has zero area")
    return tuple(points)


# ---------------------------------------------------------------------------
# Section parsers
# ---------------------------------------------------------------------------


def _parse_paths(raw: Mapping[str, Any]) -> PathsConfig:
    _check_keys(raw, tuple(DEFAULT_CONFIG["paths"]), "paths")
    return PathsConfig(
        data_root=_as_str(raw["data_root"], "paths.data_root"),
        clips_dir=_as_str(raw["clips_dir"], "paths.clips_dir"),
        crops_dir=_as_str(raw["crops_dir"], "paths.crops_dir"),
        plates_dir=_as_str(raw["plates_dir"], "paths.plates_dir"),
        events_dir=_as_str(raw["events_dir"], "paths.events_dir"),
        datasets_dir=_as_str(raw["datasets_dir"], "paths.datasets_dir"),
        runs_dir=_as_str(raw["runs_dir"], "paths.runs_dir"),
        models_dir=_as_str(raw["models_dir"], "paths.models_dir"),
        logs_dir=_as_str(raw["logs_dir"], "paths.logs_dir"),
    )


def _parse_runtime(raw: Mapping[str, Any]) -> RuntimeConfig:
    _check_keys(raw, tuple(DEFAULT_CONFIG["runtime"]), "runtime")
    return RuntimeConfig(
        status_host=_as_str(raw["status_host"], "runtime.status_host"),
        status_port=_as_int(raw["status_port"], "runtime.status_port", minimum=1, maximum=65535),
        adapter_url=_as_str(raw["adapter_url"], "runtime.adapter_url"),
        mediamtx_rtsp_base=_as_str(raw["mediamtx_rtsp_base"], "runtime.mediamtx_rtsp_base"),
        camera_poll_seconds=_as_float(
            raw["camera_poll_seconds"], "runtime.camera_poll_seconds", minimum=1.0
        ),
        log_level=_as_str(raw["log_level"], "runtime.log_level", choices=LOG_LEVELS),
    )


def _parse_camera_defaults(raw: Mapping[str, Any]) -> CameraDefaults:
    where = "cameras.defaults"
    _check_keys(raw, tuple(DEFAULT_CONFIG["cameras"]["defaults"]), where)
    return CameraDefaults(
        enabled=_as_bool(raw["enabled"], f"{where}.enabled"),
        detection_fps=_as_float(
            raw["detection_fps"], f"{where}.detection_fps", minimum=0.1
        ),
        source=_as_str(raw["source"], f"{where}.source", choices=SOURCES),
        plate_source=_as_str(
            raw["plate_source"], f"{where}.plate_source", choices=SOURCES
        ),
        plate_enabled=_as_bool(raw["plate_enabled"], f"{where}.plate_enabled"),
        zones_required=_as_bool(
            raw["zones_required"], f"{where}.zones_required"
        ),
    )


def _parse_camera_override(raw: Mapping[str, Any], where: str) -> CameraOverride:
    _check_keys(
        raw,
        (
            "enabled",
            "detection_fps",
            "source",
            "plate_source",
            "plate_enabled",
            "zones_required",
        ),
        where,
    )
    return CameraOverride(
        enabled=None if raw.get("enabled") is None else _as_bool(raw["enabled"], f"{where}.enabled"),
        detection_fps=(
            None
            if raw.get("detection_fps") is None
            else _as_float(raw["detection_fps"], f"{where}.detection_fps", minimum=0.1)
        ),
        source=(
            None
            if raw.get("source") is None
            else _as_str(raw["source"], f"{where}.source", choices=SOURCES)
        ),
        plate_source=(
            None
            if raw.get("plate_source") is None
            else _as_str(raw["plate_source"], f"{where}.plate_source", choices=SOURCES)
        ),
        plate_enabled=(
            None
            if raw.get("plate_enabled") is None
            else _as_bool(raw["plate_enabled"], f"{where}.plate_enabled")
        ),
        zones_required=(
            None
            if raw.get("zones_required") is None
            else _as_bool(raw["zones_required"], f"{where}.zones_required")
        ),
    )


def _parse_cameras(raw: Mapping[str, Any]) -> CamerasConfig:
    _check_keys(raw, ("include", "exclude", "defaults", "overrides"), "cameras")
    defaults = _parse_camera_defaults(
        _expect_mapping(raw["defaults"], "cameras.defaults")
    )
    overrides_raw = _expect_mapping(raw["overrides"], "cameras.overrides")
    overrides: dict[str, CameraOverride] = {}
    for camera_id, override_raw in overrides_raw.items():
        camera_id = _as_str(camera_id, "cameras.overrides key")
        overrides[camera_id] = _parse_camera_override(
            _expect_mapping(override_raw, f"cameras.overrides.{camera_id}"),
            f"cameras.overrides.{camera_id}",
        )
    return CamerasConfig(
        include=_as_str_list(raw["include"], "cameras.include"),
        exclude=_as_str_list(raw["exclude"], "cameras.exclude"),
        defaults=defaults,
        overrides=overrides,
    )


def _parse_queues(raw: Mapping[str, Any]) -> QueuesConfig:
    _check_keys(raw, tuple(DEFAULT_CONFIG["queues"]), "queues")
    values = {
        key: _as_int(raw[key], f"queues.{key}", minimum=1)
        for key in DEFAULT_CONFIG["queues"]
    }
    if values["frame_maxsize"] > 8:
        raise ConfigError(
            "queues.frame_maxsize must be <= 8; latest-frame queues are meant to "
            "stay tiny (default 2)"
        )
    return QueuesConfig(**values)


def _parse_gpu(raw: Mapping[str, Any]) -> GpuConfig:
    _check_keys(raw, tuple(DEFAULT_CONFIG["gpu"]), "gpu")
    budget = _as_int(raw["vram_budget_mb"], "gpu.vram_budget_mb", minimum=256)
    warn = _as_int(raw["vram_warn_mb"], "gpu.vram_warn_mb", minimum=256)
    hard = _as_int(raw["vram_hard_mb"], "gpu.vram_hard_mb", minimum=256)
    if not (budget <= warn <= hard):
        raise ConfigError(
            "gpu VRAM thresholds must satisfy vram_budget_mb <= vram_warn_mb "
            f"<= vram_hard_mb (got {budget}, {warn}, {hard})"
        )
    return GpuConfig(
        device=_as_int(raw["device"], "gpu.device", minimum=0),
        vram_budget_mb=budget,
        vram_warn_mb=warn,
        vram_hard_mb=hard,
        guard_interval_s=_as_float(
            raw["guard_interval_s"], "gpu.guard_interval_s", minimum=0.1
        ),
        batch_size=_as_int(raw["batch_size"], "gpu.batch_size", minimum=1, maximum=64),
        batch_timeout_ms=_as_float(
            raw["batch_timeout_ms"], "gpu.batch_timeout_ms", minimum=0.0
        ),
        enable_fp16=_as_bool(raw["enable_fp16"], "gpu.enable_fp16"),
        fallback_cpu_on_error=_as_bool(
            raw["fallback_cpu_on_error"], "gpu.fallback_cpu_on_error"
        ),
    )


def _parse_detector(raw: Mapping[str, Any]) -> DetectorConfig:
    _check_keys(raw, tuple(DEFAULT_CONFIG["detector"]), "detector")
    classes = _as_str_list(raw["classes"], "detector.classes")
    if not classes:
        raise ConfigError("detector.classes must not be empty")
    unknown = sorted(set(classes) - KNOWN_LABELS)
    if unknown:
        raise ConfigError(
            f"detector.classes contains unknown label(s) {unknown}; "
            f"allowed labels are {sorted(KNOWN_LABELS)}"
        )
    return DetectorConfig(
        engine_path=_as_str(raw["engine_path"], "detector.engine_path"),
        fallback_onnx_path=_as_optional_str(
            raw["fallback_onnx_path"], "detector.fallback_onnx_path"
        ),
        input_size=_as_int(raw["input_size"], "detector.input_size", minimum=32),
        confidence=_as_float(
            raw["confidence"], "detector.confidence", minimum=0.0, maximum=1.0
        ),
        nms_iou=_as_float(raw["nms_iou"], "detector.nms_iou", minimum=0.0, maximum=1.0),
        max_detections=_as_int(
            raw["max_detections"], "detector.max_detections", minimum=1
        ),
        classes=classes,
    )


def _parse_plate_detector(raw: Mapping[str, Any]) -> PlateDetectorConfig:
    _check_keys(raw, tuple(DEFAULT_CONFIG["plate_detector"]), "plate_detector")
    return PlateDetectorConfig(
        enabled=_as_bool(raw["enabled"], "plate_detector.enabled"),
        engine_path=_as_str(raw["engine_path"], "plate_detector.engine_path"),
        fallback_onnx_path=_as_optional_str(
            raw["fallback_onnx_path"], "plate_detector.fallback_onnx_path"
        ),
        input_size=_as_int(
            raw["input_size"], "plate_detector.input_size", minimum=32
        ),
        confidence=_as_float(
            raw["confidence"],
            "plate_detector.confidence",
            minimum=0.0,
            maximum=1.0,
        ),
    )


def _parse_tracker(raw: Mapping[str, Any]) -> TrackerConfig:
    _check_keys(raw, tuple(DEFAULT_CONFIG["tracker"]), "tracker")
    return TrackerConfig(
        kind=_as_str(raw["kind"], "tracker.kind", choices=TRACKER_KINDS),
        track_high_thresh=_as_float(
            raw["track_high_thresh"],
            "tracker.track_high_thresh",
            minimum=0.0,
            maximum=1.0,
        ),
        track_low_thresh=_as_float(
            raw["track_low_thresh"],
            "tracker.track_low_thresh",
            minimum=0.0,
            maximum=1.0,
        ),
        new_track_thresh=_as_float(
            raw["new_track_thresh"],
            "tracker.new_track_thresh",
            minimum=0.0,
            maximum=1.0,
        ),
        match_thresh=_as_float(
            raw["match_thresh"], "tracker.match_thresh", minimum=0.0, maximum=1.0
        ),
        track_buffer=_as_int(raw["track_buffer"], "tracker.track_buffer", minimum=1),
        min_hits=_as_int(raw["min_hits"], "tracker.min_hits", minimum=1),
        lost_ttl_ms=_as_int(raw["lost_ttl_ms"], "tracker.lost_ttl_ms", minimum=0),
        instant_confirm_confidence=_as_float(
            raw["instant_confirm_confidence"],
            "tracker.instant_confirm_confidence",
            minimum=0.0,
            maximum=1.0,
        ),
    )


def _parse_zones(raw: Mapping[str, Any]) -> ZonesConfig:
    _check_keys(raw, ("require_match", "anchor", "cameras"), "zones")
    cameras_raw = _expect_mapping(raw["cameras"], "zones.cameras")
    cameras: dict[str, tuple[ZoneConfig, ...]] = {}
    for camera_id, zone_list in cameras_raw.items():
        camera_id = _as_str(camera_id, "zones.cameras key")
        if isinstance(zone_list, str) or not isinstance(zone_list, Sequence):
            raise ConfigError(f"zones.cameras.{camera_id} must be a list of zones")
        parsed: list[ZoneConfig] = []
        for index, zone_raw in enumerate(zone_list):
            where = f"zones.cameras.{camera_id}[{index}]"
            zone = _expect_mapping(zone_raw, where)
            _check_keys(zone, ("name", "points", "labels"), where)
            labels = _as_str_list(zone.get("labels", []), f"{where}.labels")
            unknown = sorted(set(labels) - KNOWN_LABELS)
            if unknown:
                raise ConfigError(
                    f"{where}.labels contains unknown label(s) {unknown}"
                )
            parsed.append(
                ZoneConfig(
                    name=_as_str(_require_key(zone, "name", where), f"{where}.name"),
                    points=_as_points(
                        _require_key(zone, "points", where), f"{where}.points"
                    ),
                    labels=labels,
                )
            )
        cameras[camera_id] = tuple(parsed)
    return ZonesConfig(
        require_match=_as_bool(raw["require_match"], "zones.require_match"),
        anchor=_as_str(raw["anchor"], "zones.anchor", choices=ZONE_ANCHORS),
        cameras=cameras,
    )


def _parse_plate(raw: Mapping[str, Any]) -> PlateConfig:
    _check_keys(raw, ("enabled", "label", "gate", "crop"), "plate")
    gate_raw = _expect_mapping(raw["gate"], "plate.gate")
    _check_keys(gate_raw, tuple(DEFAULT_CONFIG["plate"]["gate"]), "plate.gate")
    crop_raw = _expect_mapping(raw["crop"], "plate.crop")
    _check_keys(crop_raw, tuple(DEFAULT_CONFIG["plate"]["crop"]), "plate.crop")
    return PlateConfig(
        enabled=_as_bool(raw["enabled"], "plate.enabled"),
        label=_as_str(raw["label"], "plate.label", choices=tuple(PLATE_LABELS)),
        gate=PlateGateConfig(
            min_confidence=_as_float(
                gate_raw["min_confidence"],
                "plate.gate.min_confidence",
                minimum=0.0,
                maximum=1.0,
            ),
            min_pixel_width=_as_int(
                gate_raw["min_pixel_width"],
                "plate.gate.min_pixel_width",
                minimum=1,
            ),
            min_pixel_height=_as_int(
                gate_raw["min_pixel_height"],
                "plate.gate.min_pixel_height",
                minimum=1,
            ),
            min_sharpness=_as_float(
                gate_raw["min_sharpness"],
                "plate.gate.min_sharpness",
                minimum=0.0,
            ),
            min_track_hits=_as_int(
                gate_raw["min_track_hits"], "plate.gate.min_track_hits", minimum=1
            ),
            cooldown_ms=_as_int(
                gate_raw["cooldown_ms"], "plate.gate.cooldown_ms", minimum=0
            ),
            per_camera_per_minute=_as_int(
                gate_raw["per_camera_per_minute"],
                "plate.gate.per_camera_per_minute",
                minimum=1,
            ),
            dedupe_pending_per_track=_as_bool(
                gate_raw["dedupe_pending_per_track"],
                "plate.gate.dedupe_pending_per_track",
            ),
        ),
        crop=PlateCropConfig(
            padding_fraction=_as_float(
                crop_raw["padding_fraction"],
                "plate.crop.padding_fraction",
                minimum=0.0,
                maximum=0.5,
            ),
            upscale_min_width=_as_int(
                crop_raw["upscale_min_width"],
                "plate.crop.upscale_min_width",
                minimum=0,
            ),
            jpeg_quality=_as_int(
                crop_raw["jpeg_quality"],
                "plate.crop.jpeg_quality",
                minimum=1,
                maximum=100,
            ),
            save_crops=_as_bool(crop_raw["save_crops"], "plate.crop.save_crops"),
            ttl_hours=_as_float(
                crop_raw["ttl_hours"], "plate.crop.ttl_hours", minimum=0.0
            ),
        ),
    )


def _parse_ocr(raw: Mapping[str, Any]) -> OcrConfig:
    _check_keys(
        raw,
        (
            "enabled",
            "engine",
            "device",
            "languages",
            "timeout_ms",
            "max_attempts",
            "circuit_breaker_failures",
            "circuit_breaker_cooldown_s",
            "aggregate",
            "tesseract",
            "paddleocr",
        ),
        "ocr",
    )
    aggregate_raw = _expect_mapping(raw["aggregate"], "ocr.aggregate")
    _check_keys(aggregate_raw, tuple(DEFAULT_CONFIG["ocr"]["aggregate"]), "ocr.aggregate")
    tesseract_raw = _expect_mapping(raw["tesseract"], "ocr.tesseract")
    _check_keys(tesseract_raw, ("psm",), "ocr.tesseract")
    paddle_raw = _expect_mapping(raw["paddleocr"], "ocr.paddleocr")
    _check_keys(paddle_raw, ("use_angle_cls",), "ocr.paddleocr")
    return OcrConfig(
        enabled=_as_bool(raw["enabled"], "ocr.enabled"),
        engine=_as_str(raw["engine"], "ocr.engine", choices=OCR_ENGINES),
        device=_as_str(raw["device"], "ocr.device", choices=("cpu", "cuda")),
        languages=_as_str_list(raw["languages"], "ocr.languages"),
        timeout_ms=_as_int(raw["timeout_ms"], "ocr.timeout_ms", minimum=1),
        max_attempts=_as_int(raw["max_attempts"], "ocr.max_attempts", minimum=1),
        circuit_breaker_failures=_as_int(
            raw["circuit_breaker_failures"],
            "ocr.circuit_breaker_failures",
            minimum=1,
        ),
        circuit_breaker_cooldown_s=_as_float(
            raw["circuit_breaker_cooldown_s"],
            "ocr.circuit_breaker_cooldown_s",
            minimum=0.0,
        ),
        aggregate=OcrAggregateConfig(
            min_reads=_as_int(
                aggregate_raw["min_reads"], "ocr.aggregate.min_reads", minimum=1
            ),
            min_agreement=_as_float(
                aggregate_raw["min_agreement"],
                "ocr.aggregate.min_agreement",
                minimum=0.0,
                maximum=1.0,
            ),
            emit_confidence=_as_float(
                aggregate_raw["emit_confidence"],
                "ocr.aggregate.emit_confidence",
                minimum=0.0,
                maximum=1.0,
            ),
            flush_on_track_end=_as_bool(
                aggregate_raw["flush_on_track_end"],
                "ocr.aggregate.flush_on_track_end",
            ),
            window_ms=_as_int(
                aggregate_raw["window_ms"], "ocr.aggregate.window_ms", minimum=1
            ),
            dedupe_ms=_as_int(
                aggregate_raw["dedupe_ms"], "ocr.aggregate.dedupe_ms", minimum=0
            ),
        ),
        tesseract=OcrTesseractConfig(
            psm=_as_int(tesseract_raw["psm"], "ocr.tesseract.psm", minimum=0, maximum=13)
        ),
        paddleocr=OcrPaddleConfig(
            use_angle_cls=_as_bool(
                paddle_raw["use_angle_cls"], "ocr.paddleocr.use_angle_cls"
            )
        ),
    )


def _parse_events(raw: Mapping[str, Any]) -> EventsConfig:
    _check_keys(raw, tuple(DEFAULT_CONFIG["events"]), "events")
    sink = _as_str(raw["sink"], "events.sink", choices=EVENT_SINKS)
    webhook_url = _as_optional_str(raw["webhook_url"], "events.webhook_url")
    if sink == "adapter_webhook" and not webhook_url:
        raise ConfigError(
            "events.webhook_url must be set when events.sink is 'adapter_webhook'"
        )
    return EventsConfig(
        sink=sink,
        jsonl_path=_as_str(raw["jsonl_path"], "events.jsonl_path"),
        max_file_mb=_as_int(raw["max_file_mb"], "events.max_file_mb", minimum=1),
        keep_files=_as_int(raw["keep_files"], "events.keep_files", minimum=1),
        sqlite_path=_as_str(raw["sqlite_path"], "events.sqlite_path"),
        webhook_url=webhook_url,
        track_emit_interval_ms=_as_int(
            raw["track_emit_interval_ms"],
            "events.track_emit_interval_ms",
            minimum=0,
        ),
    )


def _parse_retention(raw: Mapping[str, Any]) -> RetentionConfig:
    _check_keys(raw, tuple(DEFAULT_CONFIG["retention"]), "retention")
    categories_raw = _expect_mapping(raw["categories"], "retention.categories")
    if not categories_raw:
        raise ConfigError("retention.categories must contain at least one category")
    categories: list[RetentionCategoryConfig] = []
    for name, category_raw in categories_raw.items():
        name = _as_str(name, "retention.categories key")
        where = f"retention.categories.{name}"
        category = _expect_mapping(category_raw, where)
        _check_keys(category, ("path", "max_gb", "ttl_hours", "keep"), where)
        categories.append(
            RetentionCategoryConfig(
                name=name,
                path=_as_str(
                    _require_key(category, "path", where), f"{where}.path"
                ),
                max_gb=_as_float(
                    _require_key(category, "max_gb", where), f"{where}.max_gb", minimum=0.0
                ),
                ttl_hours=_as_float(
                    _require_key(category, "ttl_hours", where),
                    f"{where}.ttl_hours",
                    minimum=0.0,
                ),
                keep=_as_bool(category.get("keep", False), f"{where}.keep"),
            )
        )
    min_free = _as_float(raw["min_free_gb"], "retention.min_free_gb", minimum=0.0)
    emergency = _as_float(
        raw["emergency_free_gb"], "retention.emergency_free_gb", minimum=0.0
    )
    if emergency > min_free:
        raise ConfigError(
            "retention.emergency_free_gb must be <= retention.min_free_gb "
            f"(got {emergency} > {min_free})"
        )
    return RetentionConfig(
        enabled=_as_bool(raw["enabled"], "retention.enabled"),
        sweep_interval_s=_as_float(
            raw["sweep_interval_s"], "retention.sweep_interval_s", minimum=1.0
        ),
        min_free_gb=min_free,
        emergency_free_gb=emergency,
        max_deletes_per_sweep=_as_int(
            raw["max_deletes_per_sweep"],
            "retention.max_deletes_per_sweep",
            minimum=1,
        ),
        keep_model_versions=_as_int(
            raw["keep_model_versions"], "retention.keep_model_versions", minimum=1
        ),
        categories=tuple(categories),
    )


def _parse_telemetry(raw: Mapping[str, Any]) -> TelemetryConfig:
    _check_keys(raw, tuple(DEFAULT_CONFIG["telemetry"]), "telemetry")
    warn = _as_int(raw["vram_warn_mb"], "telemetry.vram_warn_mb", minimum=256)
    hard = _as_int(raw["vram_hard_mb"], "telemetry.vram_hard_mb", minimum=256)
    if warn > hard:
        raise ConfigError(
            "telemetry.vram_warn_mb must be <= telemetry.vram_hard_mb "
            f"(got {warn} > {hard})"
        )
    return TelemetryConfig(
        log_interval_s=_as_float(
            raw["log_interval_s"], "telemetry.log_interval_s", minimum=0.1
        ),
        log_path=_as_str(raw["log_path"], "telemetry.log_path"),
        max_file_mb=_as_int(raw["max_file_mb"], "telemetry.max_file_mb", minimum=1),
        keep_files=_as_int(raw["keep_files"], "telemetry.keep_files", minimum=1),
        latency_p95_warn_ms=_as_float(
            raw["latency_p95_warn_ms"],
            "telemetry.latency_p95_warn_ms",
            minimum=1.0,
        ),
        vram_warn_mb=warn,
        vram_hard_mb=hard,
        sample_queue_depth=_as_bool(
            raw["sample_queue_depth"], "telemetry.sample_queue_depth"
        ),
    )


def _parse_training(raw: Mapping[str, Any]) -> TrainingConfig:
    _check_keys(raw, tuple(DEFAULT_CONFIG["training"]), "training")
    imgsz = _as_int(raw["imgsz"], "training.imgsz", minimum=32)
    if imgsz % 32 != 0:
        raise ConfigError("training.imgsz must be a multiple of 32")
    return TrainingConfig(
        gpu_lock_path=_as_str(raw["gpu_lock_path"], "training.gpu_lock_path"),
        base_model=_as_str(raw["base_model"], "training.base_model"),
        imgsz=imgsz,
        batch=_as_int(raw["batch"], "training.batch", minimum=1),
        epochs=_as_int(raw["epochs"], "training.epochs", minimum=1),
        patience=_as_int(raw["patience"], "training.patience", minimum=0),
        workers=_as_int(raw["workers"], "training.workers", minimum=0),
        amp=_as_bool(raw["amp"], "training.amp"),
        keep_runs=_as_int(raw["keep_runs"], "training.keep_runs", minimum=1),
    )


def _parse_dataset(raw: Mapping[str, Any]) -> DatasetConfig:
    _check_keys(raw, tuple(DEFAULT_CONFIG["dataset"]), "dataset")
    class_names = _as_str_list(raw["class_names"], "dataset.class_names")
    if not class_names:
        raise ConfigError("dataset.class_names must not be empty")
    if len(set(class_names)) != len(class_names):
        raise ConfigError("dataset.class_names must not contain duplicates")
    return DatasetConfig(
        sample_fps=_as_float(raw["sample_fps"], "dataset.sample_fps", minimum=0.1),
        max_frames_per_camera_per_day=_as_int(
            raw["max_frames_per_camera_per_day"],
            "dataset.max_frames_per_camera_per_day",
            minimum=0,
        ),
        split_ratios=_as_ratio_triplet(
            raw["split_ratios"], "dataset.split_ratios"
        ),
        split_seed=_as_int(raw["split_seed"], "dataset.split_seed", minimum=0),
        class_names=class_names,
    )


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], Mapping)
            and isinstance(value, Mapping)
        ):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def parse_config(
    data: Mapping[str, Any] | None, *, source_path: str | None = None
) -> VisionConfig:
    """Validate a config mapping and return an immutable config object.

    Missing sections fall back to :data:`DEFAULT_CONFIG`. Unknown keys are
    rejected to catch typos early.
    """

    if data is None:
        data = {}
    if not isinstance(data, Mapping):
        raise ConfigError(
            f"config root must be a mapping, got {type(data).__name__}"
        )
    _check_keys(data, tuple(DEFAULT_CONFIG), "config")
    merged = _deep_merge(DEFAULT_CONFIG, data)
    version = _as_int(merged["version"], "version", minimum=1)
    if version != 1:
        raise ConfigError(f"version must be 1, got {version}")

    return VisionConfig(
        version=version,
        paths=_parse_paths(_expect_mapping(merged["paths"], "paths")),
        runtime=_parse_runtime(_expect_mapping(merged["runtime"], "runtime")),
        cameras=_parse_cameras(_expect_mapping(merged["cameras"], "cameras")),
        queues=_parse_queues(_expect_mapping(merged["queues"], "queues")),
        gpu=_parse_gpu(_expect_mapping(merged["gpu"], "gpu")),
        detector=_parse_detector(_expect_mapping(merged["detector"], "detector")),
        plate_detector=_parse_plate_detector(
            _expect_mapping(merged["plate_detector"], "plate_detector")
        ),
        tracker=_parse_tracker(_expect_mapping(merged["tracker"], "tracker")),
        zones=_parse_zones(_expect_mapping(merged["zones"], "zones")),
        plate=_parse_plate(_expect_mapping(merged["plate"], "plate")),
        ocr=_parse_ocr(_expect_mapping(merged["ocr"], "ocr")),
        events=_parse_events(_expect_mapping(merged["events"], "events")),
        retention=_parse_retention(
            _expect_mapping(merged["retention"], "retention")
        ),
        telemetry=_parse_telemetry(
            _expect_mapping(merged["telemetry"], "telemetry")
        ),
        training=_parse_training(_expect_mapping(merged["training"], "training")),
        dataset=_parse_dataset(_expect_mapping(merged["dataset"], "dataset")),
        source_path=source_path,
        raw=copy.deepcopy(merged),
    )


def load_config(path: str | Path) -> VisionConfig:
    """Load YAML or JSON from ``path`` and validate it.

    Relative paths inside the config are left untouched; the runtime resolves
    them against the repository root. YAML requires PyYAML; JSON works with the
    standard library.
    """

    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"config file not found: {config_path}")
    if not config_path.is_file():
        raise ConfigError(f"config path is not a file: {config_path}")

    text = config_path.read_text(encoding="utf-8")
    suffix = config_path.suffix.lower()
    if suffix == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ConfigError(
                f"invalid JSON in {config_path}: line {exc.lineno}, column {exc.colno}: "
                f"{exc.msg}"
            ) from exc
    else:
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ConfigError(
                "PyYAML is required to load YAML config; install requirements/vision.txt "
                "or provide a .json config"
            ) from exc
        try:
            data = yaml.safe_load(text)
        except Exception as exc:
            raise ConfigError(f"invalid YAML in {config_path}: {exc}") from exc

    if data is None:
        data = {}
    if not isinstance(data, Mapping):
        raise ConfigError(
            f"config root in {config_path} must be a mapping, got {type(data).__name__}"
        )
    return parse_config(data, source_path=str(config_path))
