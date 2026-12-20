"""Detector wrapper (TensorRT/ONNX) for person and vehicle detection.

Stage 2 implementation.

Design:

- One :class:`Detector` instance is owned by the single GPU inference worker;
  no other module calls the backend directly.
- Heavy dependencies (``ultralytics``, ``torch``, ``numpy``) are imported lazily
  inside :class:`UltralyticsBackend`; importing this module is stdlib-only so
  unit tests and ``--dry-run`` work without a GPU.
- :class:`FakeDetectorBackend` provides deterministic behavior for tests.
- :class:`VramGuard` implements the degradation ladder (reduce batch, then
  single-frame) using dedicated-VRAM samples from ``telemetry.py``. It never
  intentionally allows shared-memory spillover.
- The plate detector branch is loaded in Stage 3 together with the plate gate;
  ``plate_detector`` config is validated now but not run here.
- No training and no network access happen at runtime.

See ``docs/vision-pipeline/04-detection-tracking.md`` and
``docs/vision-pipeline/03-runtime-queues-and-gpu.md``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Protocol

from .config import DetectorConfig, GpuConfig
from .contracts import FramePacket, KNOWN_LABELS
from .telemetry import VramSample

__all__ = [
    "DegradationLevel",
    "Detector",
    "DetectorBackend",
    "DetectorError",
    "FakeDetectorBackend",
    "ModelNotFoundError",
    "RawDetection",
    "UltralyticsBackend",
    "VramGuard",
    "resolve_model_path",
]


class DetectorError(RuntimeError):
    """Raised when a detector cannot be loaded or fails during inference."""


class ModelNotFoundError(DetectorError):
    """Raised when neither the primary nor the fallback model file exists."""


def _normalized_box(
    x: Any, y: Any, w: Any, h: Any
) -> tuple[float, float, float, float]:
    values: list[float] = []
    for name, value in (("x", x), ("y", y), ("w", w), ("h", h)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name} must be finite")
        values.append(number)
    xf = min(1.0, max(0.0, values[0]))
    yf = min(1.0, max(0.0, values[1]))
    wf = max(0.0, values[2])
    hf = max(0.0, values[3])
    wf = min(wf, 1.0 - xf)
    hf = min(hf, 1.0 - yf)
    if wf <= 0.0 or hf <= 0.0:
        raise ValueError("box is empty after clamping to the frame")
    return xf, yf, wf, hf


@dataclass(frozen=True, slots=True)
class RawDetection:
    """One untracked detection from a detector backend.

    Internal to the vision pipeline (not part of ``contracts.py``). Boxes are
    normalized xywh in ``[0, 1]``; labels are lower-case detector class names.
    """

    label: str
    confidence: float
    x: float
    y: float
    w: float
    h: float
    class_id: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("label must be a non-empty string")
        object.__setattr__(self, "label", self.label.strip().lower())
        if isinstance(self.confidence, bool) or not isinstance(
            self.confidence, (int, float)
        ):
            raise ValueError("confidence must be a number")
        confidence = float(self.confidence)
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be within [0, 1]")
        object.__setattr__(self, "confidence", confidence)
        x, y, w, h = _normalized_box(self.x, self.y, self.w, self.h)
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "w", w)
        object.__setattr__(self, "h", h)
        if self.class_id is not None:
            if isinstance(self.class_id, bool) or not isinstance(self.class_id, int):
                raise ValueError("class_id must be an int or None")
            if self.class_id < 0:
                raise ValueError("class_id must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": self.confidence,
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "class_id": self.class_id,
        }


def resolve_model_path(
    primary: str | None,
    fallback: str | None,
    root: str | Path,
    *,
    label: str = "model",
) -> Path:
    """Resolve the primary model path or its ONNX fallback under ``root``.

    The TensorRT engine is preferred. If it does not exist and a fallback is
    configured and exists, the fallback is returned. Relative paths are
    resolved against ``root``. Raises :class:`ModelNotFoundError` listing the
    searched paths (never credentials, because model paths are local).
    """

    base = Path(root)
    candidates: list[Path] = []
    for raw in (primary, fallback):
        if raw is None:
            continue
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = base / candidate
        candidates.append(candidate)
    if not candidates:
        raise ModelNotFoundError(f"{label}: no engine or fallback path configured")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    searched = ", ".join(str(path) for path in candidates)
    raise ModelNotFoundError(f"{label} not found; searched: {searched}")


class DetectorBackend(Protocol):
    """Minimal backend contract implemented by real and fake backends."""

    name: str

    def load(
        self,
        model_path: str,
        *,
        input_size: int,
        confidence: float,
        nms_iou: float,
        classes: tuple[str, ...],
        max_detections: int,
        use_fp16: bool,
        device: int,
    ) -> None:
        ...

    def warmup(self, input_size: int) -> None:
        ...

    def infer(
        self,
        images: Sequence[Any],
        *,
        input_size: int,
        confidence: float,
        nms_iou: float,
        max_detections: int,
    ) -> list[list[RawDetection]]:
        ...

    def describe(self) -> dict[str, Any]:
        ...

    def close(self) -> None:
        ...


class FakeDetectorBackend:
    """Deterministic backend for unit tests and dry runs.

    ``results`` may be:

    - ``None``: every frame returns no detections;
    - a callable ``(images) -> list[list[RawDetection]]``;
    - an iterable of per-call plans, where each plan is either a callable as
      above or a sequence of per-frame detection lists. Once the iterable is
      exhausted, frames return no detections.

    ``fail_load`` / ``fail_infer`` simulate backend failures.
    """

    name = "fake"

    def __init__(
        self,
        results: Any = None,
        *,
        fail_load: bool = False,
        fail_infer: bool = False,
        name: str = "fake",
    ) -> None:
        self.name = name
        self._results = results
        self._plans: Any = None
        self._fail_load = fail_load
        self._fail_infer = fail_infer
        self.load_calls = 0
        self.warmup_calls = 0
        self.infer_calls = 0
        self.closed = False
        self.last_batch_size = 0
        self.loaded_path: str | None = None
        self.load_kwargs: dict[str, Any] = {}

    def load(
        self,
        model_path: str,
        *,
        input_size: int,
        confidence: float,
        nms_iou: float,
        classes: tuple[str, ...],
        max_detections: int,
        use_fp16: bool,
        device: int,
    ) -> None:
        self.load_calls += 1
        self.load_kwargs = {
            "input_size": input_size,
            "confidence": confidence,
            "nms_iou": nms_iou,
            "classes": classes,
            "max_detections": max_detections,
            "use_fp16": use_fp16,
            "device": device,
        }
        if self._fail_load:
            raise RuntimeError("simulated detector load failure")
        self.loaded_path = model_path

    def warmup(self, input_size: int) -> None:
        self.warmup_calls += 1
        if self._fail_load:
            raise RuntimeError("simulated detector warmup failure")

    def infer(
        self,
        images: Sequence[Any],
        *,
        input_size: int,
        confidence: float,
        nms_iou: float,
        max_detections: int,
    ) -> list[list[RawDetection]]:
        self.infer_calls += 1
        self.last_batch_size = len(images)
        if self._fail_infer:
            raise RuntimeError("simulated detector inference failure")
        if self._results is None:
            return [[] for _ in images]
        if callable(self._results):
            planned = self._results(list(images))
            return _coerce_plan(planned, len(images))
        if self._plans is None:
            self._plans = iter(self._results)
        try:
            planned = next(self._plans)
        except StopIteration:
            return [[] for _ in images]
        if callable(planned):
            planned = planned(list(images))
        return _coerce_plan(planned, len(images))

    def describe(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "loaded_path": self.loaded_path,
            "load_calls": self.load_calls,
            "warmup_calls": self.warmup_calls,
            "infer_calls": self.infer_calls,
        }

    def close(self) -> None:
        self.closed = True


def _coerce_plan(plan: Any, frame_count: int) -> list[list[RawDetection]]:
    if plan is None:
        return [[] for _ in range(frame_count)]
    result = [list(item) for item in plan]
    if len(result) != frame_count:
        raise DetectorError(
            "detector backend returned a mismatched number of frames: "
            f"got {len(result)}, expected {frame_count}"
        )
    return result


def _tensor_to_list(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


class UltralyticsBackend:
    """Lazy real backend using Ultralytics YOLO for TensorRT engines / ONNX.

    ``ultralytics`` (AGPL-3.0), ``torch`` and ``numpy`` are imported only when
    :meth:`load` runs. Nothing here is exercised by the stdlib test suite; see
    ``docs/vision-pipeline/04-detection-tracking.md`` for the licensing note
    (D-003) and evaluate ONNX Runtime as a license-safe alternative before
    redistribution.
    """

    name = "ultralytics"

    def __init__(self) -> None:
        self._model: Any = None
        self._names: Mapping[int, str] | Sequence[str] = {}
        self._device = 0
        self._use_fp16 = False
        self._model_path: str | None = None

    def load(
        self,
        model_path: str,
        *,
        input_size: int,
        confidence: float,
        nms_iou: float,
        classes: tuple[str, ...],
        max_detections: int,
        use_fp16: bool,
        device: int,
    ) -> None:
        try:
            from ultralytics import YOLO  # type: ignore[import-not-found]
        except Exception as exc:  # pragma: no cover - optional dependency
            raise DetectorError(
                "ultralytics is not installed; install requirements/vision.txt "
                "or run with a fake detector for tests"
            ) from exc
        try:
            self._model = YOLO(model_path, task="detect")
        except Exception as exc:  # pragma: no cover - depends on model/GPU
            raise DetectorError(
                f"failed to load YOLO model {model_path!r}: {type(exc).__name__}"
            ) from exc
        self._device = device
        self._use_fp16 = use_fp16
        self._model_path = model_path
        self._names = getattr(self._model, "names", {}) or {}

    def warmup(self, input_size: int) -> None:
        if self._model is None:
            raise DetectorError("backend is not loaded")
        try:  # pragma: no cover - requires numpy + GPU/runtime
            import numpy as np  # type: ignore[import-not-found]

            dummy = np.zeros((input_size, input_size, 3), dtype=np.uint8)
            self._model.predict(
                dummy,
                imgsz=input_size,
                conf=0.05,
                verbose=False,
                device=self._device,
            )
        except Exception as exc:  # pragma: no cover
            raise DetectorError(
                f"detector warm-up failed: {type(exc).__name__}"
            ) from exc

    def infer(
        self,
        images: Sequence[Any],
        *,
        input_size: int,
        confidence: float,
        nms_iou: float,
        max_detections: int,
    ) -> list[list[RawDetection]]:
        if self._model is None:
            raise DetectorError("backend is not loaded")
        if not images:
            return []
        try:  # pragma: no cover - requires ultralytics + GPU/runtime
            raw_results = self._model.predict(
                list(images),
                imgsz=input_size,
                conf=confidence,
                iou=nms_iou,
                max_det=max_detections,
                device=self._device,
                half=self._use_fp16,
                verbose=False,
            )
        except Exception as exc:
            raise DetectorError(
                f"detector inference failed: {type(exc).__name__}"
            ) from exc

        output: list[list[RawDetection]] = []
        for frame, result in zip(images, list(raw_results)):
            output.append(self._convert_result(frame, result))
        if len(output) != len(images):
            raise DetectorError(
                "detector returned a mismatched number of frames: "
                f"got {len(output)}, expected {len(images)}"
            )
        return output

    def _convert_result(self, frame: Any, result: Any) -> list[RawDetection]:  # pragma: no cover
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []
        shape = getattr(frame, "shape", None)
        if shape is None or len(shape) < 2:
            shape = getattr(result, "orig_shape", None)
        if shape is None or len(shape) < 2:
            raise DetectorError("cannot determine frame dimensions for normalization")
        height, width = int(shape[0]), int(shape[1])
        if width <= 0 or height <= 0:
            raise DetectorError("invalid frame dimensions for normalization")

        xyxy = _tensor_to_list(getattr(boxes, "xyxy", None)) or []
        confs = _tensor_to_list(getattr(boxes, "conf", None)) or []
        clss = _tensor_to_list(getattr(boxes, "cls", None)) or []
        detections: list[RawDetection] = []
        for coords, conf, class_id in zip(xyxy, confs, clss):
            try:
                x1, y1, x2, y2 = (float(value) for value in coords)
                x = min(1.0, max(0.0, x1 / width))
                y = min(1.0, max(0.0, y1 / height))
                w = min(1.0 - x, max(0.0, (x2 - x1) / width))
                h = min(1.0 - y, max(0.0, (y2 - y1) / height))
                if w <= 0.0 or h <= 0.0:
                    continue
                cid = int(class_id)
                label = self._label_for(cid)
                detections.append(
                    RawDetection(
                        label=label,
                        confidence=float(conf),
                        x=x,
                        y=y,
                        w=w,
                        h=h,
                        class_id=cid,
                    )
                )
            except (TypeError, ValueError):
                continue
        return detections

    def _label_for(self, class_id: int) -> str:
        names = self._names
        try:
            if isinstance(names, Mapping):
                value = names.get(class_id, names.get(str(class_id)))
            else:
                value = names[class_id]  # type: ignore[index]
        except (IndexError, KeyError, TypeError):
            value = None
        if value is None:
            return f"class_{class_id}"
        return str(value).strip().lower()

    def describe(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "model_path": self._model_path,
            "loaded": self._model is not None,
            "device": self._device,
            "fp16": self._use_fp16,
        }

    def close(self) -> None:
        self._model = None


class Detector:
    """Validated detector facade with filtering, warm-up, and describe()."""

    def __init__(
        self,
        config: DetectorConfig,
        *,
        root: str | Path = ".",
        backend: DetectorBackend | None = None,
        gpu_config: GpuConfig | None = None,
        model_path: str | Path | None = None,
    ) -> None:
        self._config = config
        self._root = Path(root)
        self._backend: DetectorBackend = (
            backend if backend is not None else UltralyticsBackend()
        )
        self._gpu = gpu_config
        self._model_path_override = (
            str(model_path) if model_path is not None else None
        )
        self._allowed = frozenset(config.classes) & KNOWN_LABELS
        self._state = "unloaded"
        self._model_path: Path | None = None
        self._last_error: str | None = None
        self._warmed_up = False

    @property
    def backend(self) -> DetectorBackend:
        return self._backend

    @property
    def state(self) -> str:
        return self._state

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def warmed_up(self) -> bool:
        return self._warmed_up

    @property
    def ready(self) -> bool:
        return self._state == "ready" and self._warmed_up

    @property
    def config(self) -> DetectorConfig:
        return self._config

    @property
    def allowed_classes(self) -> frozenset[str]:
        return self._allowed

    def load(self) -> "Detector":
        """Resolve and load the model. Raises :class:`DetectorError` on failure."""

        try:
            if self._model_path_override is not None:
                candidate = Path(self._model_path_override)
                if not candidate.is_absolute():
                    candidate = self._root / candidate
                if not candidate.is_file():
                    raise ModelNotFoundError(
                        f"detector model not found: {candidate}"
                    )
                path = candidate
            else:
                path = resolve_model_path(
                    self._config.engine_path,
                    self._config.fallback_onnx_path,
                    self._root,
                    label="detector model",
                )
            gpu_device = self._gpu.device if self._gpu is not None else 0
            use_fp16 = self._gpu.enable_fp16 if self._gpu is not None else True
            self._backend.load(
                str(path),
                input_size=self._config.input_size,
                confidence=self._config.confidence,
                nms_iou=self._config.nms_iou,
                classes=tuple(sorted(self._allowed)),
                max_detections=self._config.max_detections,
                use_fp16=use_fp16,
                device=gpu_device,
            )
        except Exception as exc:
            self._state = "degraded"
            self._last_error = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, DetectorError):
                raise
            raise DetectorError(
                f"detector load failed: {type(exc).__name__}: {exc}"
            ) from exc
        self._model_path = path
        self._warmed_up = False
        self._last_error = None
        self._state = "ready"
        return self

    def warmup(self) -> "Detector":
        """Run one warm-up inference. Requires a successful :meth:`load`."""

        if self._state != "ready":
            raise DetectorError("detector must be loaded before warm-up")
        try:
            self._backend.warmup(self._config.input_size)
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            raise DetectorError(
                f"detector warm-up failed: {type(exc).__name__}: {exc}"
            ) from exc
        self._warmed_up = True
        return self

    def ensure_ready(self) -> "Detector":
        if self._state != "ready":
            self.load()
        if not self._warmed_up:
            self.warmup()
        return self

    def detect_batch(
        self, frames: Sequence[FramePacket]
    ) -> list[list[RawDetection]]:
        """Run batched inference and post-filter detections per frame."""

        if not self.ready:
            raise DetectorError(
                "detector is not ready; call load() and warmup() first "
                f"(state={self._state!r}, warmed_up={self._warmed_up})"
            )
        frame_list = list(frames)
        if not frame_list:
            return []
        images = [frame.image for frame in frame_list]
        try:
            raw_batches = self._backend.infer(
                images,
                input_size=self._config.input_size,
                confidence=self._config.confidence,
                nms_iou=self._config.nms_iou,
                max_detections=self._config.max_detections,
            )
        except DetectorError:
            raise
        except Exception as exc:
            raise DetectorError(
                f"detector inference failed: {type(exc).__name__}: {exc}"
            ) from exc
        batches = list(raw_batches)
        if len(batches) != len(frame_list):
            raise DetectorError(
                "detector returned a mismatched number of frames: "
                f"got {len(batches)}, expected {len(frame_list)}"
            )
        return [self._filter_batch(items) for items in batches]

    def _filter_batch(self, items: Iterable[RawDetection]) -> list[RawDetection]:
        kept: list[RawDetection] = []
        for item in items:
            if not isinstance(item, RawDetection):
                raise DetectorError(
                    f"detector backend returned {type(item).__name__}, "
                    "expected RawDetection"
                )
            if item.confidence < self._config.confidence:
                continue
            if item.label not in self._allowed:
                continue
            kept.append(item)
        kept.sort(key=lambda d: (-d.confidence, d.label, d.x, d.y, d.w, d.h))
        return kept[: self._config.max_detections]

    def describe(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "backend": self.backend.describe(),
            "engine_path": self._config.engine_path,
            "fallback_onnx_path": self._config.fallback_onnx_path,
            "model_path": str(self._model_path) if self._model_path else None,
            "input_size": self._config.input_size,
            "confidence": self._config.confidence,
            "nms_iou": self._config.nms_iou,
            "max_detections": self._config.max_detections,
            "classes": sorted(self._allowed),
            "state": self._state,
            "warmed_up": self._warmed_up,
            "last_error": self._last_error,
        }
        if self._gpu is not None:
            info["device"] = self._gpu.device
            info["fp16"] = self._gpu.enable_fp16
        return info

    def close(self) -> None:
        try:
            self._backend.close()
        finally:
            self._warmed_up = False
            if self._state != "degraded":
                self._state = "closed"


class DegradationLevel(IntEnum):
    """VRAM ladder: normal -> reduce batch -> single frame."""

    NORMAL = 0
    WARN = 1
    HARD = 2


class VramGuard:
    """Dedicated-VRAM guard that degrades batch size before the hard limit.

    ``observe`` classifies the latest sample against the configured warn/hard
    thresholds. Upward transitions apply immediately; downward transitions
    require ``recover_samples`` consecutive lower samples to avoid flapping.
    Batch sizes are never raised above ``max_batch_size`` and never go below 1.
    """

    def __init__(
        self,
        *,
        budget_mb: float,
        warn_mb: float,
        hard_mb: float,
        max_batch_size: int,
        recover_samples: int = 2,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")
        if recover_samples < 1:
            raise ValueError("recover_samples must be >= 1")
        if not (budget_mb <= warn_mb <= hard_mb):
            raise ValueError("VRAM thresholds must satisfy budget <= warn <= hard")
        self._budget_mb = float(budget_mb)
        self._warn_mb = float(warn_mb)
        self._hard_mb = float(hard_mb)
        self._max_batch_size = int(max_batch_size)
        self._recover_samples = int(recover_samples)
        self._level = DegradationLevel.NORMAL
        self._recover_count = 0
        self._used_mb: float | None = None
        self._total_mb: float | None = None
        self._alerts = 0
        self._recoveries = 0

    @classmethod
    def from_gpu_config(cls, gpu: GpuConfig) -> "VramGuard":
        return cls(
            budget_mb=gpu.vram_budget_mb,
            warn_mb=gpu.vram_warn_mb,
            hard_mb=gpu.vram_hard_mb,
            max_batch_size=gpu.batch_size,
        )

    @property
    def level(self) -> DegradationLevel:
        return self._level

    @property
    def degraded(self) -> bool:
        return self._level != DegradationLevel.NORMAL

    @property
    def used_mb(self) -> float | None:
        return self._used_mb

    @property
    def total_mb(self) -> float | None:
        return self._total_mb

    @property
    def alerts(self) -> int:
        return self._alerts

    @property
    def recoveries(self) -> int:
        return self._recoveries

    def observe(self, sample: VramSample | None) -> DegradationLevel:
        if sample is None:
            return self._level
        self._used_mb = float(sample.used_mb)
        self._total_mb = float(sample.total_mb)
        if self._used_mb >= self._hard_mb:
            target = DegradationLevel.HARD
        elif self._used_mb >= self._warn_mb:
            target = DegradationLevel.WARN
        else:
            target = DegradationLevel.NORMAL
        if target > self._level:
            self._level = target
            self._recover_count = 0
            self._alerts += 1
        elif target < self._level:
            self._recover_count += 1
            if self._recover_count >= self._recover_samples:
                self._level = target
                self._recover_count = 0
                self._recoveries += 1
        else:
            self._recover_count = 0
        return self._level

    def effective_batch_size(self, requested: int | None = None) -> int:
        requested_value = (
            self._max_batch_size if requested is None else int(requested)
        )
        capped = min(max(1, requested_value), self._max_batch_size)
        if self._level == DegradationLevel.HARD:
            return 1
        if self._level == DegradationLevel.WARN:
            return max(1, capped // 2)
        return capped

    def snapshot(self) -> dict[str, Any]:
        return {
            "level": int(self._level),
            "name": self._level.name.lower(),
            "degraded": self.degraded,
            "used_mb": self._used_mb,
            "total_mb": self._total_mb,
            "budget_mb": self._budget_mb,
            "warn_mb": self._warn_mb,
            "hard_mb": self._hard_mb,
            "batch_size": self.effective_batch_size(),
            "max_batch_size": self._max_batch_size,
            "alerts": self._alerts,
            "recoveries": self._recoveries,
        }
