"""Per-camera pipelines and the single-worker inference loop — Stage 2.

:class:`CameraPipeline`
    Owns one camera's latest-frame-wins queue, its ByteTrack tracker, its zone
    matcher, and the per-track event throttle. ``process`` runs after the GPU
    worker has produced detections for a frame: it updates the tracker, filters
    by zones, and submits ``tracked_detection`` events.

:class:`VisionPipeline`
    Owns the single inference loop over all registered cameras. ``step()`` is a
    deterministic single iteration (used by tests and by ``run_forever``):

    1. Optionally sample dedicated-VRAM usage and update the :class:`VramGuard`
       no more often than ``gpu.guard_interval_s``.
    2. Take the newest frame from each camera whose ``detection_fps`` cadence is
       due. Frames from cameras that are not due stay in their latest-frame
       queue (bounded; stale frames are dropped by the queue, never buffered
       here).
    3. Run the detector over the selected frames in chunks of the guard's
       effective batch size (normal: ``gpu.batch_size``; VRAM warning: half;
       hard limit: 1).
    4. Feed detections through each camera pipeline and update metrics.

Event throttling (``events.track_emit_interval_ms``): a track is emitted
immediately on first sight, on every lost/recovered transition, and otherwise
at most once per interval. ``0`` emits every frame. Emit state is pruned when
the tracker reports removed track ids.

Only the vision worker's thread calls :meth:`VisionPipeline.step`; capture
threads interact only through each camera's thread-safe latest-frame queue.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .config import VisionConfig
from .contracts import FramePacket, FrameSource, TrackedDetection
from .detector import Detector, RawDetection, VramGuard
from .events import EventDispatcher, tracked_detection_event
from .queues import LatestFrameQueue, PutStatus
from .telemetry import MetricsRegistry, VramProvider
from .tracker import ByteTrackTracker, create_tracker
from .zones import ZoneMatcher

__all__ = [
    "CameraPipeline",
    "PipelineError",
    "PipelineStepResult",
    "VisionPipeline",
]


class PipelineError(RuntimeError):
    """Raised for invalid pipeline/camera operations."""


@dataclass(slots=True)
class PipelineStepResult:
    """Summary of one :meth:`VisionPipeline.step` call."""

    frames_processed: int = 0
    cameras: dict[str, list[TrackedDetection]] = field(default_factory=dict)
    batch_size: int = 0
    inference_latency_ms: float | None = None


class CameraPipeline:
    """Per-camera queue + tracker + zone gate + event emission."""

    def __init__(
        self,
        camera_id: str,
        config: VisionConfig,
        *,
        dispatcher: EventDispatcher | None = None,
        metrics: MetricsRegistry | None = None,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        if not isinstance(camera_id, str) or not camera_id.strip():
            raise PipelineError("camera_id must be a non-empty string")
        if not isinstance(config, VisionConfig):
            raise PipelineError("config must be a VisionConfig")
        settings = config.camera_settings(camera_id)
        self._camera_id = camera_id
        self._config = config
        self._settings: Mapping[str, Any] = settings
        self._queue: LatestFrameQueue[FramePacket] = LatestFrameQueue(
            config.queues.frame_maxsize, name=f"frames:{camera_id}"
        )
        self._tracker: ByteTrackTracker = create_tracker(config.tracker)
        self._matcher = ZoneMatcher.from_config(
            config.zones,
            camera_id,
            zones_required=bool(settings["zones_required"]),
        )
        self._dispatcher = dispatcher
        self._metrics = metrics
        self._wall_clock = wall_clock
        self._emit_interval_ms = int(config.events.track_emit_interval_ms)
        self._emit_state: dict[int, tuple[float, bool]] = {}
        self._frames = 0
        self._tracked_out = 0
        self._events_submitted = 0
        self._events_dropped = 0
        self._zone_filtered = 0
        self._last_wall = 0.0

    # -- properties ---------------------------------------------------------

    @property
    def camera_id(self) -> str:
        return self._camera_id

    @property
    def queue(self) -> LatestFrameQueue[FramePacket]:
        return self._queue

    @property
    def tracker(self) -> ByteTrackTracker:
        return self._tracker

    @property
    def matcher(self) -> ZoneMatcher:
        return self._matcher

    @property
    def detection_fps(self) -> float:
        return float(self._settings["detection_fps"])

    @property
    def preferred_source(self) -> FrameSource:
        return FrameSource(str(self._settings["source"]))

    @property
    def plate_enabled(self) -> bool:
        return bool(self._settings["plate_enabled"])

    @property
    def min_interval_s(self) -> float:
        fps = self.detection_fps
        return 1.0 / fps if fps > 0.0 else 0.0

    @property
    def frames_processed(self) -> int:
        return self._frames

    @property
    def events_submitted(self) -> int:
        return self._events_submitted

    @property
    def events_dropped(self) -> int:
        return self._events_dropped

    @property
    def zone_filtered(self) -> int:
        return self._zone_filtered

    @property
    def emit_state_size(self) -> int:
        return len(self._emit_state)

    # -- frame enqueue ------------------------------------------------------

    def enqueue(self, packet: FramePacket) -> PutStatus:
        if not isinstance(packet, FramePacket):
            raise PipelineError("packet must be a FramePacket")
        if packet.camera_id != self._camera_id:
            raise PipelineError(
                f"frame for camera {packet.camera_id!r} sent to "
                f"{self._camera_id!r} pipeline"
            )
        return self._queue.put(packet)

    # -- processing ---------------------------------------------------------

    def _should_emit(self, tracked: TrackedDetection, now_monotonic: float) -> bool:
        previous = self._emit_state.get(tracked.track_id)
        if previous is None:
            return True
        last_monotonic, last_lost = previous
        if tracked.lost != last_lost:
            return True
        if self._emit_interval_ms <= 0:
            return True
        elapsed_ms = max(0.0, (now_monotonic - last_monotonic) * 1000.0)
        return elapsed_ms >= float(self._emit_interval_ms)

    def _submit(self, tracked: TrackedDetection, now_monotonic: float) -> None:
        if self._dispatcher is None:
            return
        emitted_at = max(0.0, float(self._wall_clock()))
        event = tracked_detection_event(tracked, emitted_at_wall=emitted_at)
        status = self._dispatcher.submit(event)
        self._emit_state[tracked.track_id] = (now_monotonic, tracked.lost)
        if status is PutStatus.CLOSED:
            self._events_dropped += 1
            return
        self._events_submitted += 1
        if status in (PutStatus.REPLACED, PutStatus.DROPPED):
            # An older queued event was evicted by the bounded dispatcher.
            self._events_dropped += 1

    def process(
        self, detections: Sequence[RawDetection], frame: FramePacket
    ) -> list[TrackedDetection]:
        """Update the tracker for one frame and return zone-filtered tracks."""

        if not isinstance(frame, FramePacket):
            raise PipelineError("frame must be a FramePacket")
        if frame.camera_id != self._camera_id:
            raise PipelineError(
                f"frame for camera {frame.camera_id!r} sent to "
                f"{self._camera_id!r} pipeline"
            )
        raw = list(detections)
        tracked_all = self._tracker.update(
            raw,
            camera_id=self._camera_id,
            frame_seq=frame.frame_seq,
            captured_at_monotonic=frame.captured_at_monotonic,
            captured_at_wall=frame.captured_at_wall,
            clip_id=frame.clip_id,
        )
        now_monotonic = frame.captured_at_monotonic

        for removed_id in self._tracker.last_removed_ids:
            self._emit_state.pop(removed_id, None)

        kept: list[TrackedDetection] = []
        for tracked in tracked_all:
            allowed, zone_hits = self._matcher.allows(
                tracked.label, tracked.x, tracked.y, tracked.w, tracked.h
            )
            if not allowed:
                self._zone_filtered += 1
                continue
            enriched = TrackedDetection(
                camera_id=tracked.camera_id,
                track_id=tracked.track_id,
                frame_seq=tracked.frame_seq,
                captured_at_monotonic=tracked.captured_at_monotonic,
                captured_at_wall=tracked.captured_at_wall,
                label=tracked.label,
                x=tracked.x,
                y=tracked.y,
                w=tracked.w,
                h=tracked.h,
                confidence=tracked.confidence,
                hits=tracked.hits,
                lost=tracked.lost,
                kind=tracked.kind,
                zone_hits=zone_hits,
                clip_id=tracked.clip_id,
            )
            kept.append(enriched)
            if self._should_emit(enriched, now_monotonic):
                self._submit(enriched, now_monotonic)

        self._frames += 1
        self._tracked_out += len(kept)
        self._last_wall = float(frame.captured_at_wall)
        if self._metrics is not None:
            self._metrics.set_gauge(
                "tracks_active",
                float(self._tracker.tracks_count),
                labels={"camera_id": self._camera_id},
            )
            self._metrics.set_gauge(
                "queue_depth",
                float(self._queue.depth),
                labels={"camera_id": self._camera_id},
            )
        return kept

    def snapshot(self) -> dict[str, Any]:
        return {
            "camera_id": self._camera_id,
            "frames_processed": self._frames,
            "tracked_out": self._tracked_out,
            "events_submitted": self._events_submitted,
            "events_dropped": self._events_dropped,
            "zone_filtered": self._zone_filtered,
            "detection_fps": self.detection_fps,
            "preferred_source": self.preferred_source.value,
            "plate_enabled": self.plate_enabled,
            "queue": {
                "depth": self._queue.depth,
                "maxsize": self._queue.maxsize,
                "dropped": self._queue.dropped_count,
                "superseded": self._queue.superseded_count,
                "put": self._queue.put_count,
                "closed": self._queue.closed,
            },
            "tracker": self._tracker.snapshot(),
            "zones": self._matcher.describe(),
            "emit_state": len(self._emit_state),
            "last_frame_wall": self._last_wall,
        }

    def close(self) -> None:
        self._queue.close()


class VisionPipeline:
    """Single-worker inference loop coordinating all cameras."""

    def __init__(
        self,
        config: VisionConfig,
        detector: Detector,
        *,
        dispatcher: EventDispatcher | None = None,
        metrics: MetricsRegistry | None = None,
        guard: VramGuard | None = None,
        vram_provider: VramProvider | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        perf_counter: Callable[[], float] = time.perf_counter,
    ) -> None:
        if not isinstance(config, VisionConfig):
            raise PipelineError("config must be a VisionConfig")
        if detector is None:
            raise PipelineError("detector must not be None")
        self._config = config
        self._detector = detector
        self._dispatcher = dispatcher
        self._metrics = metrics if metrics is not None else MetricsRegistry()
        self._guard = guard if guard is not None else VramGuard.from_gpu_config(config.gpu)
        self._vram_provider = vram_provider
        self._clock = clock
        self._wall_clock = wall_clock
        self._perf_counter = perf_counter
        self._cameras: dict[str, CameraPipeline] = {}
        self._last_inferred: dict[str, float | None] = {}
        self._last_guard_check: float | None = None
        self._steps = 0
        self._last_error: str | None = None
        self._vram_alerts_seen = 0

    # -- properties ---------------------------------------------------------

    @property
    def config(self) -> VisionConfig:
        return self._config

    @property
    def detector(self) -> Detector:
        return self._detector

    @property
    def metrics(self) -> MetricsRegistry:
        return self._metrics

    @property
    def guard(self) -> VramGuard:
        return self._guard

    @property
    def camera_ids(self) -> tuple[str, ...]:
        return tuple(self._cameras)

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def camera(self, camera_id: str) -> CameraPipeline:
        try:
            return self._cameras[camera_id]
        except KeyError as exc:
            raise PipelineError(f"camera {camera_id!r} is not registered") from exc

    # -- camera lifecycle ---------------------------------------------------

    def register_camera(self, camera_id: str) -> CameraPipeline:
        if not isinstance(camera_id, str) or not camera_id.strip():
            raise PipelineError("camera_id must be a non-empty string")
        if camera_id in self._cameras:
            raise PipelineError(f"camera {camera_id!r} is already registered")
        camera = CameraPipeline(
            camera_id,
            self._config,
            dispatcher=self._dispatcher,
            metrics=self._metrics,
            wall_clock=self._wall_clock,
        )
        self._cameras[camera_id] = camera
        self._last_inferred[camera_id] = None
        return camera

    def remove_camera(self, camera_id: str) -> None:
        camera = self._cameras.pop(camera_id, None)
        if camera is None:
            return
        self._last_inferred.pop(camera_id, None)
        camera.close()

    def enqueue(self, packet: FramePacket) -> PutStatus:
        camera = self._cameras.get(packet.camera_id)
        if camera is None:
            raise PipelineError(f"camera {packet.camera_id!r} is not registered")
        return camera.enqueue(packet)

    # -- VRAM guard ---------------------------------------------------------

    def _maybe_check_vram(self, now: float) -> None:
        if self._vram_provider is None:
            return
        interval = float(self._config.gpu.guard_interval_s)
        last = self._last_guard_check
        if last is not None and now - last < interval:
            return
        self._last_guard_check = now
        sample = self._vram_provider.read()
        if sample is None:
            return
        level = self._guard.observe(sample)
        self._metrics.set_gauge("vram_used_mb", float(sample.used_mb))
        self._metrics.set_gauge("vram_total_mb", float(sample.total_mb))
        self._metrics.set_gauge("vram_degradation_level", float(int(level)))
        alerts = self._guard.alerts
        if alerts > self._vram_alerts_seen:
            for _ in range(alerts - self._vram_alerts_seen):
                self._metrics.inc("vram_alert_total")
            self._vram_alerts_seen = alerts

    # -- inference ----------------------------------------------------------

    def _due(self, camera: CameraPipeline, now: float) -> bool:
        last = self._last_inferred.get(camera.camera_id)
        if last is None:
            return True
        return (now - last) >= camera.min_interval_s - 1e-9

    def step(self) -> PipelineStepResult:
        """Run one deterministic inference iteration across ready cameras."""

        self._steps += 1
        now = float(self._clock())
        self._maybe_check_vram(now)

        selected: list[tuple[CameraPipeline, FramePacket]] = []
        for camera in self._cameras.values():
            if not self._due(camera, now):
                continue
            packet = camera.queue.try_get_latest()
            if packet is not None:
                selected.append((camera, packet))

        if not selected:
            return PipelineStepResult()

        effective = max(
            1,
            int(
                self._guard.effective_batch_size(
                    min(self._config.gpu.batch_size, len(selected))
                )
            ),
        )
        result = PipelineStepResult(batch_size=effective)
        total_inference_ms = 0.0
        for start in range(0, len(selected), effective):
            chunk = selected[start : start + effective]
            frames = [packet for _camera, packet in chunk]
            started = self._perf_counter()
            try:
                batches = self._detector.detect_batch(frames)
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._metrics.inc(
                    "detector_errors_total",
                    labels={"camera_id": chunk[0][0].camera_id},
                )
                raise
            elapsed_ms = max(0.0, (self._perf_counter() - started) * 1000.0)
            total_inference_ms += elapsed_ms
            self._metrics.observe("inference_latency_ms", elapsed_ms)
            self._metrics.inc("inference_batches_total")

            for (camera, packet), raw_detections in zip(chunk, batches):
                self._last_inferred[camera.camera_id] = now
                try:
                    tracked = camera.process(raw_detections, packet)
                except Exception as exc:
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    raise
                result.cameras[camera.camera_id] = tracked
                result.frames_processed += 1
                capture_latency_ms = max(
                    0.0, (self._clock() - packet.captured_at_monotonic) * 1000.0
                )
                self._metrics.inc("frames_inferred_total")
                self._metrics.inc(
                    "frames_inferred_total",
                    labels={"camera_id": camera.camera_id},
                )
                self._metrics.observe("pipeline_latency_ms", capture_latency_ms)
                self._metrics.set_gauge(
                    "queue_depth",
                    float(camera.queue.depth),
                    labels={"camera_id": camera.camera_id},
                )
                self._metrics.set_gauge(
                    "tracks_active",
                    float(camera.tracker.tracks_count),
                    labels={"camera_id": camera.camera_id},
                )
                self._metrics.inc(
                    "detections_total",
                    float(len(raw_detections)),
                    labels={"camera_id": camera.camera_id},
                )
        result.inference_latency_ms = total_inference_ms
        self._metrics.set_gauge("batch_size_effective", float(effective))
        self._metrics.set_gauge("cameras_active", float(len(self._cameras)))
        return result

    def run_forever(
        self,
        stop_event: threading.Event,
        *,
        idle_sleep_s: float = 0.005,
        error_sleep_s: float = 0.1,
    ) -> None:
        """Blocking inference loop used by the background worker thread."""

        while not stop_event.is_set():
            try:
                result = self.step()
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"
                stop_event.wait(error_sleep_s)
                continue
            if result.frames_processed == 0:
                stop_event.wait(idle_sleep_s)

    # -- status / shutdown --------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        return {
            "steps": self._steps,
            "last_error": self._last_error,
            "batch_size_configured": self._config.gpu.batch_size,
            "batch_size_effective": self._guard.effective_batch_size(
                self._config.gpu.batch_size
            ),
            "vram": self._guard.snapshot(),
            "detector": self._detector.describe(),
            "metrics": self._metrics.snapshot(),
            "cameras": {
                camera_id: camera.snapshot()
                for camera_id, camera in self._cameras.items()
            },
        }

    def close(self) -> None:
        for camera in list(self._cameras.values()):
            camera.close()
        self._cameras.clear()
        self._last_inferred.clear()
