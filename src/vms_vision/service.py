"""Vision service lifecycle — Stage 2 implementation.

Owns and wires the runtime pieces for one node:

- :class:`~vms_vision.detector.Detector` (single owner: the inference thread).
  Load failures put the service in ``degraded`` state instead of crashing; the
  control loop retries loading every ``detector_retry_interval_s``.
- :class:`~vms_vision.events.EventDispatcher` over the configured sink
  (JSONL in Stage 2; SQLite/webhook fail loudly until their approved stage).
- :class:`~vms_vision.pipeline.VisionPipeline` with one background inference
  thread (started once the detector is ready).
- One :class:`~vms_vision.frame_sources.CaptureWorker` per enabled camera
  (HTTP inventory from :mod:`vms_adapter` + camera cache fallback, RTSP URLs
  through MediaMTX). The control loop reconciles additions/removals, restarts
  dead capture workers, and refreshes the inventory on
  ``runtime.camera_poll_seconds``.
- One telemetry thread appending samples (registry metrics, queues, dedicated
  VRAM, RSS, disk free) to the rotating ``telemetry.log_path`` JSONL file.
- Optional local-only status HTTP server (``/status``, ``/health``) bound to a
  loopback address only; rejects non-loopback ``runtime.status_host`` values.
  Responses never include camera credentials, adapter API keys, or RTSP URLs.

Graceful shutdown order: stop control/telemetry threads → stop status server →
signal and join capture workers → close camera queues → join inference thread →
flush/close event dispatcher (bounded) → close telemetry writer, detector, and
VRAM provider. Retention wiring is deferred to Stage 3 (D-017); no recorder,
adapter, web, or compose files are modified.
"""

from __future__ import annotations

import json
import logging
import signal
import socket
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from vms_adapter import (
    AdapterError,
    CameraInventoryProvider,
    CameraSelection,
    resolve_mediamtx_url,
    select_cameras,
)

from .config import VisionConfig
from .contracts import SCHEMA_VERSION
from .detector import Detector
from .events import EventDispatcher, EventSink, create_event_sink
from .frame_sources import (
    CaptureWorker,
    FrameReader,
    FrameSource as CaptureSource,
    PyAvReader,
    ReconnectPolicy,
)
from .pipeline import VisionPipeline
from .telemetry import (
    AutoVramProvider,
    JsonlRotatingWriter,
    MetricsRegistry,
    TelemetrySampler,
    VramProvider,
)

__all__ = [
    "LOOPBACK_HOSTS",
    "ServiceError",
    "VisionService",
    "is_loopback_host",
]

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
_MAX_WARNINGS = 64

_logger = logging.getLogger("vms_vision.service")


class ServiceError(RuntimeError):
    """Raised for invalid service configuration or lifecycle errors."""


def is_loopback_host(host: str) -> bool:
    return isinstance(host, str) and host.strip().lower() in LOOPBACK_HOSTS


class _StatusServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class _StatusHandler(BaseHTTPRequestHandler):
    server_version = "VisionStatus/1"
    sys_version = ""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: dict[str, Any], *, body: bool = True) -> None:
        data = json.dumps(payload, separators=(",", ":"), default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if body:
            self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        service = getattr(self.server, "vision_service", None)
        if service is None:
            self._send_json(503, {"error": "unavailable"})
            return
        path = urlsplit(self.path).path
        try:
            if path == "/status":
                self._send_json(200, service.status_snapshot())
            elif path == "/health":
                health = service.health_snapshot()
                code = 200 if health["state"] in ("running", "degraded") else 503
                self._send_json(code, health)
            else:
                self._send_json(404, {"error": "not_found"})
        except Exception as exc:  # pragma: no cover - defensive
            self._send_json(500, {"error": "internal_error", "type": type(exc).__name__})

    def _method_not_allowed(self, *, body: bool = True) -> None:
        self._send_json(405, {"error": "method_not_allowed"}, body=body)

    def do_HEAD(self) -> None:  # noqa: N802
        self._method_not_allowed(body=False)

    do_POST = _method_not_allowed  # noqa: N815
    do_PUT = _method_not_allowed  # noqa: N815
    do_DELETE = _method_not_allowed  # noqa: N815
    do_PATCH = _method_not_allowed  # noqa: N815


class VisionService:
    """Single-node vision service (single GPU inference worker)."""

    def __init__(
        self,
        config: VisionConfig,
        *,
        root: str | Path = ".",
        detector: Detector | None = None,
        event_sink: EventSink | None = None,
        inventory_provider: CameraInventoryProvider | None = None,
        reader_factory: Callable[[], FrameReader] | None = None,
        reconnect_policy: ReconnectPolicy | None = None,
        capture_worker_factory: Callable[[CaptureSource], CaptureWorker] | None = None,
        metrics: MetricsRegistry | None = None,
        vram_provider: VramProvider | None = None,
        telemetry_writer: JsonlRotatingWriter | None = None,
        api_key: str | None = None,
        status_enabled: bool = True,
        control_tick_s: float = 0.1,
        detector_retry_interval_s: float = 2.0,
        stop_timeout_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        if not isinstance(config, VisionConfig):
            raise ServiceError("config must be a VisionConfig")
        if status_enabled and not is_loopback_host(config.runtime.status_host):
            raise ServiceError(
                "runtime.status_host must be a loopback address "
                f"({sorted(LOOPBACK_HOSTS)}), got {config.runtime.status_host!r}"
            )
        if control_tick_s <= 0:
            raise ServiceError("control_tick_s must be > 0")
        if detector_retry_interval_s < 0:
            raise ServiceError("detector_retry_interval_s must be >= 0")
        if stop_timeout_s <= 0:
            raise ServiceError("stop_timeout_s must be > 0")

        self._config = config
        self._root = Path(root)
        self._clock = clock
        self._wall_clock = wall_clock
        self._control_tick_s = float(control_tick_s)
        self._detector_retry_interval_s = float(detector_retry_interval_s)
        self._stop_timeout_s = float(stop_timeout_s)
        self._status_enabled = bool(status_enabled)

        self._metrics = metrics if metrics is not None else MetricsRegistry()
        self._vram_provider: VramProvider = (
            vram_provider
            if vram_provider is not None
            else AutoVramProvider(device_index=config.gpu.device)
        )
        self._detector = (
            detector
            if detector is not None
            else Detector(config.detector, root=root, gpu_config=config.gpu)
        )
        try:
            self._sink: EventSink = (
                event_sink
                if event_sink is not None
                else create_event_sink(config.events, root=self._root)
            )
        except Exception as exc:
            raise ServiceError(
                f"failed to create event sink: {type(exc).__name__}: {exc}"
            ) from exc
        self._dispatcher = EventDispatcher(
            self._sink,
            maxsize=config.queues.event_maxsize,
            name="events",
        )
        self._inventory: CameraInventoryProvider | None = (
            inventory_provider
            if inventory_provider is not None
            else CameraInventoryProvider(
                config, root=self._root, api_key=api_key, clock=wall_clock
            )
        )
        self._reader_factory: Callable[[], FrameReader] = (
            reader_factory
            if reader_factory is not None
            else (lambda: PyAvReader(timeout_s=5.0))
        )
        self._reconnect_policy = (
            reconnect_policy if reconnect_policy is not None else ReconnectPolicy()
        )
        self._capture_worker_factory: Callable[[CaptureSource], CaptureWorker] = (
            capture_worker_factory
            if capture_worker_factory is not None
            else (lambda source: CaptureWorker(source, join_timeout_s=self._stop_timeout_s))
        )
        self._telemetry_writer = telemetry_writer
        self._sampler: TelemetrySampler | None = None

        self._pipeline = VisionPipeline(
            config,
            self._detector,
            dispatcher=self._dispatcher,
            metrics=self._metrics,
            vram_provider=self._vram_provider,
            clock=clock,
            wall_clock=wall_clock,
        )

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._started = False
        self._base_state = "stopped"
        self._started_at_wall: float | None = None
        self._started_monotonic: float | None = None
        self._control_thread: threading.Thread | None = None
        self._telemetry_thread: threading.Thread | None = None
        self._inference_thread: threading.Thread | None = None
        self._status_server: ThreadingHTTPServer | None = None
        self._status_thread: threading.Thread | None = None
        self._status_port: int | None = None

        self._workers: dict[str, CaptureWorker] = {}
        self._worker_signatures: dict[str, tuple[Any, ...]] = {}
        self._worker_errors: dict[str, str] = {}
        self._selection: CameraSelection | None = None
        self._warnings: list[str] = []
        self._detector_attempts = 0
        self._last_detector_attempt: float | None = None
        self._detector_error: str | None = None
        self._control_errors = 0
        self._last_control_error: str | None = None
        self._last_reconcile: dict[str, Any] | None = None

    # -- properties ---------------------------------------------------------

    @property
    def config(self) -> VisionConfig:
        return self._config

    @property
    def root(self) -> Path:
        return self._root

    @property
    def detector(self) -> Detector:
        return self._detector

    @property
    def pipeline(self) -> VisionPipeline:
        return self._pipeline

    @property
    def dispatcher(self) -> EventDispatcher:
        return self._dispatcher

    @property
    def inventory(self) -> CameraInventoryProvider | None:
        return self._inventory

    @property
    def status_port(self) -> int | None:
        return self._status_port

    @property
    def started(self) -> bool:
        return self._started

    @property
    def state(self) -> str:
        with self._lock:
            return self._compute_state_locked()

    @property
    def running(self) -> bool:
        return self.state in ("running", "degraded")

    def worker_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._workers)

    # -- state --------------------------------------------------------------

    def _compute_state_locked(self) -> str:
        if self._base_state != "running":
            return self._base_state
        if not self._detector.ready:
            return "degraded"
        if self._detector_error is not None:
            return "degraded"
        if self._inventory is not None and self._inventory.degraded:
            return "degraded"
        if any(not worker.alive for worker in self._workers.values()):
            return "degraded"
        if self._worker_errors:
            return "degraded"
        return "running"

    # -- worker management --------------------------------------------------

    def _camera_signature_locked(self, camera_id: str, url: str) -> tuple[Any, ...]:
        settings = self._config.camera_settings(camera_id)
        return (
            url,
            str(settings["source"]),
            float(settings["detection_fps"]),
            bool(settings["zones_required"]),
            bool(settings["plate_enabled"]),
            str(settings["plate_source"]),
            int(self._config.queues.frame_maxsize),
        )

    def _build_worker_locked(self, camera_id: str, url: str) -> CaptureWorker:
        camera = self._pipeline.camera(camera_id)
        source = CaptureSource(
            camera_id=camera_id,
            url=url,
            source=self._config.camera_settings(camera_id)["source"],
            queue=camera.queue,
            reader_factory=self._reader_factory,
            reconnect=self._reconnect_policy,
            clock=self._clock,
            wall_clock=self._wall_clock,
        )
        return self._capture_worker_factory(source)

    def _start_worker_locked(self, camera_id: str, url: str) -> CaptureWorker:
        worker = self._build_worker_locked(camera_id, url)
        worker.start()
        self._workers[camera_id] = worker
        self._worker_signatures[camera_id] = self._camera_signature_locked(camera_id, url)
        self._worker_errors.pop(camera_id, None)
        return worker

    def _stop_camera_locked(self, camera_id: str) -> None:
        worker = self._workers.pop(camera_id, None)
        self._worker_signatures.pop(camera_id, None)
        self._worker_errors.pop(camera_id, None)
        if worker is not None:
            worker.request_stop()
            worker.stop(timeout=self._stop_timeout_s)
        if camera_id in self._pipeline.camera_ids:
            self._pipeline.remove_camera(camera_id)

    def _stop_all_cameras_locked(self) -> None:
        for worker in self._workers.values():
            worker.request_stop()
        for camera_id, worker in list(self._workers.items()):
            worker.stop(timeout=self._stop_timeout_s)
            self._workers.pop(camera_id, None)
        self._worker_signatures.clear()
        self._pipeline.close()

    # -- reconciliation -----------------------------------------------------

    def _add_warning_locked(self, warning: str) -> None:
        """Record an operational warning without unbounded growth."""

        if warning in self._warnings:
            self._warnings.remove(warning)
        self._warnings.append(warning)
        if len(self._warnings) > _MAX_WARNINGS:
            del self._warnings[:-_MAX_WARNINGS]

    def reconcile(self, *, refresh: bool = False) -> dict[str, Any]:
        """Align capture workers/pipelines with the current inventory + config.

        Refreshes the inventory first when ``refresh=True``. Safe to call from
        tests or the control loop; returns a summary of cameras added, removed,
        restarted, or replaced (settings changed).
        """

        with self._lock:
            if self._inventory is not None:
                if refresh:
                    self._inventory.refresh(clock=self._clock)
                inventory_cameras = self._inventory.cameras
            else:
                inventory_cameras = ()
            selection = select_cameras(self._config.cameras, inventory_cameras)
            self._selection = selection
            self._warnings = list(selection.warnings)
            desired = list(selection.enabled)
            summary: dict[str, Any] = {
                "enabled": list(desired),
                "added": [],
                "removed": [],
                "restarted": [],
                "replaced": [],
            }

            for camera_id in list(self._workers):
                if camera_id not in desired:
                    self._stop_camera_locked(camera_id)
                    summary["removed"].append(camera_id)
                    _logger.info("camera %s removed from vision pipeline", camera_id)

            for camera_id in desired:
                settings = self._config.camera_settings(camera_id)
                try:
                    url = resolve_mediamtx_url(
                        self._config.runtime.mediamtx_rtsp_base,
                        camera_id,
                        settings["source"],
                    )
                except AdapterError as exc:
                    message = f"{type(exc).__name__}: {exc}"
                    self._worker_errors[camera_id] = message
                    if camera_id in self._workers:
                        self._stop_camera_locked(camera_id)
                        summary["removed"].append(camera_id)
                    self._add_warning_locked(message)
                    continue
                signature = self._camera_signature_locked(camera_id, url)
                existing = self._workers.get(camera_id)
                try:
                    if existing is None:
                        if camera_id not in self._pipeline.camera_ids:
                            self._pipeline.register_camera(camera_id)
                        self._start_worker_locked(camera_id, url)
                        summary["added"].append(camera_id)
                        _logger.info("camera %s capture started", camera_id)
                    elif self._worker_signatures.get(camera_id) != signature:
                        self._stop_camera_locked(camera_id)
                        self._pipeline.register_camera(camera_id)
                        self._start_worker_locked(camera_id, url)
                        summary["replaced"].append(camera_id)
                        _logger.info(
                            "camera %s capture restarted (settings changed)", camera_id
                        )
                    elif not existing.alive:
                        existing.stop(timeout=0.5)
                        self._start_worker_locked(camera_id, url)
                        summary["restarted"].append(camera_id)
                        _logger.warning("camera %s capture worker restarted", camera_id)
                except Exception as exc:
                    message = f"{type(exc).__name__}: {exc}"
                    self._worker_errors[camera_id] = message
                    self._add_warning_locked(
                        f"camera {camera_id!r} capture error: {message}"
                    )
                    if camera_id not in self._workers and camera_id in self._pipeline.camera_ids:
                        self._pipeline.remove_camera(camera_id)
            self._last_reconcile = dict(summary)
            return summary

    # -- detector -----------------------------------------------------------

    def _attempt_detector_load_locked(self) -> bool:
        self._detector_attempts += 1
        self._last_detector_attempt = self._clock()
        try:
            self._detector.ensure_ready()
        except Exception as exc:
            self._detector_error = f"{type(exc).__name__}: {exc}"
            _logger.warning("detector not ready: %s", self._detector_error)
            return False
        self._detector_error = None
        _logger.info("detector ready")
        self._ensure_inference_thread_locked()
        return True

    def _ensure_inference_thread_locked(self) -> None:
        if self._stop_event.is_set():
            return
        thread = self._inference_thread
        if thread is not None and thread.is_alive():
            return
        if not self._detector.ready:
            return
        thread = threading.Thread(
            target=self._pipeline.run_forever,
            args=(self._stop_event,),
            name="vision-inference",
            daemon=True,
        )
        self._inference_thread = thread
        thread.start()

    # -- background loops ---------------------------------------------------

    def _control_loop(self) -> None:
        while not self._stop_event.wait(self._control_tick_s):
            try:
                if not self._detector.ready:
                    now = self._clock()
                    last = self._last_detector_attempt
                    if last is None or (now - last) >= self._detector_retry_interval_s:
                        with self._lock:
                            self._attempt_detector_load_locked()
                if self._inventory is not None:
                    self._inventory.refresh_if_due(self._clock())
                self.reconcile()
                with self._lock:
                    if self._detector.ready:
                        self._ensure_inference_thread_locked()
            except Exception as exc:  # keep the control loop alive
                with self._lock:
                    self._control_errors += 1
                    self._last_control_error = f"{type(exc).__name__}: {exc}"
                _logger.warning("control loop error: %s", self._last_control_error)

    def _telemetry_loop(self) -> None:
        interval = max(0.05, float(self._config.telemetry.log_interval_s))
        while not self._stop_event.wait(interval):
            try:
                self.write_telemetry_sample()
            except Exception as exc:
                _logger.warning("telemetry sample failed: %s: %s", type(exc).__name__, exc)

    def write_telemetry_sample(self) -> dict[str, Any]:
        """Append one telemetry sample to the rotating JSONL log."""

        writer = self._telemetry_writer
        sampler = self._sampler
        if writer is None or sampler is None:
            raise ServiceError("service is not started; no telemetry writer")
        sample = sampler.sample()
        state = self.state
        sample["service_state"] = state
        sample["detector_ready"] = bool(self._detector.ready)
        with self._lock:
            sample["cameras"] = {
                "configured": len(self._workers),
                "alive": sum(1 for worker in self._workers.values() if worker.alive),
                "enabled": list(self._selection.enabled) if self._selection else [],
            }
            sample["events"] = {
                "depth": self._dispatcher.queue_depth,
                "written": self._dispatcher.snapshot()["written"],
                "dropped": self._dispatcher.dropped_count,
            }
        writer.write(sample)
        return sample

    # -- HTTP status --------------------------------------------------------

    def _start_status_server(self) -> None:
        host = self._config.runtime.status_host
        port = int(self._config.runtime.status_port)
        try:
            if ":" in host:
                class _StatusServerV6(_StatusServer):
                    address_family = socket.AF_INET6

                server: ThreadingHTTPServer = _StatusServerV6((host, port), _StatusHandler)
            else:
                server = _StatusServer((host, port), _StatusHandler)
        except OSError as exc:
            raise ServiceError(
                f"failed to bind status endpoint on {host}:{port}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        setattr(server, "vision_service", self)
        self._status_server = server
        self._status_port = int(server.server_address[1])
        thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="vision-status-http",
            daemon=True,
        )
        self._status_thread = thread
        thread.start()

    def _stop_status_server(self) -> None:
        server = self._status_server
        thread = self._status_thread
        self._status_server = None
        self._status_thread = None
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass
            try:
                server.server_close()
            except Exception:
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def health_snapshot(self) -> dict[str, Any]:
        with self._lock:
            state = self._compute_state_locked()
            return {
                "status": "ok" if state == "running" else state,
                "state": state,
                "detector_ready": bool(self._detector.ready),
            }

    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            state = self._compute_state_locked()
            workers: dict[str, Any] = {}
            for camera_id, worker in self._workers.items():
                stats = worker.source.stats_snapshot()
                workers[camera_id] = {
                    "alive": bool(worker.alive),
                    "source": stats.get("source"),
                    "stats": stats,
                }
            started_mono = self._started_monotonic
            uptime = (
                max(0.0, float(self._clock()) - started_mono)
                if started_mono is not None and self._base_state in ("running", "stopping")
                else None
            )
            selection = self._selection
            writer = self._telemetry_writer
            payload: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "status": "ok" if state == "running" else state,
                "state": state,
                "config_sha256": self._config.sha256(),
                "started_at_wall": self._started_at_wall,
                "uptime_s": uptime,
                "status_http": {
                    "enabled": self._status_enabled,
                    "host": self._config.runtime.status_host,
                    "port": self._status_port if self._status_port is not None else self._config.runtime.status_port,
                },
                "detector": {
                    "state": self._detector.state,
                    "ready": bool(self._detector.ready),
                    "last_error": self._detector.last_error or self._detector_error,
                    "attempts": self._detector_attempts,
                },
                "pipeline": self._pipeline.snapshot(),
                "capture": {
                    "workers": workers,
                    "alive": sum(1 for item in workers.values() if item["alive"]),
                    "errors": dict(self._worker_errors),
                },
                "inventory": self._inventory.snapshot() if self._inventory is not None else None,
                "events": self._dispatcher.snapshot(),
                "selection": selection.as_dict() if selection is not None else None,
                "warnings": list(self._warnings),
                "last_reconcile": self._last_reconcile,
                "control": {
                    "errors": self._control_errors,
                    "last_error": self._last_control_error,
                },
                "telemetry": {
                    "log_path": str(writer.path) if writer is not None else None,
                    "log_interval_s": float(self._config.telemetry.log_interval_s),
                },
            }
            return payload

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> "VisionService":
        """Start all service threads. Call :meth:`stop` for graceful shutdown."""

        with self._lock:
            if self._started:
                raise ServiceError("service has already been started")
            self._started = True
            self._base_state = "starting"
            self._stop_event = threading.Event()
        try:
            self._started_at_wall = float(self._wall_clock())
            self._started_monotonic = float(self._clock())
            self._dispatcher.start()
            if self._telemetry_writer is None:
                telemetry_cfg = self._config.telemetry
                raw_path = Path(telemetry_cfg.log_path)
                if not raw_path.is_absolute():
                    raw_path = self._root / raw_path
                self._telemetry_writer = JsonlRotatingWriter(
                    raw_path,
                    max_bytes=telemetry_cfg.max_file_mb * 1024 * 1024,
                    keep_files=telemetry_cfg.keep_files,
                )
            self._sampler = TelemetrySampler(
                self._metrics, self._vram_provider, disk_path=self._root
            )
            with self._lock:
                self._attempt_detector_load_locked()
                if self._inventory is not None:
                    self._inventory.refresh(clock=self._clock)
                self.reconcile()

            self._control_thread = threading.Thread(
                target=self._control_loop, name="vision-control", daemon=True
            )
            self._control_thread.start()
            self._telemetry_thread = threading.Thread(
                target=self._telemetry_loop, name="vision-telemetry", daemon=True
            )
            self._telemetry_thread.start()
            if self._status_enabled:
                self._start_status_server()
            with self._lock:
                self._base_state = "running"
                self._log_startup_summary_locked()
            return self
        except Exception as exc:
            try:
                self.stop()
            except Exception:
                pass
            if isinstance(exc, ServiceError):
                raise
            raise ServiceError(
                f"failed to start vision service: {type(exc).__name__}: {exc}"
            ) from exc

    def _log_startup_summary_locked(self) -> None:
        _logger.info(
            "vision service started: state=%s cameras=%d warnings=%d status=%s",
            self._compute_state_locked(),
            len(self._workers),
            len(self._warnings),
            (
                f"{self._config.runtime.status_host}:{self._status_port}"
                if self._status_enabled and self._status_port is not None
                else "disabled"
            ),
        )

    def stop(self) -> None:
        """Gracefully stop workers/threads; safe to call multiple times."""

        with self._lock:
            if self._base_state in ("stopped", "stopping"):
                if self._base_state == "stopped":
                    if self._telemetry_writer is not None:
                        try:
                            self._telemetry_writer.close()
                        except Exception:
                            pass
                return
            self._base_state = "stopping"
            self._stop_event.set()
            control = self._control_thread
            telemetry = self._telemetry_thread
            inference = self._inference_thread

        for thread in (control, telemetry):
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)
        self._stop_status_server()
        with self._lock:
            self._stop_all_cameras_locked()
        if inference is not None and inference.is_alive():
            inference.join(timeout=self._stop_timeout_s + 1.0)
        try:
            self._dispatcher.close(timeout=self._stop_timeout_s)
        except Exception:
            _logger.warning("event dispatcher close failed", exc_info=True)
        with self._lock:
            writer = self._telemetry_writer
            self._telemetry_writer = None
            if writer is not None:
                try:
                    writer.close()
                except Exception:
                    pass
            try:
                self._detector.close()
            except Exception:
                pass
            close_vram = getattr(self._vram_provider, "close", None)
            if callable(close_vram):
                try:
                    close_vram()
                except Exception:
                    pass
            self._sampler = None
            self._control_thread = None
            self._telemetry_thread = None
            self._inference_thread = None
            self._base_state = "stopped"
        _logger.info("vision service stopped")

    def run_forever(self, stop_event: threading.Event | None = None) -> None:
        """Start, wait for SIGINT/SIGTERM (or ``stop_event``), then stop."""

        stop = stop_event if stop_event is not None else threading.Event()
        previous: dict[int, Any] = {}
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    previous[sig] = signal.signal(sig, lambda *_: stop.set())
                except (ValueError, OSError):
                    pass
        started_here = False
        try:
            self.start()
            started_here = True
            while not stop.wait(0.2):
                if self._base_state == "stopped":
                    break
        except KeyboardInterrupt:
            pass
        finally:
            for sig, handler in previous.items():
                try:
                    signal.signal(sig, handler)
                except (ValueError, OSError):
                    pass
            if started_here or self._started:
                self.stop()
