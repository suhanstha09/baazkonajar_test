"""Vision pipeline entry point — Stage 2 implementation.

Usage::

    python scripts/run_vision.py --config config/vision.yaml
    python scripts/run_vision.py --config config/vision.yaml --camera <id>
    python scripts/run_vision.py --config config/vision.yaml --dry-run

Behavior:
- Load and validate the YAML/JSON config (``config/vision.yaml`` is created by
  the operator from ``config/vision.example.yaml``; it is not tracked).
- Optional repeated ``--camera`` restricts the run to the given camera ids
  (implemented as a ``cameras.include`` override; unknown ids surface as
  warnings from the inventory selection).
- ``--dry-run`` validates config, adapter inventory (cache fallback), per
  camera RTSP URL resolution and zone gating, and the detector model path,
  prints a JSON summary, and exits without starting workers or writing event /
  telemetry logs.
- Live mode configures rotating logging (``<logs_dir>/vision.log``), starts the
  :class:`~vms_vision.service.VisionService`, prints the startup summary JSON
  line, waits for SIGINT/SIGTERM (or Ctrl+Break), and stops gracefully.
- Exit codes: 0 ok, 1 fatal runtime/model/inventory error, 2 config/CLI error.

No adapter, web, MediaMTX, or compose files are modified. Credentials (adapter
API key, camera URLs) are never printed or logged.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import logging.handlers
import signal
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vms_adapter import (  # noqa: E402
    AdapterError,
    CameraInventoryProvider,
    resolve_mediamtx_url,
    select_cameras,
    validate_camera_id,
)
from vms_vision.config import ConfigError, VisionConfig, load_config  # noqa: E402
from vms_vision.detector import DetectorError, resolve_model_path  # noqa: E402
from vms_vision.frame_sources import redact_url  # noqa: E402
from vms_vision.service import VisionService  # noqa: E402
from vms_vision.zones import ZoneError, ZoneMatcher  # noqa: E402

__all__ = [
    "EXIT_FATAL",
    "EXIT_OK",
    "EXIT_USAGE",
    "LOG_KEEP_FILES",
    "LOG_MAX_BYTES",
    "ROOT",
    "apply_camera_filter",
    "build_summary",
    "configure_logging",
    "main",
    "parse_args",
    "run_dry_run",
    "run_service",
]

EXIT_OK = 0
EXIT_FATAL = 1
EXIT_USAGE = 2

LOG_MAX_BYTES = 10 * 1024 * 1024
LOG_KEEP_FILES = 5

_logger = logging.getLogger("vms_vision")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_vision.py",
        description="Run the Sentinel VMS vision sidecar (single-node, Stage 2).",
    )
    parser.add_argument(
        "--config",
        required=True,
        help="path to vision YAML/JSON config (copy config/vision.example.yaml)",
    )
    parser.add_argument(
        "--camera",
        action="append",
        default=None,
        metavar="CAMERA_ID",
        help="restrict the run to one or more camera ids (repeatable)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate config, inventory, zones, and model path; do not start workers",
    )
    return parser.parse_args(argv)


def apply_camera_filter(
    config: VisionConfig, camera_ids: Sequence[str] | None
) -> VisionConfig:
    """Return ``config`` restricted to ``camera_ids`` when provided."""

    if not camera_ids:
        return config
    validated: list[str] = []
    for raw in camera_ids:
        try:
            camera_id = validate_camera_id(raw)
        except AdapterError as exc:
            raise ConfigError(f"--camera: {exc}") from exc
        if camera_id not in validated:
            validated.append(camera_id)
    cameras = dataclasses.replace(config.cameras, include=tuple(validated))
    return dataclasses.replace(config, cameras=cameras)


def build_summary(
    config: VisionConfig, status: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Build a secret-free startup / dry-run summary from config and status."""

    status = status or {}
    selection = status.get("selection") or {}
    detector = config.detector
    summary: dict[str, Any] = {
        "config_sha256": config.sha256(),
        "cameras": {
            "enabled": list(selection.get("enabled", [])),
            "skipped": list(selection.get("skipped", [])),
            "warnings": list(status.get("warnings", [])),
        },
        "detector": {
            "engine_path": detector.engine_path,
            "fallback_onnx_path": detector.fallback_onnx_path,
            "input_size": detector.input_size,
            "classes": list(detector.classes),
        },
        "vram": {
            "device": config.gpu.device,
            "budget_mb": config.gpu.vram_budget_mb,
            "warn_mb": config.gpu.vram_warn_mb,
            "hard_mb": config.gpu.vram_hard_mb,
            "batch_size": config.gpu.batch_size,
        },
        "ocr": {
            "enabled": bool(config.ocr.enabled),
            "state": "deferred to Stage 3 (worker not implemented in Stage 2)",
        },
        "events": {
            "sink": config.events.sink,
            "jsonl_path": config.events.jsonl_path,
        },
    }
    if status:
        inventory = status.get("inventory") or {}
        service_detector = status.get("detector") or {}
        summary["service"] = {
            "state": status.get("state"),
            "detector_ready": service_detector.get("ready"),
            "status_http": status.get("status_http"),
            "inventory": {
                "source": inventory.get("source"),
                "degraded": inventory.get("degraded"),
            },
        }
    return summary


def configure_logging(
    config: VisionConfig,
    *,
    root: str | Path = ROOT,
    stream: bool = True,
) -> Path:
    """Configure rotating file logging to ``<logs_dir>/vision.log``."""

    logs_dir = Path(config.paths.logs_dir)
    if not logs_dir.is_absolute():
        logs_dir = Path(root) / logs_dir
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "vision.log"
    level_name = str(config.runtime.log_level).upper()
    level = getattr(logging, level_name, logging.INFO)

    logger = logging.getLogger("vms_vision")
    logger.setLevel(level)
    logger.propagate = False
    for existing in list(logger.handlers):
        logger.removeHandler(existing)
        try:
            existing.close()
        except Exception:
            pass

    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    file_handler = logging.handlers.RotatingFileHandler(
        log_path,
        maxBytes=LOG_MAX_BYTES,
        backupCount=LOG_KEEP_FILES,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    if stream:
        stream_handler = logging.StreamHandler(sys.stderr)
        stream_handler.setLevel(level)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    return log_path


def _print_json(payload: Mapping[str, Any], out: TextIO) -> None:
    print(
        json.dumps(payload, sort_keys=True, ensure_ascii=True, default=str),
        file=out,
        flush=True,
    )


def _error_text(exc: BaseException) -> str:
    return redact_url(f"{type(exc).__name__}: {exc}")


def run_dry_run(
    config: VisionConfig,
    *,
    root: str | Path = ROOT,
    api_key: str | None = None,
    provider_factory: Callable[[VisionConfig], Any] | None = None,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    """Validate config/inventory/zones/model paths without starting workers."""

    out_stream = sys.stdout if out is None else out
    err_stream = sys.stderr if err is None else err
    errors: list[str] = []
    try:
        provider = (
            provider_factory(config)
            if provider_factory is not None
            else CameraInventoryProvider(config, root=root, api_key=api_key)
        )
        provider.refresh(clock=time.monotonic)
    except Exception as exc:
        errors.append(f"inventory: {_error_text(exc)}")
        summary = build_summary(config)
        summary["mode"] = "dry-run"
        summary["ok"] = False
        summary["errors"] = errors
        _print_json(summary, out_stream)
        print(f"error: {errors[0]}", file=err_stream)
        return EXIT_FATAL

    selection = select_cameras(config.cameras, provider.cameras)
    summary = build_summary(
        config,
        {
            "selection": selection.as_dict(),
            "warnings": list(selection.warnings),
        },
    )
    summary["mode"] = "dry-run"
    inventory_snapshot = provider.snapshot()
    summary["inventory"] = {
        key: inventory_snapshot.get(key)
        for key in ("source", "degraded", "cache_path", "cache_error", "last_error")
    }
    if provider.degraded and provider.source == "none":
        errors.append(
            "camera inventory unavailable: "
            + (provider.last_error or "adapter unreachable and no cached inventory")
        )

    try:
        resolved_model = resolve_model_path(
            config.detector.engine_path,
            config.detector.fallback_onnx_path,
            root,
            label="detector model",
        )
        summary["detector"]["resolved_model"] = str(resolved_model)
    except DetectorError as exc:
        errors.append(str(exc))

    validated_cameras: list[dict[str, Any]] = []
    for camera_id in selection.enabled:
        settings = config.camera_settings(camera_id)
        entry: dict[str, Any] = {
            "camera_id": camera_id,
            "source": settings["source"],
            "detection_fps": float(settings["detection_fps"]),
            "plate_enabled": bool(settings["plate_enabled"]),
        }
        try:
            resolve_mediamtx_url(
                config.runtime.mediamtx_rtsp_base,
                camera_id,
                settings["source"],
            )
        except AdapterError as exc:
            errors.append(f"camera {camera_id!r}: {_error_text(exc)}")
        try:
            matcher = ZoneMatcher.from_config(
                config.zones,
                camera_id,
                zones_required=bool(settings["zones_required"]),
            )
            entry["zones"] = len(matcher.zones)
        except ZoneError as exc:
            errors.append(f"camera {camera_id!r}: {_error_text(exc)}")
        validated_cameras.append(entry)
    summary["cameras"]["validated"] = validated_cameras

    summary["ok"] = not errors
    summary["errors"] = errors
    _print_json(summary, out_stream)
    for message in errors:
        print(f"error: {message}", file=err_stream)
    return EXIT_OK if not errors else EXIT_FATAL


def _install_signal_handlers(stop: threading.Event) -> dict[int, Any]:
    previous: dict[int, Any] = {}
    if threading.current_thread() is not threading.main_thread():
        return previous
    candidates = [
        getattr(signal, "SIGINT", None),
        getattr(signal, "SIGTERM", None),
        getattr(signal, "SIGBREAK", None),
    ]
    for sig in candidates:
        if sig is None:
            continue
        try:
            previous[sig] = signal.getsignal(sig)
            signal.signal(sig, lambda *_: stop.set())
        except (ValueError, OSError):
            pass
    return previous


def _restore_signal_handlers(previous: Mapping[int, Any]) -> None:
    for sig, handler in previous.items():
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError):
            pass


def run_service(
    config: VisionConfig,
    *,
    root: str | Path = ROOT,
    api_key: str | None = None,
    stop_event: threading.Event | None = None,
    service_factory: Callable[..., Any] | None = None,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    """Start the service, print the startup summary, wait for stop, shut down."""

    out_stream = sys.stdout if out is None else out
    err_stream = sys.stderr if err is None else err
    factory = VisionService if service_factory is None else service_factory
    internal_stop = stop_event is None
    stop = threading.Event() if internal_stop else stop_event
    assert stop is not None
    try:
        service = factory(config, root=root, api_key=api_key)
    except Exception as exc:
        message = _error_text(exc)
        print(f"error: failed to create vision service: {message}", file=err_stream)
        _logger.error("failed to create vision service: %s", message)
        return EXIT_FATAL

    previous: dict[int, Any] = {}
    started = False
    try:
        if internal_stop:
            previous = _install_signal_handlers(stop)
        service.start()
        started = True
        status = service.status_snapshot()
        summary = build_summary(config, status)
        summary["mode"] = "run"
        summary["ok"] = True
        _print_json(summary, out_stream)
        _logger.info(
            "vision service started: state=%s cameras=%d",
            status.get("state"),
            len(status.get("capture", {}).get("workers", {})),
        )
        while not stop.wait(0.2):
            pass
        return EXIT_OK
    except KeyboardInterrupt:
        return EXIT_OK
    except Exception as exc:
        message = _error_text(exc)
        print(f"error: {message}", file=err_stream)
        _logger.error("vision service failed: %s", message)
        return EXIT_FATAL
    finally:
        _restore_signal_handlers(previous)
        if started:
            try:
                service.stop()
            except Exception as exc:
                print(
                    f"error: shutdown failed: {_error_text(exc)}",
                    file=err_stream,
                )
        else:
            # start() rolls back its own partial state; call stop defensively.
            try:
                service.stop()
            except Exception:
                pass


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_config(args.config)
    except (ConfigError, OSError) as exc:
        print(f"error: failed to load config: {exc}", file=sys.stderr)
        return EXIT_USAGE
    try:
        config = apply_camera_filter(config, args.camera)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if args.dry_run:
        return run_dry_run(config)
    try:
        configure_logging(config)
    except OSError as exc:
        print(
            f"error: failed to configure logging: {_error_text(exc)}",
            file=sys.stderr,
        )
        return EXIT_FATAL
    _logger.info(
        "starting vision service (config=%s, sha256=%s)",
        args.config,
        config.sha256(),
    )
    return run_service(config)


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
