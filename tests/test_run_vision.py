"""Stage 2 tests for scripts/run_vision.py (CLI, dry-run, logging, run_service)."""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import logging
import logging.handlers
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from vms_vision.config import DEFAULT_CONFIG, ConfigError, parse_config

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_vision.py"
_spec = importlib.util.spec_from_file_location("run_vision_script", SCRIPT_PATH)
assert _spec is not None and _spec.loader is not None
run_vision = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_vision)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


# ---------------------------------------------------------------------------
# Fake adapter HTTP server
# ---------------------------------------------------------------------------


def adapter_camera(cam_id: str, name: str):
    return {
        "id": cam_id,
        "name": name,
        "group": "g1",
        "kind": "nvr",
        "nvr": "nvr1",
        "nvrName": "Test NVR",
        "streams": {
            "sub": {"rtsp": f"rtsp://10.0.0.5:8554/{cam_id}", "hls": "h", "webrtc": "w", "whep": "p"},
            "main": {"rtsp": f"rtsp://10.0.0.5:8554/{cam_id}_main", "hls": "h", "webrtc": "w", "whep": "p"},
        },
        "status": {"online": True, "readers": 0, "tracks": None},
    }


def embed_camera():
    return {
        "id": "embed_01",
        "name": "Embed",
        "kind": "embed",
        "embedUrl": "https://example.invalid/live",
        "streams": None,
        "status": {"online": None, "readers": None, "tracks": None},
    }


class _AdapterHandler(BaseHTTPRequestHandler):
    server_version = "FakeAdapter/1"

    def do_GET(self):  # noqa: N802 - stdlib naming
        server = self.server
        server.requests.append((self.path, self.headers.get("Authorization")))
        if server.require_key:
            if self.headers.get("Authorization") != f"Bearer {server.require_key}":
                body = b'{"error":"Unauthorized"}'
                self.send_response(401)
            else:
                body = json.dumps(server.payload).encode("utf-8")
                self.send_response(200)
        elif server.status != 200:
            body = b'{"error":"boom"}'
            self.send_response(server.status)
        else:
            body = json.dumps(server.payload).encode("utf-8")
            self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):  # noqa: A002
        return


class FakeAdapterServer:
    def __init__(self) -> None:
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _AdapterHandler)
        self.httpd.payload = {
            "count": 3,
            "cameras": [
                adapter_camera("cam_a", "Front Gate"),
                adapter_camera("cam_b", "Back Yard"),
                embed_camera(),
            ],
        }
        self.httpd.requests = []
        self.httpd.require_key = None
        self.httpd.status = 200
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> "FakeAdapterServer":
        self.thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2.0)


@pytest.fixture()
def adapter_server():
    server = FakeAdapterServer().start()
    try:
        yield server
    finally:
        server.stop()


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------


def write_model(tmp_path: Path) -> Path:
    model = tmp_path / "data/vision/models/person_vehicle.engine"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes(b"fake-engine")
    return model


def base_raw(tmp_path: Path, adapter_url: str, *, model_path: str) -> dict:
    raw = copy.deepcopy(DEFAULT_CONFIG)
    raw["paths"] = {
        **raw["paths"],
        "data_root": str(tmp_path / "data/vision"),
        "logs_dir": str(tmp_path / "logs/vision"),
        "models_dir": str(tmp_path / "data/vision/models"),
        "events_dir": str(tmp_path / "data/vision/events"),
    }
    raw["runtime"] = {
        **raw["runtime"],
        "adapter_url": adapter_url,
        "status_port": free_port(),
        "camera_poll_seconds": 30,
    }
    raw["detector"] = {
        **raw["detector"],
        "engine_path": model_path,
        "fallback_onnx_path": None,
    }
    raw["events"] = {
        **raw["events"],
        "jsonl_path": str(tmp_path / "data/vision/events/events.jsonl"),
    }
    raw["telemetry"] = {
        **raw["telemetry"],
        "log_path": str(tmp_path / "logs/vision/telemetry.jsonl"),
    }
    return raw


def write_config_file(tmp_path: Path, raw: dict) -> Path:
    # JSON is valid YAML; config.py supports both.
    path = tmp_path / "vision.yaml"
    path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    return path


def make_config(tmp_path: Path, **overrides) -> "run_vision.VisionConfig":
    raw = copy.deepcopy(DEFAULT_CONFIG)
    raw["paths"]["logs_dir"] = str(tmp_path / "logs/vision")
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(raw.get(key), dict):
            raw[key] = {**raw[key], **value}
        else:
            raw[key] = value
    return parse_config(raw)


# ---------------------------------------------------------------------------
# Argument parsing / camera filter
# ---------------------------------------------------------------------------


def test_parse_args_and_apply_camera_filter():
    args = run_vision.parse_args(
        ["--config", "vision.yaml", "--camera", "cam_a", "--camera", "cam_b", "--dry-run"]
    )
    assert args.config == "vision.yaml"
    assert args.camera == ["cam_a", "cam_b"]
    assert args.dry_run is True

    with pytest.raises(SystemExit):
        run_vision.parse_args([])

    config = parse_config(copy.deepcopy(DEFAULT_CONFIG))
    assert run_vision.apply_camera_filter(config, None) is config
    assert run_vision.apply_camera_filter(config, []) is config
    filtered = run_vision.apply_camera_filter(config, ["cam_a", " cam_a ", "cam_b"])
    assert filtered.cameras.include == ("cam_a", "cam_b")
    assert filtered.cameras.exclude == config.cameras.exclude
    assert config.cameras.include == ()  # original untouched
    with pytest.raises(ConfigError, match="--camera"):
        run_vision.apply_camera_filter(config, ["../evil"])


# ---------------------------------------------------------------------------
# Dry run end-to-end via main()
# ---------------------------------------------------------------------------


def test_dry_run_cli_with_fake_adapter_and_auth(
    tmp_path: Path, adapter_server: FakeAdapterServer, capsys, monkeypatch
):
    secret = "secret-cli-adapter-key"
    adapter_server.httpd.require_key = secret
    monkeypatch.delenv("VISION_ADAPTER_API_KEY", raising=False)
    monkeypatch.setenv("ADAPTER_API_KEY", secret)
    model = write_model(tmp_path)
    raw = base_raw(tmp_path, adapter_server.url, model_path=str(model))
    config_path = write_config_file(tmp_path, raw)

    code = run_vision.main(
        ["--config", str(config_path), "--dry-run", "--camera", "cam_a"]
    )
    assert code == 0
    captured = capsys.readouterr()
    lines = [line for line in captured.out.splitlines() if line.strip()]
    assert len(lines) == 1
    summary = json.loads(lines[0])
    assert summary["mode"] == "dry-run"
    assert summary["ok"] is True
    assert summary["errors"] == []
    assert summary["cameras"]["enabled"] == ["cam_a"]
    assert summary["cameras"]["skipped"] == ["cam_b"]
    validated = summary["cameras"]["validated"]
    assert len(validated) == 1
    assert validated[0]["camera_id"] == "cam_a"
    assert validated[0]["source"] == "sub"
    assert validated[0]["zones"] == 0
    assert summary["detector"]["resolved_model"] == str(model)
    assert summary["inventory"]["source"] == "adapter"
    assert summary["inventory"]["degraded"] is False
    assert summary["vram"]["budget_mb"] == 5120
    assert "Stage 3" in summary["ocr"]["state"]

    assert adapter_server.httpd.requests[-1] == ("/api/cameras", f"Bearer {secret}")
    out_text = captured.out + captured.err
    assert secret not in out_text
    assert "rtsp://" not in out_text
    # Dry-run must not start logging/telemetry/event files.
    assert not Path(raw["paths"]["logs_dir"]).exists()
    assert not Path(raw["telemetry"]["log_path"]).exists()
    assert not Path(raw["events"]["jsonl_path"]).exists()
    # Inventory cache is written under the configured data root.
    cache = tmp_path / "data/vision/cache/cameras.json"
    assert cache.is_file()
    assert secret not in cache.read_text(encoding="utf-8")


def test_dry_run_reports_inventory_model_and_config_errors(
    tmp_path: Path, adapter_server: FakeAdapterServer, capsys
):
    adapter_server.httpd.status = 500
    missing_model = str(tmp_path / "data/vision/models/missing.engine")
    raw = base_raw(tmp_path, adapter_server.url, model_path=missing_model)
    config_path = write_config_file(tmp_path, raw)

    code = run_vision.main(["--config", str(config_path), "--dry-run"])
    assert code == 1
    captured = capsys.readouterr()
    summary = json.loads(captured.out.strip().splitlines()[-1])
    assert summary["ok"] is False
    assert summary["inventory"]["source"] == "none"
    assert summary["inventory"]["degraded"] is True
    assert summary["cameras"]["enabled"] == []
    assert len(summary["errors"]) >= 2
    assert any("inventory" in error for error in summary["errors"])
    assert any("detector model" in error for error in summary["errors"])
    assert "error:" in captured.err

    # Missing config file -> exit code 2.
    assert run_vision.main(["--config", str(tmp_path / "nope.yaml"), "--dry-run"]) == 2
    captured = capsys.readouterr()
    assert "failed to load config" in captured.err

    # Invalid --camera id -> exit code 2.
    assert (
        run_vision.main(
            ["--config", str(config_path), "--dry-run", "--camera", "bad/id"]
        )
        == 2
    )
    captured = capsys.readouterr()
    assert "--camera" in captured.err


def test_dry_run_zone_error_and_cache_fallback(tmp_path: Path):
    model = write_model(tmp_path)
    raw = base_raw(tmp_path, "http://127.0.0.1:9", model_path=str(model))
    raw["cameras"] = {
        **raw["cameras"],
        "overrides": {"cam_a": {"zones_required": True}},
    }
    config = parse_config(raw)
    from vms_adapter import AdapterCamera

    class CachedInventory:
        source = "cache"
        degraded = True
        last_error = "adapter request failed: ConnectionRefusedError"
        cameras = (AdapterCamera("cam_a", "Front Gate"),)

        def refresh(self, *, clock=None):
            return False

        def snapshot(self):
            return {
                "source": self.source,
                "degraded": self.degraded,
                "cache_path": str(tmp_path / "cache.json"),
                "cache_error": None,
                "last_error": self.last_error,
            }

    out = io.StringIO()
    err = io.StringIO()
    code = run_vision.run_dry_run(
        config,
        root=tmp_path,
        provider_factory=lambda _config: CachedInventory(),
        out=out,
        err=err,
    )
    assert code == 1
    summary = json.loads(out.getvalue())
    assert summary["inventory"]["source"] == "cache"
    assert summary["inventory"]["degraded"] is True
    assert summary["cameras"]["enabled"] == ["cam_a"]
    # Cache fallback is usable: only the zone requirement is an error.
    assert len(summary["errors"]) == 1
    assert "cam_a" in summary["errors"][0]
    assert "zone" in summary["errors"][0].lower()
    assert "error:" in err.getvalue()

    # With zones configured the same cached inventory validates cleanly.
    raw_zones = copy.deepcopy(raw)
    raw_zones["zones"] = {
        **raw_zones["zones"],
        "cameras": {
            "cam_a": [
                {
                    "name": "gate",
                    "points": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                    "labels": [],
                }
            ]
        },
    }
    config_ok = parse_config(raw_zones)
    out = io.StringIO()
    code = run_vision.run_dry_run(
        config_ok,
        root=tmp_path,
        provider_factory=lambda _config: CachedInventory(),
        out=out,
        err=io.StringIO(),
    )
    assert code == 0
    summary = json.loads(out.getvalue())
    assert summary["ok"] is True
    assert summary["cameras"]["validated"][0]["zones"] == 1


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------


def test_configure_logging_rotating_file(tmp_path: Path):
    config = make_config(
        tmp_path, runtime={"log_level": "debug", "status_host": "127.0.0.1"}
    )
    log_path = run_vision.configure_logging(config, root=tmp_path, stream=False)
    assert log_path == tmp_path / "logs/vision/vision.log"
    logger = logging.getLogger("vms_vision")
    try:
        assert logger.level == logging.DEBUG
        assert logger.propagate is False
        assert len(logger.handlers) == 1
        handler = logger.handlers[0]
        assert isinstance(handler, logging.handlers.RotatingFileHandler)
        assert handler.maxBytes == run_vision.LOG_MAX_BYTES
        assert handler.backupCount == run_vision.LOG_KEEP_FILES
        logging.getLogger("vms_vision.service").info("hello vision log")
        for item in logger.handlers:
            item.flush()
        text = log_path.read_text(encoding="utf-8")
        assert "hello vision log" in text
        assert "vms_vision.service" in text
        # Reconfiguring replaces handlers (no duplicates).
        run_vision.configure_logging(config, root=tmp_path, stream=True)
        assert len(logger.handlers) == 2
    finally:
        for item in list(logger.handlers):
            logger.removeHandler(item)
            item.close()


# ---------------------------------------------------------------------------
# Live mode orchestration with a fake service factory
# ---------------------------------------------------------------------------


class FakeService:
    instances: list["FakeService"] = []

    def __init__(self, config, *, root, api_key=None) -> None:
        self.config = config
        self.root = Path(root)
        self.api_key = api_key
        self.started = False
        self.stop_calls = 0
        FakeService.instances.append(self)

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stop_calls += 1

    def status_snapshot(self):
        return {
            "state": "running",
            "selection": {"enabled": ["cam_a"], "skipped": ["cam_b"]},
            "warnings": ["cameras.overrides has settings for unknown camera 'ghost'"],
            "detector": {"ready": True},
            "status_http": {"enabled": False, "host": "127.0.0.1", "port": 3010},
            "inventory": {"source": "adapter", "degraded": False},
            "capture": {"workers": {"cam_a": {"alive": True}}},
        }


class FailingService:
    def __init__(self, config, *, root, api_key=None) -> None:
        self.stop_calls = 0

    def start(self) -> None:
        raise RuntimeError("boom opening rtsp://user:pw@10.0.0.5:8554/cam_a")

    def stop(self) -> None:
        self.stop_calls += 1

    def status_snapshot(self):
        return {}


def test_run_service_summary_and_shutdown(tmp_path: Path):
    config = parse_config(copy.deepcopy(DEFAULT_CONFIG))
    stop = threading.Event()
    stop.set()
    out = io.StringIO()
    err = io.StringIO()
    FakeService.instances.clear()
    code = run_vision.run_service(
        config,
        root=tmp_path,
        api_key="never-print-this",
        stop_event=stop,
        service_factory=FakeService,
        out=out,
        err=err,
    )
    assert code == 0
    assert err.getvalue() == ""
    fake = FakeService.instances[-1]
    assert fake.started is True
    assert fake.stop_calls == 1
    assert fake.api_key == "never-print-this"
    assert fake.root == tmp_path.resolve()

    lines = [line for line in out.getvalue().splitlines() if line.strip()]
    assert len(lines) == 1
    summary = json.loads(lines[0])
    assert summary["mode"] == "run"
    assert summary["ok"] is True
    assert summary["cameras"]["enabled"] == ["cam_a"]
    assert summary["cameras"]["skipped"] == ["cam_b"]
    assert summary["cameras"]["warnings"]
    assert summary["detector"]["engine_path"] == config.detector.engine_path
    assert summary["vram"]["budget_mb"] == config.gpu.vram_budget_mb
    assert "Stage 3" in summary["ocr"]["state"]
    assert summary["service"]["state"] == "running"
    assert summary["service"]["detector_ready"] is True
    assert summary["service"]["inventory"] == {
        "source": "adapter",
        "degraded": False,
    }
    text = out.getvalue()
    assert "never-print-this" not in text
    assert "rtsp://" not in text


def test_run_service_installs_internal_stop_handler(tmp_path: Path, monkeypatch):
    config = parse_config(copy.deepcopy(DEFAULT_CONFIG))
    calls: list[threading.Event] = []

    def fake_install(stop: threading.Event):
        calls.append(stop)
        stop.set()
        return {}

    monkeypatch.setattr(run_vision, "_install_signal_handlers", fake_install)
    monkeypatch.setattr(run_vision, "_restore_signal_handlers", lambda previous: None)
    out = io.StringIO()
    code = run_vision.run_service(
        config,
        root=tmp_path,
        stop_event=None,
        service_factory=FakeService,
        out=out,
        err=io.StringIO(),
    )
    assert code == 0
    assert calls and calls[0].is_set()
    fake = FakeService.instances[-1]
    assert fake.started is True and fake.stop_calls == 1


def test_run_service_failure_and_creation_error(tmp_path: Path):
    config = parse_config(copy.deepcopy(DEFAULT_CONFIG))
    stop = threading.Event()
    stop.set()
    out = io.StringIO()
    err = io.StringIO()
    code = run_vision.run_service(
        config,
        root=tmp_path,
        stop_event=stop,
        service_factory=FailingService,
        out=out,
        err=err,
    )
    assert code == 1
    assert out.getvalue() == ""
    error_text = err.getvalue()
    assert "error:" in error_text
    assert "RuntimeError: boom" in error_text
    assert "<redacted>@10.0.0.5" in error_text
    assert "user:pw" not in error_text

    class BrokenFactory:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("cannot create service")

    err = io.StringIO()
    code = run_vision.run_service(
        config,
        root=tmp_path,
        stop_event=stop,
        service_factory=BrokenFactory,
        out=io.StringIO(),
        err=err,
    )
    assert code == 1
    assert "failed to create vision service" in err.getvalue()
