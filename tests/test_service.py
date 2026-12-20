"""Stage 2 service tests: lifecycle, status HTTP, telemetry, reconciliation.

All tests use fakes (fake detector backend, fake inventory, fake capture
workers) or a real CaptureWorker with a scripted FrameReader; no GPU, NVR, or
MediaMTX is required.
"""

from __future__ import annotations

import copy
import json
import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from vms_adapter import AdapterCamera
from vms_vision.config import DEFAULT_CONFIG, VisionConfig, parse_config
from vms_vision.contracts import SCHEMA_VERSION, FrameSource
from vms_vision.detector import (
    Detector,
    FakeDetectorBackend,
    RawDetection,
)
from vms_vision.frame_sources import CaptureWorker, RawFrame, ReconnectPolicy
from vms_vision.service import LOOPBACK_HOSTS, ServiceError, VisionService, is_loopback_host
from vms_vision.telemetry import FakeVramProvider, VramSample, iter_jsonl

SECRET = "super-secret-adapter-key-123"


# ---------------------------------------------------------------------------
# Helpers / fakes
# ---------------------------------------------------------------------------


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def make_config(tmp_path: Path, **overrides) -> VisionConfig:
    raw = copy.deepcopy(DEFAULT_CONFIG)
    raw["runtime"]["status_port"] = free_port()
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


def make_detector(tmp_path: Path, config: VisionConfig, *, results=None, fail_load=False):
    write_model(tmp_path)
    backend = FakeDetectorBackend(results, fail_load=fail_load)
    detector = Detector(
        config.detector,
        root=tmp_path,
        backend=backend,
        gpu_config=config.gpu,
    )
    return detector, backend


class FakeInventory:
    """Duck-typed CameraInventoryProvider for deterministic tests."""

    def __init__(self, cameras=(), *, degraded: bool = False) -> None:
        self.cameras = tuple(cameras)
        self.degraded = degraded
        self.refreshes = 0
        self.due_calls = 0

    def refresh(self, *, clock=None) -> bool:
        self.refreshes += 1
        return not self.degraded

    def refresh_if_due(self, now_monotonic: float | None = None) -> bool:
        self.due_calls += 1
        return False

    def snapshot(self):
        return {
            "source": "fake",
            "degraded": self.degraded,
            "cameras": [camera.to_dict() for camera in self.cameras],
        }


class FakeWorker:
    """CaptureWorker stand-in for reconcile/lifecycle tests."""

    def __init__(self, source) -> None:
        self.source = source
        self.alive = False
        self.stopped = False
        self.fail_start = False

    def start(self) -> None:
        if self.fail_start:
            raise RuntimeError("simulated capture start failure")
        self.alive = True

    def request_stop(self) -> None:
        self.alive = False

    def stop(self, timeout: float | None = None) -> bool:
        self.alive = False
        self.stopped = True
        return True


class FakeWorkerFleet:
    def __init__(self) -> None:
        self.created: list[FakeWorker] = []
        self.fail_cameras: set[str] = set()

    def __call__(self, source) -> FakeWorker:
        worker = FakeWorker(source)
        if source.camera_id in self.fail_cameras:
            worker.fail_start = True
            self.fail_cameras.discard(source.camera_id)
        self.created.append(worker)
        return worker

    def workers_for(self, camera_id: str) -> list[FakeWorker]:
        return [w for w in self.created if w.source.camera_id == camera_id]

    def latest(self, camera_id: str) -> FakeWorker:
        workers = self.workers_for(camera_id)
        assert workers, f"no worker created for {camera_id}"
        return workers[-1]


def http_json(url: str, method: str = "GET"):
    request = urllib.request.Request(url, method=method)
    try:
        with urllib.request.urlopen(request, timeout=2.0) as response:
            body = response.read().decode("utf-8")
            return response.status, json.loads(body)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8")
        return exc.code, json.loads(body)


def wait_until(predicate, *, timeout: float = 3.0, interval: float = 0.02) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(interval)
    assert predicate(), "condition not reached before timeout"


class SharedFrames:
    def __init__(self, total: int = 40) -> None:
        self.remaining = total
        self.lock = threading.Lock()


class ScriptedStream:
    """FrameReader that hands out a bounded number of synthetic frames."""

    def __init__(self, shared: SharedFrames) -> None:
        self._shared = shared
        self.opened_url: str | None = None
        self.closed = False

    def open(self, url: str) -> None:
        self.opened_url = url

    def read(self):
        with self._shared.lock:
            if self._shared.remaining <= 0:
                time.sleep(0.01)
                return None
            self._shared.remaining -= 1
        return RawFrame(image=object(), width=320, height=240)

    def close(self) -> None:
        self.closed = True


def person_results(images):
    return [
        [RawDetection(label="person", confidence=0.92, x=0.3, y=0.25, w=0.2, h=0.5)]
        for _ in images
    ]


# ---------------------------------------------------------------------------
# Construction / validation
# ---------------------------------------------------------------------------


def test_is_loopback_host():
    for host in ("127.0.0.1", "127.0.0.1 ", "localhost", "LOCALHOST", "::1"):
        assert is_loopback_host(host), host
    for host in ("", "0.0.0.0", "::", "192.168.1.10", "127.0.0.1.evil", "localhost.com"):
        assert not is_loopback_host(host), host
    assert "127.0.0.1" in LOOPBACK_HOSTS


def test_constructor_validation(tmp_path: Path):
    config = make_config(tmp_path, runtime={"status_host": "0.0.0.0"})
    with pytest.raises(ServiceError, match="loopback"):
        VisionService(config, root=tmp_path)
    # Disabling the status server makes the host setting irrelevant.
    service = VisionService(config, root=tmp_path, status_enabled=False)
    assert service.pipeline is not None

    good = make_config(tmp_path)
    with pytest.raises(ServiceError, match="VisionConfig"):
        VisionService("not-a-config")  # type: ignore[arg-type]
    with pytest.raises(ServiceError, match="control_tick_s"):
        VisionService(good, root=tmp_path, control_tick_s=0)
    with pytest.raises(ServiceError, match="detector_retry_interval_s"):
        VisionService(good, root=tmp_path, detector_retry_interval_s=-1)
    with pytest.raises(ServiceError, match="stop_timeout_s"):
        VisionService(good, root=tmp_path, stop_timeout_s=0)

    detector, _backend = make_detector(tmp_path, good)
    bad_sink = make_config(tmp_path, events={"sink": "sqlite"})
    with pytest.raises(ServiceError, match="event sink"):
        VisionService(bad_sink, root=tmp_path, detector=detector)


# ---------------------------------------------------------------------------
# Lifecycle + status HTTP
# ---------------------------------------------------------------------------


def test_start_stop_lifecycle_and_status_endpoints(tmp_path: Path):
    config = make_config(
        tmp_path,
        cameras={
            "exclude": ["cam_b"],
            "overrides": {"ghost": {"enabled": True}},
        },
    )
    detector, _backend = make_detector(tmp_path, config)
    inventory = FakeInventory(
        [AdapterCamera("cam_a", "Front Gate"), AdapterCamera("cam_b", "Back Yard")]
    )
    fleet = FakeWorkerFleet()
    service = VisionService(
        config,
        root=tmp_path,
        detector=detector,
        inventory_provider=inventory,  # type: ignore[arg-type]
        capture_worker_factory=fleet,
        api_key=SECRET,
        control_tick_s=60.0,
    )
    assert service.state == "stopped"
    assert service.started is False

    service.start()
    assert service.started is True
    assert service.state == "running"
    assert service.running is True
    assert service.worker_ids() == ("cam_a",)
    assert service.pipeline.camera_ids == ("cam_a",)
    assert inventory.refreshes == 1
    worker = fleet.latest("cam_a")
    assert worker.alive is True
    assert worker.source.redacted_url == "rtsp://127.0.0.1:8554/cam_a"
    assert service.status_port is not None and service.status_port > 0

    base = f"http://127.0.0.1:{service.status_port}"
    status_code, payload = http_json(f"{base}/status")
    assert status_code == 200
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["status"] == "ok"
    assert payload["state"] == "running"
    assert payload["config_sha256"] == config.sha256()
    assert payload["detector"]["ready"] is True
    assert payload["capture"]["alive"] == 1
    assert payload["capture"]["workers"]["cam_a"]["alive"] is True
    assert payload["selection"]["enabled"] == ["cam_a"]
    assert payload["selection"]["skipped"] == ["cam_b"]
    assert payload["inventory"]["source"] == "fake"
    assert payload["pipeline"]["cameras"]["cam_a"]["detection_fps"] == 5.0
    assert payload["status_http"]["port"] == service.status_port
    assert any("ghost" in warning for warning in payload["warnings"])
    status_text = json.dumps(payload)
    assert SECRET not in status_text
    assert "rtsp://" not in status_text
    assert "password" not in status_text.lower()

    health_code, health = http_json(f"{base}/health")
    assert health_code == 200
    assert health == {
        "status": "ok",
        "state": "running",
        "detector_ready": True,
    }

    # Inventory degraded -> service degraded, health stays 200 with status.
    inventory.degraded = True
    health_code, health = http_json(f"{base}/health")
    assert health_code == 200
    assert health["state"] == "degraded"
    assert service.state == "degraded"
    inventory.degraded = False
    assert service.state == "running"

    assert http_json(f"{base}/nope")[0] == 404
    assert http_json(f"{base}/status", method="POST")[0] == 405
    assert http_json(f"{base}/status", method="DELETE")[0] == 405

    service.stop()
    assert service.state == "stopped"
    assert service.started is True
    assert service.dispatcher.snapshot()["closed"] is True
    assert worker.stopped is True
    assert service.pipeline.camera_ids == ()
    with pytest.raises(Exception):
        urllib.request.urlopen(f"{base}/status", timeout=0.5)
    # Snapshot still works after shutdown (for post-mortem inspection).
    stopped = service.status_snapshot()
    assert stopped["state"] == "stopped"
    assert stopped["capture"]["workers"] == {}

    # Idempotent stop and no restart.
    service.stop()
    with pytest.raises(ServiceError, match="already been started"):
        service.start()


def test_detector_failure_degrades_then_recovers(tmp_path: Path):
    config = make_config(tmp_path)
    detector, backend = make_detector(tmp_path, config, fail_load=True)
    inventory = FakeInventory([AdapterCamera("cam_a", "A")])
    fleet = FakeWorkerFleet()
    service = VisionService(
        config,
        root=tmp_path,
        detector=detector,
        inventory_provider=inventory,  # type: ignore[arg-type]
        capture_worker_factory=fleet,
        telemetry_writer=None,
        status_enabled=False,
        control_tick_s=0.01,
        detector_retry_interval_s=0.05,
    )
    service.start()
    assert service.state == "degraded"
    assert detector.ready is False
    snapshot = service.status_snapshot()
    assert snapshot["state"] == "degraded"
    assert snapshot["detector"]["ready"] is False
    assert snapshot["detector"]["last_error"]
    attempts = service._detector_attempts
    assert attempts >= 1

    backend._fail_load = False  # simulate the model becoming available
    wait_until(lambda: service.state == "running", timeout=3.0)
    assert detector.ready is True
    assert service._detector_attempts > attempts
    assert service.status_snapshot()["detector"]["last_error"] is None
    wait_until(
        lambda: service._inference_thread is not None
        and service._inference_thread.is_alive(),
        timeout=1.0,
    )
    # Workers were started even while the detector was loading.
    assert fleet.latest("cam_a").alive is True
    service.stop()
    assert service.state == "stopped"
    assert service._inference_thread is None


def test_run_forever_stops_on_event(tmp_path: Path):
    config = make_config(tmp_path)
    detector, _backend = make_detector(tmp_path, config)
    service = VisionService(
        config,
        root=tmp_path,
        detector=detector,
        inventory_provider=FakeInventory([AdapterCamera("cam_a", "A")]),  # type: ignore[arg-type]
        capture_worker_factory=FakeWorkerFleet(),
        status_enabled=False,
        control_tick_s=60.0,
    )
    stop_event = threading.Event()
    thread = threading.Thread(
        target=service.run_forever, kwargs={"stop_event": stop_event}, daemon=True
    )
    thread.start()
    wait_until(lambda: service.state == "running", timeout=3.0)
    stop_event.set()
    thread.join(timeout=5.0)
    assert not thread.is_alive()
    assert service.state == "stopped"


def test_start_failure_rolls_back(tmp_path: Path):
    blocker = tmp_path / "blocked-path"
    blocker.write_text("a file where a log directory would be", encoding="utf-8")
    config = make_config(
        tmp_path,
        telemetry={"log_path": str(blocker / "telemetry.jsonl")},
    )
    detector, _backend = make_detector(tmp_path, config)
    fleet = FakeWorkerFleet()
    service = VisionService(
        config,
        root=tmp_path,
        detector=detector,
        inventory_provider=FakeInventory([AdapterCamera("cam_a", "A")]),  # type: ignore[arg-type]
        capture_worker_factory=fleet,
        status_enabled=False,
        control_tick_s=60.0,
    )
    with pytest.raises(ServiceError, match="failed to start vision service"):
        service.start()
    assert service.state == "stopped"
    assert service.dispatcher.snapshot()["closed"] is True
    assert fleet.created == []


# ---------------------------------------------------------------------------
# Reconcile
# ---------------------------------------------------------------------------


def test_reconcile_add_remove_restart_replace_and_failures(tmp_path: Path):
    base_cameras = {
        "include": [],
        "exclude": ["cam_b"],
        "overrides": {"ghost": {"enabled": True}},
    }
    config = make_config(tmp_path, cameras=base_cameras)
    detector, _backend = make_detector(tmp_path, config)
    inventory = FakeInventory(
        [
            AdapterCamera("cam_a", "A"),
            AdapterCamera("cam_b", "B"),
            AdapterCamera("cam_c", "C"),
        ]
    )
    fleet = FakeWorkerFleet()
    service = VisionService(
        config,
        root=tmp_path,
        detector=detector,
        inventory_provider=inventory,  # type: ignore[arg-type]
        capture_worker_factory=fleet,
        status_enabled=False,
        control_tick_s=60.0,
    )
    service.start()
    assert service.worker_ids() == ("cam_a", "cam_c")
    assert service.pipeline.camera_ids == ("cam_a", "cam_c")
    assert any("ghost" in warning for warning in service.status_snapshot()["warnings"])

    # A dead worker is restarted without restarting healthy cameras.
    old_a = fleet.latest("cam_a")
    old_a.alive = False
    summary = service.reconcile()
    assert summary["restarted"] == ["cam_a"]
    assert summary["added"] == [] and summary["removed"] == []
    assert old_a.stopped is True
    new_a = fleet.latest("cam_a")
    assert new_a is not old_a and new_a.alive is True
    assert service.state == "running"
    assert fleet.latest("cam_c").alive is True

    # Changing camera settings restarts that camera's pipeline/worker.
    raw = copy.deepcopy(DEFAULT_CONFIG)
    raw["runtime"]["status_port"] = config.runtime.status_port
    raw["cameras"] = {
        **raw["cameras"],
        "exclude": ["cam_b"],
        "overrides": {
            "cam_a": {"detection_fps": 9, "source": "main"},
            "ghost": {"enabled": True},
        },
    }
    changed = parse_config(raw)
    # The service loads config once at startup; simulate a future reload by
    # swapping both held config references.
    service._config = changed
    service._pipeline._config = changed
    summary = service.reconcile()
    assert summary["replaced"] == ["cam_a"]
    assert summary["added"] == [] and summary["removed"] == []
    replaced = fleet.latest("cam_a")
    assert replaced is not new_a and replaced.alive is True
    assert replaced.source.source == FrameSource.MAIN
    assert replaced.source.redacted_url.endswith("/cam_a_main")
    assert service.pipeline.camera("cam_a").preferred_source == FrameSource.MAIN
    assert service.pipeline.camera("cam_a").detection_fps == 9.0
    assert replaced.source.stats_snapshot()["source"] == "main"

    # Removing a camera from the inventory stops and unregisters it.
    inventory.cameras = (AdapterCamera("cam_a", "A"), AdapterCamera("cam_b", "B"))
    summary = service.reconcile()
    assert summary["removed"] == ["cam_c"]
    assert fleet.latest("cam_c").stopped is True
    assert service.worker_ids() == ("cam_a",)

    # Re-enabling cam_b via config adds it.
    raw["cameras"] = {**raw["cameras"], "exclude": []}
    service._config = parse_config(raw)
    summary = service.reconcile()
    assert summary["added"] == ["cam_b"]
    assert service.worker_ids() == ("cam_a", "cam_b")

    # A capture worker that fails to start is reported and later retried.
    inventory.cameras = tuple(inventory.cameras) + (AdapterCamera("cam_d", "D"),)
    fleet.fail_cameras.add("cam_d")
    summary = service.reconcile()
    assert "cam_d" not in summary["added"]
    assert "cam_d" not in service.worker_ids()
    assert "cam_d" not in service.pipeline.camera_ids
    snapshot = service.status_snapshot()
    assert service.state == "degraded"
    assert "cam_d" in snapshot["capture"]["errors"]
    assert any("cam_d" in warning for warning in snapshot["warnings"])

    summary = service.reconcile()
    assert "cam_d" in summary["added"]
    assert service.state == "running"
    assert service.status_snapshot()["capture"]["errors"] == {}

    # Disabling everything removes all workers and pipeline cameras.
    raw["cameras"] = {
        **raw["cameras"],
        "defaults": {**raw["cameras"]["defaults"], "enabled": False},
        "overrides": {},
    }
    service._config = parse_config(raw)
    summary = service.reconcile()
    assert sorted(summary["removed"]) == ["cam_a", "cam_b", "cam_d"]
    assert service.worker_ids() == ()
    assert service.pipeline.camera_ids == ()
    service.stop()
    assert service.state == "stopped"


def test_reconcile_invalid_mediamtx_base_warns_and_warnings_bounded(tmp_path: Path):
    config = make_config(
        tmp_path,
        runtime={"mediamtx_rtsp_base": "http://127.0.0.1:8554"},
    )
    detector, _backend = make_detector(tmp_path, config)
    fleet = FakeWorkerFleet()
    service = VisionService(
        config,
        root=tmp_path,
        detector=detector,
        inventory_provider=FakeInventory([AdapterCamera("cam_a", "A")]),  # type: ignore[arg-type]
        capture_worker_factory=fleet,
        status_enabled=False,
        control_tick_s=60.0,
    )
    service.start()
    snapshot = service.status_snapshot()
    assert service.worker_ids() == ()
    assert service.pipeline.camera_ids == ()
    assert service.state == "degraded"
    assert "cam_a" in snapshot["capture"]["errors"]
    assert any("mediamtx_rtsp_base" in warning for warning in snapshot["warnings"])
    assert fleet.created == []

    for index in range(100):
        service._add_warning_locked(f"warning-{index}")
    warnings = service.status_snapshot()["warnings"]
    operational = [w for w in warnings if w.startswith("warning-")]
    assert len(operational) == 64
    assert "warning-99" in operational and "warning-0" not in operational
    service.stop()


# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------


def test_telemetry_samples_and_loop_writes_jsonl(tmp_path: Path):
    config = make_config(tmp_path, telemetry={"log_interval_s": 0.1})
    detector, _backend = make_detector(tmp_path, config)
    fleet = FakeWorkerFleet()
    vram = FakeVramProvider(VramSample(used_mb=2048, total_mb=8192))
    service = VisionService(
        config,
        root=tmp_path,
        detector=detector,
        inventory_provider=FakeInventory([AdapterCamera("cam_a", "A")]),  # type: ignore[arg-type]
        capture_worker_factory=fleet,
        vram_provider=vram,
        status_enabled=False,
        control_tick_s=60.0,
        api_key=SECRET,
    )
    with pytest.raises(ServiceError, match="not started"):
        service.write_telemetry_sample()

    service.start()
    sample = service.write_telemetry_sample()
    assert sample["service_state"] == "running"
    assert sample["detector_ready"] is True
    assert sample["cameras"] == {
        "configured": 1,
        "alive": 1,
        "enabled": ["cam_a"],
    }
    assert sample["events"]["depth"] == 0
    assert "written" in sample["events"] and "dropped" in sample["events"]
    assert sample["vram"] == {"used_mb": 2048, "total_mb": 8192, "peak_mb": None}
    assert "metrics" in sample and "disk" in sample
    assert isinstance(sample["ts"], float)

    log_path = tmp_path / "logs/vision/telemetry.jsonl"
    wait_until(lambda: log_path.is_file() and len(list(iter_jsonl(log_path))) >= 2)
    records = list(iter_jsonl(log_path))
    assert all(record["service_state"] == "running" for record in records)
    assert any(record["vram"]["used_mb"] == 2048 for record in records)
    raw_text = log_path.read_text(encoding="utf-8")
    assert SECRET not in raw_text
    service.stop()
    with pytest.raises(ServiceError, match="not started"):
        service.write_telemetry_sample()


# ---------------------------------------------------------------------------
# End-to-end with real CaptureWorker + scripted reader (no GPU/NVR)
# ---------------------------------------------------------------------------


def test_capture_to_tracking_event_integration(tmp_path: Path):
    config = make_config(tmp_path)
    detector, _backend = make_detector(tmp_path, config, results=person_results)
    inventory = FakeInventory([AdapterCamera("cam_a", "Front Gate")])
    shared = SharedFrames(total=40)
    fleet = FakeWorkerFleet()
    service = VisionService(
        config,
        root=tmp_path,
        detector=detector,
        inventory_provider=inventory,  # type: ignore[arg-type]
        reader_factory=lambda: ScriptedStream(shared),
        capture_worker_factory=lambda source: CaptureWorker(source, join_timeout_s=0.5),
        reconnect_policy=ReconnectPolicy(initial_backoff_s=0.01, max_backoff_s=0.02),
        control_tick_s=60.0,
    )
    service.start()
    events_path = tmp_path / "data/vision/events/events.jsonl"
    wait_until(
        lambda: events_path.is_file()
        and any(
            record.get("event_type") == "tracked_detection"
            for record in iter_jsonl(events_path)
        ),
        timeout=6.0,
    )
    records = list(iter_jsonl(events_path))
    tracked = [r for r in records if r.get("event_type") == "tracked_detection"]
    assert tracked, records
    event = tracked[0]
    assert event["camera_id"] == "cam_a"
    assert event["data"]["label"] == "person"
    assert event["data"]["kind"] == "person"
    assert event["data"]["track_id"] >= 1

    base = f"http://127.0.0.1:{service.status_port}"
    code, payload = http_json(f"{base}/status")
    assert code == 200
    assert payload["pipeline"]["cameras"]["cam_a"]["frames_processed"] >= 1
    assert payload["capture"]["workers"]["cam_a"]["alive"] is True
    assert payload["capture"]["workers"]["cam_a"]["stats"]["frames"] >= 1
    assert "rtsp://" not in json.dumps(payload)

    service.stop()
    assert service.state == "stopped"
    assert service.worker_ids() == ()
    assert service.pipeline.camera_ids == ()
    # Telemetry thread wrote at least no errors; normal stop is clean.
    final = service.status_snapshot()
    assert final["state"] == "stopped"
