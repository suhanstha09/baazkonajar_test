"""Stage 2 vms_adapter tests: discovery, cache fallback, selection, RTSP URLs."""

from __future__ import annotations

import copy
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from vms_adapter import (
    AdapterCamera,
    AdapterError,
    CameraInventoryProvider,
    fetch_cameras,
    inventory_cache_path,
    parse_cameras_payload,
    read_inventory_cache,
    resolve_api_key,
    resolve_mediamtx_url,
    select_cameras,
    validate_camera_id,
    write_inventory_cache,
)
from vms_vision.config import DEFAULT_CONFIG, VisionConfig, parse_config
from vms_vision.contracts import FrameSource


def adapter_camera(cam_id: str, name: str | None = None, *, online: bool | None = True, group: str | None = "g1"):
    return {
        "id": cam_id,
        "name": name or cam_id.replace("_", " ").title(),
        "group": group,
        "kind": "nvr",
        "nvr": "nvr1",
        "nvrName": "Test NVR",
        "streams": {
            "sub": {"rtsp": f"rtsp://10.0.0.5:8554/{cam_id}", "hls": "x", "webrtc": "y", "whep": "z"},
            "main": {"rtsp": f"rtsp://10.0.0.5:8554/{cam_id}_main", "hls": "x", "webrtc": "y", "whep": "z"},
        },
        "status": {"online": online, "readers": 1, "tracks": None},
    }


def embed_camera(cam_id: str = "fleet_01_vehicle_live"):
    return {
        "id": cam_id,
        "name": "Fleet",
        "kind": "embed",
        "embedUrl": "https://example.invalid/live",
        "streams": None,
        "status": {"online": None, "readers": None, "tracks": None},
    }


def base_payload() -> dict:
    return {
        "count": 3,
        "cameras": [
            adapter_camera("cam_a", "Front Gate"),
            embed_camera(),
            adapter_camera("cam_b", "Back Yard", online=False),
        ],
    }


class _Handler(BaseHTTPRequestHandler):
    server_version = "FakeAdapter/1"

    def do_GET(self):  # noqa: N802 - stdlib naming
        server = self.server
        server.requests.append((self.path, self.headers.get("Authorization")))
        status = server.status
        body = server.raw_body if server.raw_body is not None else json.dumps(server.payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):  # noqa: A002 - silence test server
        return


class FakeAdapterServer:
    def __init__(self) -> None:
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.httpd.payload = base_payload()
        self.httpd.raw_body = None
        self.httpd.status = 200
        self.httpd.requests = []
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

    def reset(self) -> None:
        self.httpd.payload = base_payload()
        self.httpd.raw_body = None
        self.httpd.status = 200
        self.httpd.requests.clear()


@pytest.fixture()
def fake_adapter():
    server = FakeAdapterServer().start()
    try:
        yield server
    finally:
        server.stop()


def make_config(adapter_url: str = "http://127.0.0.1:9", **overrides) -> VisionConfig:
    raw = copy.deepcopy(DEFAULT_CONFIG)
    raw["runtime"]["adapter_url"] = adapter_url
    for key, value in overrides.items():
        raw[key] = value
    return parse_config(raw)


def unreachable_url() -> str:
    # Bind an ephemeral port then close it so the connection is refused.
    import socket

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return f"http://127.0.0.1:{port}"


# ---------------------------------------------------------------------------
# Payload parsing / caches
# ---------------------------------------------------------------------------


def test_parse_cameras_payload_filters_embed_and_validates():
    cameras = parse_cameras_payload(base_payload())
    assert [camera.camera_id for camera in cameras] == ["cam_a", "cam_b"]
    assert cameras[0].name == "Front Gate"
    assert cameras[0].group == "g1"
    assert cameras[0].online is True
    assert cameras[1].online is False

    with pytest.raises(AdapterError, match="JSON object"):
        parse_cameras_payload([])
    with pytest.raises(AdapterError, match="cameras"):
        parse_cameras_payload({"count": 0})
    bad = base_payload()
    bad["cameras"][0]["streams"] = {"sub": {}}  # missing main
    with pytest.raises(AdapterError, match="streams.main"):
        parse_cameras_payload(bad)
    bad = base_payload()
    bad["cameras"][0]["kind"] = "other"
    with pytest.raises(AdapterError, match="unsupported kind"):
        parse_cameras_payload(bad)
    bad = base_payload()
    bad["cameras"].append(adapter_camera("cam_a"))
    with pytest.raises(AdapterError, match="duplicate"):
        parse_cameras_payload(bad)
    bad = base_payload()
    bad["cameras"][0]["id"] = "../evil"
    with pytest.raises(AdapterError, match="camera_id"):
        parse_cameras_payload(bad)


def test_validate_camera_id_rules():
    assert validate_camera_id(" hik_05-cam.1 ") == "hik_05-cam.1"
    for bad in ("", "  ", "-leading", "_leading", "has space", "a/b", "a@b", "x" * 129, None):
        with pytest.raises(AdapterError, match="camera_id"):
            validate_camera_id(bad)  # type: ignore[arg-type]


def test_cache_roundtrip_and_corruption(tmp_path: Path):
    path = tmp_path / "cache" / "cameras.json"
    cameras = [AdapterCamera(camera_id="cam_a", name="Front", group="g", online=True)]
    write_inventory_cache(path, cameras, fetched_at_wall=123.0)
    loaded = read_inventory_cache(path)
    assert loaded is not None
    assert [c.camera_id for c in loaded] == ["cam_a"]
    assert loaded[0].online is True
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["fetched_at_wall"] == 123.0
    assert "rtsp" not in path.read_text(encoding="utf-8")
    # No leftover temp files from atomic write.
    assert [item.name for item in path.parent.iterdir()] == ["cameras.json"]

    assert read_inventory_cache(tmp_path / "missing.json") is None
    path.write_text("not json", encoding="utf-8")
    assert read_inventory_cache(path) is None
    path.write_text(json.dumps({"schema_version": 99, "cameras": []}), encoding="utf-8")
    assert read_inventory_cache(path) is None
    path.write_text(json.dumps({"schema_version": 1, "cameras": [{"id": "bad/id", "name": "x"}]}), encoding="utf-8")
    assert read_inventory_cache(path) is None


# ---------------------------------------------------------------------------
# HTTP discovery + provider
# ---------------------------------------------------------------------------


def test_fetch_cameras_http_auth_and_errors(fake_adapter):
    cameras = fetch_cameras(fake_adapter.url, api_key="sekret-key", timeout_s=2.0)
    assert [camera.camera_id for camera in cameras] == ["cam_a", "cam_b"]
    assert fake_adapter.httpd.requests[-1] == ("/api/cameras", "Bearer sekret-key")

    fetch_cameras(fake_adapter.url + "/")
    assert fake_adapter.httpd.requests[-1] == ("/api/cameras", None)

    fake_adapter.httpd.status = 500
    with pytest.raises(AdapterError, match="HTTP 500"):
        fetch_cameras(fake_adapter.url, timeout_s=2.0)
    fake_adapter.httpd.status = 200
    fake_adapter.httpd.raw_body = b"{bad json"
    with pytest.raises(AdapterError, match="invalid JSON"):
        fetch_cameras(fake_adapter.url, timeout_s=2.0)
    fake_adapter.reset()

    dead = unreachable_url()
    with pytest.raises(AdapterError, match="adapter request failed"):
        fetch_cameras(dead, timeout_s=0.5)
    with pytest.raises(AdapterError, match="credentials"):
        fetch_cameras("http://user:pw@127.0.0.1:3002")
    with pytest.raises(AdapterError, match="adapter_url"):
        fetch_cameras("ftp://127.0.0.1:3002")
    with pytest.raises(AdapterError, match="query"):
        fetch_cameras("http://127.0.0.1:3002?x=1")
    with pytest.raises(AdapterError, match="timeout_s"):
        fetch_cameras(fake_adapter.url, timeout_s=0)


def test_inventory_provider_refresh_cache_and_fallback(fake_adapter, tmp_path: Path):
    config = make_config(fake_adapter.url)
    provider = CameraInventoryProvider(config, root=tmp_path, api_key="topsecret")
    assert provider.cache_path == inventory_cache_path(config, tmp_path)
    assert provider.source == "none" and provider.degraded is True

    assert provider.refresh(clock=lambda: 100.0) is True
    assert provider.source == "adapter" and provider.degraded is False
    assert provider.camera_ids() == ("cam_a", "cam_b")
    assert fake_adapter.httpd.requests[-1] == ("/api/cameras", "Bearer topsecret")
    cache_path = provider.cache_path
    assert cache_path.is_file()
    cache_text = cache_path.read_text(encoding="utf-8")
    assert "topsecret" not in cache_text
    assert "rtsp" not in cache_text
    snapshot = provider.snapshot()
    assert snapshot["source"] == "adapter"
    assert snapshot["degraded"] is False
    assert "topsecret" not in json.dumps(snapshot)
    assert "rtsp" not in json.dumps(snapshot)

    # Same provider, adapter down -> stale inventory kept, degraded flagged.
    fake_adapter.httpd.status = 500
    assert provider.refresh(clock=lambda: 200.0) is False
    assert provider.degraded is True
    assert provider.source == "adapter"
    assert provider.camera_ids() == ("cam_a", "cam_b")
    assert provider.errors == 1
    assert "HTTP 500" in (provider.snapshot()["last_error"] or "")

    # New provider, adapter unreachable, cache exists -> cache fallback.
    unreachable = make_config(unreachable_url())
    offline = CameraInventoryProvider(unreachable, root=tmp_path, api_key="topsecret", timeout_s=0.5)
    assert offline.refresh(clock=lambda: 1.0) is False
    assert offline.degraded is True
    assert offline.source == "cache"
    assert offline.camera_ids() == ("cam_a", "cam_b")
    assert "topsecret" not in json.dumps(offline.snapshot())

    # New provider, no cache -> degraded with empty inventory.
    other_root = tmp_path / "empty-root"
    empty = CameraInventoryProvider(unreachable, root=other_root, timeout_s=0.5)
    assert empty.refresh(clock=lambda: 1.0) is False
    assert empty.degraded is True
    assert empty.source == "none"
    assert empty.cameras == ()


def test_inventory_provider_refresh_if_due_and_cache_write_error(fake_adapter, tmp_path: Path):
    config = make_config(fake_adapter.url)
    provider = CameraInventoryProvider(config, root=tmp_path, api_key="k")
    assert provider.refresh_if_due(now_monotonic=0.0) is True
    assert provider.attempts == 1
    assert len(fake_adapter.httpd.requests) == 1
    assert provider.refresh_if_due(now_monotonic=10.0) is False
    assert provider.attempts == 1
    assert provider.refresh_if_due(now_monotonic=30.0) is True
    assert provider.attempts == 2
    assert len(fake_adapter.httpd.requests) == 2

    # Cache write failure must not fail a successful refresh.
    blocking = tmp_path / "blocked"
    blocking.write_text("file where a directory is expected", encoding="utf-8")
    blocked = CameraInventoryProvider(config, root=blocking, api_key="k")
    assert blocked.refresh(clock=lambda: 1.0) is True
    assert blocked.degraded is False
    assert blocked.cache_error is not None and "Error" in blocked.cache_error

    with pytest.raises(AdapterError, match="VisionConfig"):
        CameraInventoryProvider("bad")  # type: ignore[arg-type]


def test_resolve_api_key_env_precedence():
    assert resolve_api_key({}) is None
    assert resolve_api_key({"ADAPTER_API_KEY": "  "}) is None
    assert resolve_api_key({"ADAPTER_API_KEY": "a"}) == "a"
    assert resolve_api_key({"ADAPTER_API_KEY": "a", "VISION_ADAPTER_API_KEY": "v"}) == "v"
    assert resolve_api_key({"VISION_ADAPTER_API_KEY": "  "}) is None


# ---------------------------------------------------------------------------
# RTSP URL resolution
# ---------------------------------------------------------------------------


def test_resolve_mediamtx_url_sub_main_and_validation():
    base = "rtsp://127.0.0.1:8554"
    assert resolve_mediamtx_url(base, "cam_a", "sub") == "rtsp://127.0.0.1:8554/cam_a"
    assert resolve_mediamtx_url(base, "cam_a", "main") == "rtsp://127.0.0.1:8554/cam_a_main"
    assert resolve_mediamtx_url(base + "/", "cam_a", FrameSource.MAIN) == "rtsp://127.0.0.1:8554/cam_a_main"
    assert resolve_mediamtx_url("rtsps://mtx.local:8322", "cam1") == "rtsps://mtx.local:8322/cam1"

    for bad in (
        "rtsp://user:pw@127.0.0.1:8554",
        "rtsp://127.0.0.1:8554/prefix",
        "rtsp://127.0.0.1:8554?x=1",
        "http://127.0.0.1:8554",
        "127.0.0.1:8554",
        "",
        "rtsp://127.0.0.1:notaport",
    ):
        with pytest.raises(AdapterError):
            resolve_mediamtx_url(bad, "cam1", "sub")
    for bad_id in ("../cam", "cam/1", "cam 1", ""):
        with pytest.raises(AdapterError, match="camera_id"):
            resolve_mediamtx_url(base, bad_id, "sub")
    with pytest.raises(AdapterError, match="source"):
        resolve_mediamtx_url(base, "cam1", "hdmi")


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def test_select_cameras_include_exclude_overrides_and_warnings():
    config = make_config()
    inventory = [
        AdapterCamera("cam_a", "A"),
        AdapterCamera("cam_b", "B"),
        AdapterCamera("cam_c", "C"),
    ]

    # Defaults: enabled, exclude list only.
    selection = select_cameras(config.cameras, inventory)
    assert selection.enabled == ("cam_a", "cam_b", "cam_c")
    assert selection.skipped == ()
    assert selection.unknown_overrides == ()
    assert selection.unknown_include == ()

    raw = copy.deepcopy(DEFAULT_CONFIG["cameras"])
    raw["exclude"] = ["cam_b"]
    raw["overrides"] = {"cam_c": {"enabled": False}, "ghost": {"enabled": True}}
    config = make_config(cameras=raw)
    selection = select_cameras(config.cameras, inventory)
    assert selection.enabled == ("cam_a",)
    assert selection.skipped == ("cam_b", "cam_c")
    assert selection.unknown_overrides == ("ghost",)
    assert any("ghost" in warning for warning in selection.warnings)

    raw = copy.deepcopy(DEFAULT_CONFIG["cameras"])
    raw["include"] = ["cam_b", "ghost_cam"]
    raw["overrides"] = {"cam_b": {"enabled": False}}
    config = make_config(cameras=raw)
    selection = select_cameras(config.cameras, inventory)
    assert selection.enabled == ()
    assert selection.skipped == ("cam_a", "cam_b", "cam_c")
    assert selection.unknown_include == ("ghost_cam",)
    assert any("ghost_cam" in warning for warning in selection.warnings)
    payload = selection.as_dict()
    assert payload["enabled"] == [] and payload["unknown_include"] == ["ghost_cam"]

    with pytest.raises(AdapterError, match="CamerasConfig"):
        select_cameras("bad", inventory)  # type: ignore[arg-type]

    # Non-AdapterCamera entries in inventory are skipped with a warning.
    selection = select_cameras(config.cameras, [inventory[0], "not-a-camera"])  # type: ignore[list-item]
    assert selection.enabled == ()
    assert any("not an AdapterCamera" in warning for warning in selection.warnings)
