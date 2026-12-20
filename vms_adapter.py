"""VMS-facing adapter bridge — Stage 2 implementation.

Responsibilities (see ``docs/vision-pipeline/10-vms-integration.md``):

1. **Discover cameras** from the existing Node adapter
   (``GET {adapter_url}/api/cameras``). Only ``kind == "nvr"`` cameras with
   ``streams.sub``/``streams.main`` are kept; embed cameras are skipped. The
   optional API key is read from the environment
   (``VISION_ADAPTER_API_KEY`` then ``ADAPTER_API_KEY``) and sent as
   ``Authorization: Bearer <key>``; it is never logged or cached.
2. **Cache the last known inventory** at ``<data_root>/cache/cameras.json``
   using an atomic write. If the adapter is unreachable at startup or during a
   refresh, the cached inventory is used and status reports ``degraded``.
3. **Resolve MediaMTX RTSP URLs** without touching the NVR:
   ``rtsp://<host>:<port>/<camera-id>`` for the sub stream and
   ``rtsp://<host>:<port>/<camera-id>_main`` for the main stream. The base URL
   must not contain credentials, a path, query, or fragment; camera ids are
   validated against a strict allowlist pattern before URL construction.
4. **Select cameras** from the inventory + ``config/vision.yaml`` include /
   exclude / defaults / per-camera overrides, reporting unknown include or
   override ids as warnings instead of silently ignoring them.

The existing adapter code, MediaMTX paths, web UI, and compose file are not
modified. No credentials are ever persisted, logged, or returned in status.
This module uses only the standard library (``urllib.request``).
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from vms_vision.config import CamerasConfig, VisionConfig
from vms_vision.contracts import FrameSource
from vms_vision.frame_sources import redact_url
from vms_vision.retention import atomic_write_text

__all__ = [
    "AdapterCamera",
    "AdapterError",
    "CameraInventoryProvider",
    "CameraSelection",
    "fetch_cameras",
    "inventory_cache_path",
    "parse_cameras_payload",
    "read_inventory_cache",
    "resolve_api_key",
    "resolve_mediamtx_url",
    "select_cameras",
    "validate_camera_id",
    "write_inventory_cache",
]

_CAMERA_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_CACHE_SCHEMA_VERSION = 1


class AdapterError(RuntimeError):
    """Raised for adapter discovery/cache configuration errors."""


def validate_camera_id(camera_id: str) -> str:
    """Validate a camera id before using it in paths or RTSP URLs."""

    if not isinstance(camera_id, str) or not camera_id.strip():
        raise AdapterError("camera_id must be a non-empty string")
    value = camera_id.strip()
    if not _CAMERA_ID_RE.match(value):
        raise AdapterError(
            "camera_id may contain only letters, digits, '.', '_' and '-', "
            f"and must start with a letter or digit; got {camera_id!r}"
        )
    return value


@dataclass(frozen=True, slots=True)
class AdapterCamera:
    """Normalized camera record discovered from the adapter inventory."""

    camera_id: str
    name: str
    group: str | None = None
    online: bool | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "camera_id", validate_camera_id(self.camera_id))
        if not isinstance(self.name, str) or not self.name.strip():
            raise AdapterError("camera name must be a non-empty string")
        object.__setattr__(self, "name", self.name.strip())
        if self.group is not None:
            if not isinstance(self.group, str):
                raise AdapterError("camera group must be a string or None")
            cleaned = self.group.strip()
            object.__setattr__(self, "group", cleaned or None)
        if self.online is not None and not isinstance(self.online, bool):
            raise AdapterError("camera online must be a bool or None")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.camera_id,
            "name": self.name,
            "group": self.group,
            "online": self.online,
        }

    @classmethod
    def from_cache_dict(cls, payload: Any) -> "AdapterCamera":
        if not isinstance(payload, Mapping):
            raise AdapterError("cached camera entry must be a mapping")
        camera_id = payload.get("id")
        name = payload.get("name")
        group = payload.get("group")
        online = payload.get("online")
        if not isinstance(camera_id, str) or not isinstance(name, str):
            raise AdapterError("cached camera entry requires string 'id' and 'name'")
        if online is not None and not isinstance(online, bool):
            online = None
        if group is not None and not isinstance(group, str):
            group = None
        return cls(camera_id=camera_id, name=name, group=group, online=online)


def resolve_api_key(env: Mapping[str, str] | None = None) -> str | None:
    """Read the optional adapter API key from the environment (never logged)."""

    values = os.environ if env is None else env
    for name in ("VISION_ADAPTER_API_KEY", "ADAPTER_API_KEY"):
        raw = values.get(name)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return None


def _validate_http_url(url: str, *, name: str = "adapter_url") -> str:
    if not isinstance(url, str) or not url.strip():
        raise AdapterError(f"{name} must be a non-empty URL")
    cleaned = url.strip()
    try:
        parts = urlsplit(cleaned)
        _ = parts.port
    except ValueError as exc:
        raise AdapterError(f"{name} is not a valid URL") from exc
    if parts.scheme not in ("http", "https"):
        raise AdapterError(f"{name} must start with http:// or https://")
    if not parts.hostname:
        raise AdapterError(f"{name} must include a host")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise AdapterError(f"{name} must not contain credentials")
    if parts.query or parts.fragment:
        raise AdapterError(f"{name} must not include a query or fragment")
    return cleaned.rstrip("/")


def parse_cameras_payload(payload: Any) -> list[AdapterCamera]:
    """Parse the adapter ``/api/cameras`` response into normalized cameras.

    Only ``kind == "nvr"`` entries with non-null ``streams`` (sub and main) are
    kept. Embed cameras are skipped silently. Malformed nvr entries fail loudly
    so the provider can fall back to its cache instead of running with a
    partial inventory.
    """

    if not isinstance(payload, Mapping):
        raise AdapterError("adapter response must be a JSON object")
    items = payload.get("cameras")
    if not isinstance(items, list):
        raise AdapterError("adapter response is missing a 'cameras' list")
    cameras: list[AdapterCamera] = []
    seen: set[str] = set()
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise AdapterError(f"cameras[{index}] must be an object")
        kind = item.get("kind")
        if kind == "embed":
            continue
        if kind != "nvr":
            raise AdapterError(
                f"cameras[{index}] has unsupported kind {kind!r}; expected 'nvr'"
            )
        streams = item.get("streams")
        if not isinstance(streams, Mapping):
            raise AdapterError(f"cameras[{index}] has no streams object")
        for stream_name in ("sub", "main"):
            if not isinstance(streams.get(stream_name), Mapping):
                raise AdapterError(
                    f"cameras[{index}].streams.{stream_name} is required"
                )
        raw_id = item.get("id")
        if not isinstance(raw_id, str):
            raise AdapterError(f"cameras[{index}].id must be a string")
        camera_id = validate_camera_id(raw_id)
        if camera_id in seen:
            raise AdapterError(f"duplicate camera id {camera_id!r} in adapter response")
        seen.add(camera_id)
        raw_name = item.get("name")
        name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else camera_id
        raw_group = item.get("group")
        group = raw_group.strip() if isinstance(raw_group, str) and raw_group.strip() else None
        status = item.get("status")
        online: bool | None = None
        if isinstance(status, Mapping) and isinstance(status.get("online"), bool):
            online = bool(status["online"])
        cameras.append(
            AdapterCamera(camera_id=camera_id, name=name, group=group, online=online)
        )
    return cameras


def fetch_cameras(
    adapter_url: str,
    *,
    api_key: str | None = None,
    timeout_s: float = 5.0,
    opener: Callable[..., Any] | None = None,
) -> list[AdapterCamera]:
    """Fetch and normalize the camera inventory from the Node adapter."""

    base = _validate_http_url(adapter_url)
    if not isinstance(timeout_s, (int, float)) or isinstance(timeout_s, bool) or timeout_s <= 0:
        raise AdapterError("timeout_s must be > 0")
    url = f"{base}/api/cameras"
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, headers=headers, method="GET")
    open_fn = urllib.request.urlopen if opener is None else opener
    try:
        response = open_fn(request, timeout=float(timeout_s))
        try:
            raw = response.read()
            status = getattr(response, "status", 200)
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()
    except AdapterError:
        raise
    except urllib.error.HTTPError as exc:
        code = getattr(exc, "code", None)
        if isinstance(code, int):
            raise AdapterError(f"adapter /api/cameras returned HTTP {code}") from exc
        raise AdapterError(
            f"adapter request failed: {type(exc).__name__}: {redact_url(str(exc))}"
        ) from exc
    except Exception as exc:
        raise AdapterError(
            f"adapter request failed: {type(exc).__name__}: {redact_url(str(exc))}"
        ) from exc
    if status != 200:
        raise AdapterError(f"adapter /api/cameras returned HTTP {status}")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AdapterError(
            f"adapter /api/cameras returned invalid JSON: {type(exc).__name__}"
        ) from exc
    return parse_cameras_payload(payload)


# ---------------------------------------------------------------------------
# Inventory cache
# ---------------------------------------------------------------------------


def inventory_cache_path(config: VisionConfig, root: str | Path = ".") -> Path:
    raw = Path(config.paths.data_root)
    if not raw.is_absolute():
        raw = Path(root) / raw
    return raw / "cache" / "cameras.json"


def write_inventory_cache(
    path: str | Path, cameras: Sequence[AdapterCamera], *, fetched_at_wall: float | None = None
) -> Path:
    """Atomically persist the normalized inventory (no URLs or credentials)."""

    payload = {
        "schema_version": _CACHE_SCHEMA_VERSION,
        "fetched_at_wall": time.time() if fetched_at_wall is None else float(fetched_at_wall),
        "cameras": [camera.to_dict() for camera in cameras],
    }
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    return atomic_write_text(path, text)


def read_inventory_cache(path: str | Path) -> list[AdapterCamera] | None:
    """Read the cached inventory, returning ``None`` if missing or invalid."""

    cache_path = Path(path)
    if not cache_path.is_file():
        return None
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            return None
        if payload.get("schema_version") != _CACHE_SCHEMA_VERSION:
            return None
        items = payload.get("cameras")
        if not isinstance(items, list):
            return None
        return [AdapterCamera.from_cache_dict(item) for item in items]
    except (OSError, ValueError, AdapterError, json.JSONDecodeError):
        return None


class CameraInventoryProvider:
    """Refreshable camera inventory with adapter-down cache fallback."""

    def __init__(
        self,
        config: VisionConfig,
        *,
        api_key: str | None = None,
        root: str | Path = ".",
        opener: Callable[..., Any] | None = None,
        clock: Callable[[], float] = time.time,
        fetched_at_wall: float | None = None,
        timeout_s: float = 5.0,
    ) -> None:
        if not isinstance(config, VisionConfig):
            raise AdapterError("config must be a VisionConfig")
        if float(config.runtime.camera_poll_seconds) < 0:
            raise AdapterError("camera_poll_seconds must be >= 0")
        self._adapter_url = config.runtime.adapter_url
        self._poll_interval_s = float(config.runtime.camera_poll_seconds)
        self._timeout_s = float(timeout_s)
        self._api_key = api_key if api_key is not None else resolve_api_key()
        self._root = Path(root)
        self._cache_path = inventory_cache_path(config, root)
        self._opener = opener
        self._clock = clock
        self._fetched_at_wall = fetched_at_wall
        self._cameras: tuple[AdapterCamera, ...] = ()
        self._source = "none"
        self._degraded = True
        self._last_error: str | None = None
        self._cache_error: str | None = None
        self._attempts = 0
        self._errors = 0
        self._last_refresh_monotonic: float | None = None
        self._last_refresh_wall: float | None = None
        self._loaded_cache = False

    @property
    def cache_path(self) -> Path:
        return self._cache_path

    @property
    def cameras(self) -> tuple[AdapterCamera, ...]:
        return self._cameras

    @property
    def source(self) -> str:
        return self._source

    @property
    def degraded(self) -> bool:
        return self._degraded

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def cache_error(self) -> str | None:
        return self._cache_error

    @property
    def attempts(self) -> int:
        return self._attempts

    @property
    def errors(self) -> int:
        return self._errors

    def _load_cache(self) -> bool:
        cached = read_inventory_cache(self._cache_path)
        self._loaded_cache = True
        if cached is None:
            return False
        self._cameras = tuple(cached)
        self._source = "cache"
        return True

    def refresh(self, *, clock: Callable[[], float] | None = None) -> bool:
        """Fetch the inventory; on failure fall back to the cached copy.

        Returns ``True`` when the adapter answered and the inventory is fresh.
        """

        now_mono = float(clock()) if clock is not None else time.monotonic()
        self._attempts += 1
        try:
            cameras = fetch_cameras(
                self._adapter_url,
                api_key=self._api_key,
                timeout_s=self._timeout_s,
                opener=self._opener,
            )
        except AdapterError as exc:
            self._errors += 1
            self._last_error = redact_url(str(exc))
            self._degraded = True
            if not self._cameras:
                if not self._load_cache():
                    self._cameras = ()
                    self._source = "none"
            self._last_refresh_monotonic = now_mono
            self._last_refresh_wall = self._clock()
            return False
        self._cameras = tuple(cameras)
        self._source = "adapter"
        self._degraded = False
        self._last_error = None
        self._last_refresh_monotonic = now_mono
        self._last_refresh_wall = self._clock()
        try:
            write_inventory_cache(
                self._cache_path,
                self._cameras,
                fetched_at_wall=self._fetched_at_wall,
            )
            self._cache_error = None
        except Exception as exc:
            self._cache_error = f"{type(exc).__name__}: {redact_url(str(exc))}"
        return True

    def refresh_if_due(self, now_monotonic: float | None = None) -> bool:
        """Refresh when the poll interval elapsed or no attempt was made yet."""

        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        last = self._last_refresh_monotonic
        if last is not None and now - last < self._poll_interval_s:
            return False
        self.refresh(clock=lambda: now)
        return True

    def camera_ids(self) -> tuple[str, ...]:
        return tuple(camera.camera_id for camera in self._cameras)

    def snapshot(self) -> dict[str, Any]:
        return {
            "source": self._source,
            "degraded": self._degraded,
            "cache_path": str(self._cache_path),
            "cache_error": self._cache_error,
            "attempts": self._attempts,
            "errors": self._errors,
            "last_error": self._last_error,
            "last_refresh_wall": self._last_refresh_wall,
            "poll_interval_s": self._poll_interval_s,
            "cameras": [camera.to_dict() for camera in self._cameras],
        }


# ---------------------------------------------------------------------------
# MediaMTX RTSP URLs
# ---------------------------------------------------------------------------


def _validate_rtsp_base(base: str) -> str:
    if not isinstance(base, str) or not base.strip():
        raise AdapterError("mediamtx_rtsp_base must be a non-empty URL")
    cleaned = base.strip()
    try:
        parts = urlsplit(cleaned)
        _ = parts.port
    except ValueError as exc:
        raise AdapterError("mediamtx_rtsp_base is not a valid URL") from exc
    if parts.scheme not in ("rtsp", "rtsps"):
        raise AdapterError("mediamtx_rtsp_base must start with rtsp:// or rtsps://")
    if not parts.hostname:
        raise AdapterError("mediamtx_rtsp_base must include a host")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise AdapterError("mediamtx_rtsp_base must not contain credentials")
    if parts.query or parts.fragment:
        raise AdapterError("mediamtx_rtsp_base must not include a query or fragment")
    if parts.path not in ("", "/"):
        raise AdapterError("mediamtx_rtsp_base must not include a path")
    return urlunsplit((parts.scheme, parts.netloc, "", "", "")).rstrip("/")


def resolve_mediamtx_url(base: str, camera_id: str, source: FrameSource | str = FrameSource.SUB) -> str:
    """Build the MediaMTX RTSP URL for ``camera_id`` and ``source``.

    Sub stream: ``<base>/<camera_id>``; main stream: ``<base>/<camera_id>_main``.
    """

    validated_base = _validate_rtsp_base(base)
    cid = validate_camera_id(camera_id)
    try:
        resolved_source = FrameSource(source)
    except ValueError as exc:
        raise AdapterError(
            f"source must be one of {[item.value for item in FrameSource]}, got {source!r}"
        ) from exc
    path = f"/{cid}" if resolved_source is FrameSource.SUB else f"/{cid}_main"
    return f"{validated_base}{path}"


# ---------------------------------------------------------------------------
# Camera selection
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CameraSelection:
    """Result of applying include/exclude/overrides to the inventory."""

    enabled: tuple[str, ...]
    skipped: tuple[str, ...] = ()
    unknown_include: tuple[str, ...] = ()
    unknown_overrides: tuple[str, ...] = ()
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Any]:
        return {
            "enabled": list(self.enabled),
            "skipped": list(self.skipped),
            "unknown_include": list(self.unknown_include),
            "unknown_overrides": list(self.unknown_overrides),
            "warnings": list(self.warnings),
        }


def select_cameras(
    cameras_config: CamerasConfig, inventory: Sequence[AdapterCamera]
) -> CameraSelection:
    """Select enabled cameras using config include/exclude/defaults/overrides.

    Inventory order is preserved. Only ``nvr`` cameras with valid ids should be
    present in ``inventory`` (``fetch_cameras`` guarantees this); entries with
    invalid ids are skipped with a warning so a bad adapter record cannot break
    an entire refresh.
    """

    if not isinstance(cameras_config, CamerasConfig):
        raise AdapterError("cameras_config must be a CamerasConfig")
    valid: list[AdapterCamera] = []
    warnings: list[str] = []
    for index, camera in enumerate(inventory):
        if not isinstance(camera, AdapterCamera):
            warnings.append(f"inventory[{index}] is not an AdapterCamera; skipped")
            continue
        valid.append(camera)
    available = {camera.camera_id for camera in valid}
    include = tuple(cameras_config.include)
    exclude = set(cameras_config.exclude)
    unknown_include = tuple(sorted(set(include) - available))
    unknown_overrides = tuple(
        sorted(camera_id for camera_id in cameras_config.overrides if camera_id not in available)
    )
    for camera_id in unknown_include:
        warnings.append(f"cameras.include references unknown camera {camera_id!r}; ignored")
    for camera_id in unknown_overrides:
        warnings.append(f"cameras.overrides has settings for unknown camera {camera_id!r}; ignored")

    include_set = set(include) if include else None
    enabled: list[str] = []
    skipped: list[str] = []
    for camera in valid:
        camera_id = camera.camera_id
        if include_set is not None and camera_id not in include_set:
            skipped.append(camera_id)
            continue
        if camera_id in exclude:
            skipped.append(camera_id)
            continue
        if not _camera_enabled(cameras_config, camera_id):
            skipped.append(camera_id)
            continue
        enabled.append(camera_id)
    return CameraSelection(
        enabled=tuple(enabled),
        skipped=tuple(skipped),
        unknown_include=unknown_include,
        unknown_overrides=unknown_overrides,
        warnings=tuple(warnings),
    )


def _camera_enabled(cameras_config: CamerasConfig, camera_id: str) -> bool:
    enabled = bool(cameras_config.defaults.enabled)
    override = cameras_config.overrides.get(camera_id)
    if override is not None and override.enabled is not None:
        enabled = bool(override.enabled)
    return enabled
