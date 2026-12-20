"""Telemetry primitives for the vision pipeline.

Stage 1 implementation.

This module provides bounded, dependency-light building blocks:

- :class:`RollingWindow` and :func:`percentile` for latency/VRAM summaries.
- :class:`MetricsRegistry` for counters, gauges, and histograms.
- :class:`JsonlRotatingWriter` for size-bounded JSONL logs.
- VRAM providers (NVML, ``nvidia-smi``, fake/null) so the live service can
  measure **dedicated** GPU memory and tests can run without a GPU.
- Disk/RSS sampling helpers using only the standard library.

No metric collection here touches a camera, model, or OCR engine. See
``docs/vision-pipeline/09-telemetry-and-soak.md``.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import shutil
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol, Sequence

__all__ = [
    "AutoVramProvider",
    "DiskUsage",
    "FakeVramProvider",
    "JsonlRotatingWriter",
    "MetricsRegistry",
    "NvidiaSmiVramProvider",
    "NvmlVramProvider",
    "NullVramProvider",
    "RollingWindow",
    "TelemetrySampler",
    "VramProvider",
    "VramSample",
    "collect_system_metrics",
    "iter_jsonl",
    "percentile",
    "read_disk_usage",
    "read_rss_mb",
]


# ---------------------------------------------------------------------------
# Rolling statistics
# ---------------------------------------------------------------------------


def percentile(values: Sequence[float] | Iterable[float], p: float) -> float | None:
    """Linear-interpolated percentile of ``values`` (``p`` in ``[0, 100]``).

    Returns ``None`` for an empty input. This is intentionally simple and
    deterministic; the soak test uses the same function for its summaries.
    """

    if not 0.0 <= p <= 100.0:
        raise ValueError("p must be between 0 and 100")
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    if len(ordered) == 1:
        return ordered[0]
    rank = (p / 100.0) * (len(ordered) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    weight = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


class RollingWindow:
    """A bounded window of numeric samples with p50/p95/p99 summaries."""

    def __init__(self, maxlen: int = 1024) -> None:
        if not isinstance(maxlen, int) or isinstance(maxlen, bool) or maxlen < 1:
            raise ValueError("maxlen must be a positive integer")
        self._maxlen = maxlen
        self._values: deque[float] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    @property
    def maxlen(self) -> int:
        return self._maxlen

    def add(self, value: float) -> None:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("value must be finite")
        with self._lock:
            self._values.append(number)

    def clear(self) -> None:
        with self._lock:
            self._values.clear()

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._values)

    def values(self) -> tuple[float, ...]:
        with self._lock:
            return tuple(self._values)

    def mean(self) -> float | None:
        values = self.values()
        return sum(values) / len(values) if values else None

    def minimum(self) -> float | None:
        values = self.values()
        return min(values) if values else None

    def maximum(self) -> float | None:
        values = self.values()
        return max(values) if values else None

    def snapshot(self) -> dict[str, Any]:
        values = self.values()
        return {
            "count": len(values),
            "mean": (sum(values) / len(values)) if values else None,
            "min": min(values) if values else None,
            "max": max(values) if values else None,
            "p50": percentile(values, 50.0),
            "p95": percentile(values, 95.0),
            "p99": percentile(values, 99.0),
        }


# ---------------------------------------------------------------------------
# Metrics registry
# ---------------------------------------------------------------------------


class MetricsRegistry:
    """Thread-safe counters, gauges, and bounded histograms.

    Metric names may include labels via ``labels={"camera": "cam1"}``; the
    serialized name is ``name{k=v,...}`` with sorted keys so snapshots are
    stable and easy to diff.
    """

    def __init__(self, *, histogram_maxlen: int = 1024) -> None:
        self._histogram_maxlen = histogram_maxlen
        self._counters: dict[str, float] = {}
        self._gauges: dict[str, float] = {}
        self._histograms: dict[str, RollingWindow] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _name(name: str, labels: Mapping[str, Any] | None) -> str:
        if not name:
            raise ValueError("metric name must be non-empty")
        if not labels:
            return name
        parts = [f"{key}={labels[key]}" for key in sorted(labels)]
        return f"{name}{{{','.join(parts)}}}"

    def inc(
        self,
        name: str,
        value: float = 1.0,
        *,
        labels: Mapping[str, Any] | None = None,
    ) -> None:
        key = self._name(name, labels)
        amount = float(value)
        with self._lock:
            self._counters[key] = self._counters.get(key, 0.0) + amount

    def set_gauge(
        self,
        name: str,
        value: float,
        *,
        labels: Mapping[str, Any] | None = None,
    ) -> None:
        key = self._name(name, labels)
        number = float(value)
        with self._lock:
            self._gauges[key] = number

    def observe(
        self,
        name: str,
        value: float,
        *,
        labels: Mapping[str, Any] | None = None,
    ) -> None:
        key = self._name(name, labels)
        with self._lock:
            window = self._histograms.get(key)
            if window is None:
                window = RollingWindow(self._histogram_maxlen)
                self._histograms[key] = window
        window.add(value)

    def counter_value(
        self, name: str, *, labels: Mapping[str, Any] | None = None
    ) -> float:
        with self._lock:
            return self._counters.get(self._name(name, labels), 0.0)

    def gauge_value(
        self, name: str, *, labels: Mapping[str, Any] | None = None
    ) -> float | None:
        with self._lock:
            return self._gauges.get(self._name(name, labels))

    def histogram_values(
        self, name: str, *, labels: Mapping[str, Any] | None = None
    ) -> tuple[float, ...]:
        with self._lock:
            window = self._histograms.get(self._name(name, labels))
        return window.values() if window is not None else ()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            counters = dict(self._counters)
            gauges = dict(self._gauges)
            histograms = {
                key: window.snapshot() for key, window in self._histograms.items()
            }
        return {
            "counters": counters,
            "gauges": gauges,
            "histograms": histograms,
        }

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()


# ---------------------------------------------------------------------------
# JSONL output
# ---------------------------------------------------------------------------


class JsonlRotatingWriter:
    """Append-only JSONL writer with size rotation and a bounded file count.

    Rotation naming is ``<path>``, ``<path>.1``, ``<path>.2``, ... with
    ``keep_files`` total files (including the current one). Writes are
    serialized with a lock; the writer never buffers more than one line.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        max_bytes: int = 32 * 1024 * 1024,
        keep_files: int = 10,
        fsync: bool = False,
    ) -> None:
        if max_bytes < 1:
            raise ValueError("max_bytes must be >= 1")
        if keep_files < 1:
            raise ValueError("keep_files must be >= 1")
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._max_bytes = max_bytes
        self._keep_files = keep_files
        self._fsync = fsync
        self._lock = threading.Lock()
        self._current_size = (
            self._path.stat().st_size if self._path.exists() else 0
        )
        self._handle = self._path.open("a", encoding="utf-8", newline="\n")

    @property
    def path(self) -> Path:
        return self._path

    @property
    def current_size(self) -> int:
        with self._lock:
            return self._current_size

    def write(self, record: Mapping[str, Any]) -> None:
        line = json.dumps(
            record, ensure_ascii=False, separators=(",", ":"), default=str
        )
        data = (line + "\n").encode("utf-8")
        with self._lock:
            if (
                self._current_size > 0
                and self._current_size + len(data) > self._max_bytes
            ):
                self._rotate_locked()
            self._handle.write(line + "\n")
            self._handle.flush()
            if self._fsync:
                os.fsync(self._handle.fileno())
            self._current_size += len(data)

    def _rotate_locked(self) -> None:
        self._handle.close()
        if self._keep_files <= 1:
            try:
                self._path.unlink()
            except FileNotFoundError:
                pass
        else:
            oldest_suffix = self._keep_files - 1
            oldest = Path(f"{self._path}.{oldest_suffix}")
            try:
                oldest.unlink()
            except FileNotFoundError:
                pass
            for index in range(oldest_suffix - 1, 0, -1):
                source = Path(f"{self._path}.{index}")
                if source.exists():
                    os.replace(source, Path(f"{self._path}.{index + 1}"))
            if self._path.exists():
                os.replace(self._path, Path(f"{self._path}.1"))
        self._handle = self._path.open("a", encoding="utf-8", newline="\n")
        self._current_size = 0

    def close(self) -> None:
        with self._lock:
            if not self._handle.closed:
                self._handle.close()

    def __enter__(self) -> JsonlRotatingWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def iter_jsonl(path: str | Path) -> Iterable[dict[str, Any]]:
    """Yield JSON objects from a JSONL file, skipping blank lines."""

    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"JSONL record in {path} is not an object")
            yield value


# ---------------------------------------------------------------------------
# VRAM / disk / process sampling
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class VramSample:
    used_mb: float
    total_mb: float
    peak_mb: float | None = None

    def __post_init__(self) -> None:
        if self.used_mb < 0 or self.total_mb <= 0:
            raise ValueError("VRAM values must be non-negative and total > 0")
        if self.used_mb > self.total_mb * 1.05:
            raise ValueError("VRAM used exceeds total by more than 5%")

    def as_dict(self) -> dict[str, Any]:
        return {
            "used_mb": self.used_mb,
            "total_mb": self.total_mb,
            "peak_mb": self.peak_mb,
        }


class VramProvider(Protocol):
    def read(self) -> VramSample | None:
        ...


class NullVramProvider:
    """Provider used when no GPU telemetry is available."""

    def read(self) -> VramSample | None:
        return None


class FakeVramProvider:
    """Deterministic provider for tests.

    Accepts either a single sample (returned forever) or a sequence; once the
    sequence is exhausted the last sample is returned.
    """

    def __init__(self, samples: VramSample | Sequence[VramSample]) -> None:
        if isinstance(samples, VramSample):
            self._samples = [samples]
        else:
            self._samples = list(samples)
        if not self._samples:
            raise ValueError("samples must not be empty")
        self._index = 0

    def read(self) -> VramSample | None:
        sample = self._samples[min(self._index, len(self._samples) - 1)]
        self._index += 1
        return sample


class NvmlVramProvider:
    """Dedicated VRAM via NVML (``pynvml``), with no hard dependency."""

    def __init__(self, device_index: int = 0) -> None:
        if device_index < 0:
            raise ValueError("device_index must be >= 0")
        self._device_index = device_index
        self._nvml: Any = None
        self._handle: Any = None
        try:
            import pynvml  # type: ignore[import-not-found]

            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            self._nvml = pynvml
        except Exception:
            self._nvml = None
            self._handle = None

    @property
    def available(self) -> bool:
        return self._nvml is not None

    def read(self) -> VramSample | None:
        if self._nvml is None or self._handle is None:
            return None
        try:
            info = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
            return VramSample(
                used_mb=float(info.used) / (1024.0 * 1024.0),
                total_mb=float(info.total) / (1024.0 * 1024.0),
            )
        except Exception:
            return None

    def close(self) -> None:
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml = None
            self._handle = None


class NvidiaSmiVramProvider:
    """Fallback dedicated-VRAM provider using ``nvidia-smi``."""

    def read(self) -> VramSample | None:
        try:
            completed = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if completed.returncode != 0:
            return None
        line = completed.stdout.strip().splitlines()
        if not line:
            return None
        try:
            used_text, total_text = line[0].split(",")[:2]
            return VramSample(
                used_mb=float(used_text.strip()),
                total_mb=float(total_text.strip()),
            )
        except (ValueError, IndexError):
            return None


class AutoVramProvider:
    """Try NVML first, then ``nvidia-smi``, then return ``None``."""

    def __init__(self, device_index: int = 0) -> None:
        self._nvml = NvmlVramProvider(device_index)
        self._smi = NvidiaSmiVramProvider()

    def read(self) -> VramSample | None:
        sample = self._nvml.read()
        if sample is not None:
            return sample
        return self._smi.read()

    def close(self) -> None:
        self._nvml.close()


@dataclass(frozen=True, slots=True)
class DiskUsage:
    total_bytes: int
    used_bytes: int
    free_bytes: int

    def __post_init__(self) -> None:
        if self.total_bytes < 0 or self.used_bytes < 0 or self.free_bytes < 0:
            raise ValueError("disk values must be non-negative")

    @property
    def total_gb(self) -> float:
        return self.total_bytes / (1024.0**3)

    @property
    def used_gb(self) -> float:
        return self.used_bytes / (1024.0**3)

    @property
    def free_gb(self) -> float:
        return self.free_bytes / (1024.0**3)

    def as_dict(self) -> dict[str, Any]:
        return {
            "total_gb": self.total_gb,
            "used_gb": self.used_gb,
            "free_gb": self.free_gb,
        }


def read_disk_usage(path: str | Path = ".") -> DiskUsage:
    usage = shutil.disk_usage(str(path))
    return DiskUsage(
        total_bytes=int(usage.total),
        used_bytes=int(usage.used),
        free_bytes=int(usage.free),
    )


def _read_rss_mb_windows() -> float | None:
    try:
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            return None
        return float(counters.WorkingSetSize) / (1024.0 * 1024.0)
    except Exception:
        return None


def _read_rss_mb_posix() -> float | None:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except (OSError, ValueError, IndexError):
        return None
    return None


def read_rss_mb() -> float | None:
    """Return the process working set in MiB, or ``None`` if unavailable."""

    if os.name == "nt":
        return _read_rss_mb_windows()
    return _read_rss_mb_posix()


def collect_system_metrics(
    vram_provider: VramProvider | None = None,
    *,
    disk_path: str | Path = ".",
    include_rss: bool = True,
    now: float | None = None,
) -> dict[str, Any]:
    """Collect one system sample suitable for a telemetry JSONL line."""

    result: dict[str, Any] = {"ts": time.time() if now is None else float(now)}
    if include_rss:
        result["rss_mb"] = read_rss_mb()
    try:
        result["disk"] = read_disk_usage(disk_path).as_dict()
    except OSError:
        result["disk"] = None
    if vram_provider is not None:
        sample = vram_provider.read()
        result["vram"] = sample.as_dict() if sample is not None else None
    return result


class TelemetrySampler:
    """Combine registry metrics with system samples.

    The sampler does not own a thread or a writer; the service decides when to
    sample and where to write. This keeps the primitives easy to test.
    """

    def __init__(
        self,
        registry: MetricsRegistry | None = None,
        vram_provider: VramProvider | None = None,
        *,
        disk_path: str | Path = ".",
        include_rss: bool = True,
    ) -> None:
        self.registry = registry if registry is not None else MetricsRegistry()
        self.vram_provider = vram_provider
        self.disk_path = disk_path
        self.include_rss = include_rss

    def sample(self) -> dict[str, Any]:
        payload = collect_system_metrics(
            self.vram_provider,
            disk_path=self.disk_path,
            include_rss=self.include_rss,
        )
        payload["metrics"] = self.registry.snapshot()
        return payload
