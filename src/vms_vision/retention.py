"""Disk retention, rotation, and free-space protection.

Stage 1 implementation.

The sweeper enforces per-category size caps and TTLs for vision-owned
artifacts only. It never walks outside a configured category root, never
follows symlinks, and never touches external NVR/clip-recorder files.

Emergency mode (free space below ``emergency_free_bytes``) is reported to the
caller so the runtime can stop non-critical writes; the sweeper also deletes
oldest low-value artifacts first to restore the configured reserve.

See ``docs/vision-pipeline/08-retention-and-storage.md``.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

__all__ = [
    "FileEntry",
    "FreeSpaceGuard",
    "RetentionCategory",
    "RetentionPolicy",
    "RetentionSweeper",
    "SweepResult",
    "atomic_write_bytes",
    "atomic_write_text",
    "prune_empty_dirs",
]


def _is_within(path: str | Path, root: str | Path) -> bool:
    """True if ``path`` is inside ``root`` after resolving symlinks."""

    try:
        candidate = os.path.normcase(os.path.realpath(path))
        boundary = os.path.normcase(os.path.realpath(root))
        return os.path.commonpath([candidate, boundary]) == boundary
    except (OSError, ValueError):
        return False


@dataclass(frozen=True, slots=True)
class RetentionCategory:
    """One vision-owned artifact category with a cap and optional TTL."""

    name: str
    path: Path
    max_bytes: int
    ttl_seconds: float = 0.0
    keep: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("category name must be a non-empty string")
        object.__setattr__(self, "path", Path(self.path))
        if self.max_bytes < 0:
            raise ValueError("max_bytes must be >= 0")
        if self.ttl_seconds < 0:
            raise ValueError("ttl_seconds must be >= 0")


@dataclass(frozen=True, slots=True)
class RetentionPolicy:
    """Categories, reserve thresholds, and deletion order."""

    data_root: Path
    categories: tuple[RetentionCategory, ...]
    min_free_bytes: int
    emergency_free_bytes: int
    max_deletes_per_sweep: int = 500
    enabled: bool = True
    deletion_order: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "data_root", Path(self.data_root))
        if self.min_free_bytes < 0 or self.emergency_free_bytes < 0:
            raise ValueError("free-space thresholds must be >= 0")
        if self.emergency_free_bytes > self.min_free_bytes:
            raise ValueError(
                "emergency_free_bytes must be <= min_free_bytes"
            )
        if self.max_deletes_per_sweep < 1:
            raise ValueError("max_deletes_per_sweep must be >= 1")
        if not self.categories:
            raise ValueError("at least one retention category is required")
        names = [category.name for category in self.categories]
        if len(names) != len(set(names)):
            raise ValueError("retention category names must be unique")
        if not self.deletion_order:
            preferred = ("crops", "plates", "logs", "events", "datasets", "runs")
            order = [name for name in preferred if name in names]
            order.extend(name for name in names if name not in order)
            object.__setattr__(self, "deletion_order", tuple(order))
        else:
            unknown = sorted(set(self.deletion_order) - set(names))
            if unknown:
                raise ValueError(
                    f"deletion_order contains unknown category names: {unknown}"
                )
            missing = sorted(set(names) - set(self.deletion_order))
            if missing:
                raise ValueError(
                    f"deletion_order is missing category names: {missing}"
                )

    @property
    def categories_by_name(self) -> dict[str, RetentionCategory]:
        return {category.name: category for category in self.categories}


@dataclass(frozen=True, slots=True)
class FileEntry:
    path: Path
    size: int
    mtime: float


@dataclass(slots=True)
class SweepResult:
    """Outcome of one retention sweep (serializable for telemetry)."""

    emergency: bool = False
    free_bytes: int = 0
    estimated_free_bytes: int = 0
    scanned_counts: dict[str, int] = field(default_factory=dict)
    deleted_counts: dict[str, int] = field(default_factory=dict)
    deleted_bytes: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    @property
    def total_deleted(self) -> int:
        return sum(self.deleted_counts.values())

    def as_dict(self) -> dict[str, Any]:
        return {
            "emergency": self.emergency,
            "free_bytes": self.free_bytes,
            "estimated_free_bytes": self.estimated_free_bytes,
            "scanned_counts": dict(self.scanned_counts),
            "deleted_counts": dict(self.deleted_counts),
            "deleted_bytes": dict(self.deleted_bytes),
            "total_deleted": self.total_deleted,
            "errors": list(self.errors),
        }


class RetentionSweeper:
    """Enforce TTLs, size caps, and a free-space reserve.

    ``clock`` returns wall-clock seconds (used for TTLs) and
    ``disk_usage`` is injectable for tests. The sweeper is synchronous; the
    service runs it on a timer thread.
    """

    def __init__(
        self,
        policy: RetentionPolicy,
        *,
        clock: Callable[[], float] = time.time,
        disk_usage: Callable[[str], Any] = shutil.disk_usage,
        logger: Any = None,
    ) -> None:
        self._policy = policy
        self._clock = clock
        self._disk_usage = disk_usage
        self._logger = logger

    @property
    def policy(self) -> RetentionPolicy:
        return self._policy

    def scan_category(self, category: RetentionCategory) -> tuple[FileEntry, ...]:
        """Return regular files under ``category.path`` without following links."""

        root = category.path
        try:
            if not root.exists():
                return ()
            root_real = root.resolve(strict=False)
        except OSError:
            return ()
        entries: list[FileEntry] = []
        for dirpath, dirnames, filenames in os.walk(root_real, followlinks=False):
            dirnames[:] = [
                name
                for name in dirnames
                if not os.path.islink(os.path.join(dirpath, name))
            ]
            for filename in filenames:
                path = Path(dirpath) / filename
                try:
                    if path.is_symlink():
                        continue
                    stat = path.stat()
                except OSError:
                    continue
                if not _is_within(path, root_real):
                    continue
                entries.append(FileEntry(path=path, size=stat.st_size, mtime=stat.st_mtime))
        return tuple(entries)

    def _free_bytes(self) -> int:
        path = self._policy.data_root
        while not path.exists() and path != path.parent:
            path = path.parent
        try:
            return int(self._disk_usage(str(path)).free)
        except OSError:
            return 0

    def _delete(
        self,
        category: RetentionCategory,
        entry: FileEntry,
        result: SweepResult,
    ) -> bool:
        if not _is_within(entry.path, category.path):
            result.errors.append(
                f"refusing to delete outside {category.path}: {entry.path}"
            )
            return False
        try:
            entry.path.unlink()
        except FileNotFoundError:
            return True
        except OSError as exc:
            result.errors.append(f"failed to delete {entry.path}: {exc}")
            return False
        result.deleted_counts[category.name] = (
            result.deleted_counts.get(category.name, 0) + 1
        )
        result.deleted_bytes[category.name] = (
            result.deleted_bytes.get(category.name, 0) + entry.size
        )
        return True

    def sweep(self) -> SweepResult:
        policy = self._policy
        free = self._free_bytes()
        if not policy.enabled:
            return SweepResult(free_bytes=free, estimated_free_bytes=free)

        result = SweepResult(
            emergency=free < policy.emergency_free_bytes,
            free_bytes=free,
            estimated_free_bytes=free,
        )
        now = self._clock()
        remaining = policy.max_deletes_per_sweep
        by_name = policy.categories_by_name
        files_by_category: dict[str, list[FileEntry]] = {}
        deleted_paths: set[Path] = set()

        for category in policy.categories:
            files = list(self.scan_category(category))
            files_by_category[category.name] = files
            result.scanned_counts[category.name] = len(files)

        def available(name: str) -> list[FileEntry]:
            return [
                entry
                for entry in files_by_category[name]
                if entry.path not in deleted_paths
            ]

        def delete_entry(category: RetentionCategory, entry: FileEntry) -> bool:
            nonlocal remaining
            if remaining <= 0:
                return False
            if self._delete(category, entry, result):
                deleted_paths.add(entry.path)
                result.estimated_free_bytes += entry.size
                remaining -= 1
                return True
            return False

        # 1) TTL deletion for every category (including keep categories).
        for category in policy.categories:
            if remaining <= 0:
                break
            if category.ttl_seconds <= 0:
                continue
            expired = [
                entry
                for entry in available(category.name)
                if now - entry.mtime >= category.ttl_seconds
            ]
            for entry in sorted(expired, key=lambda item: item.mtime):
                if remaining <= 0:
                    break
                delete_entry(category, entry)

        # 2) Size caps, oldest-first. ``keep`` categories are exempt.
        for category in policy.categories:
            if remaining <= 0:
                break
            if category.keep:
                continue
            files = available(category.name)
            total = sum(entry.size for entry in files)
            if total <= category.max_bytes:
                continue
            for entry in sorted(files, key=lambda item: item.mtime):
                if remaining <= 0 or total <= category.max_bytes:
                    break
                if delete_entry(category, entry):
                    total -= entry.size

        # 3) Free-space reserve (normal warning or emergency).
        target = policy.min_free_bytes
        if result.estimated_free_bytes < target:
            for name in policy.deletion_order:
                category = by_name[name]
                while result.estimated_free_bytes < target and remaining > 0:
                    files = available(name)
                    if not files:
                        break
                    oldest = min(files, key=lambda item: item.mtime)
                    if not delete_entry(category, oldest):
                        break
                if result.estimated_free_bytes >= target:
                    break

        # 4) Best-effort empty-directory cleanup for categories we touched.
        for category in policy.categories:
            if result.deleted_counts.get(category.name, 0) > 0:
                try:
                    prune_empty_dirs(category.path)
                except OSError as exc:
                    result.errors.append(
                        f"failed to prune empty dirs under {category.path}: {exc}"
                    )

        result.free_bytes = self._free_bytes()
        if self._logger is not None and result.emergency:
            try:
                self._logger.warning(
                    "retention emergency mode: free=%s estimated=%s deleted=%s",
                    result.free_bytes,
                    result.estimated_free_bytes,
                    result.total_deleted,
                )
            except Exception:
                pass
        return result


class FreeSpaceGuard:
    """Cached free-space check used before writing crops/events.

    The cache avoids a disk scan on every frame. Call :meth:`refresh` from the
    retention timer and after large writes.
    """

    def __init__(
        self,
        data_root: str | Path,
        *,
        min_free_bytes: int,
        emergency_free_bytes: int,
        disk_usage: Callable[[str], Any] = shutil.disk_usage,
        cache_seconds: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if min_free_bytes < 0 or emergency_free_bytes < 0:
            raise ValueError("free-space thresholds must be >= 0")
        if emergency_free_bytes > min_free_bytes:
            raise ValueError("emergency_free_bytes must be <= min_free_bytes")
        if cache_seconds < 0:
            raise ValueError("cache_seconds must be >= 0")
        self._data_root = Path(data_root)
        self._min_free_bytes = min_free_bytes
        self._emergency_free_bytes = emergency_free_bytes
        self._disk_usage = disk_usage
        self._cache_seconds = cache_seconds
        self._clock = clock
        self._cached_free: int | None = None
        self._cached_at: float | None = None

    @property
    def min_free_bytes(self) -> int:
        return self._min_free_bytes

    @property
    def emergency_free_bytes(self) -> int:
        return self._emergency_free_bytes

    def refresh(self) -> int:
        path = self._data_root
        while not path.exists() and path != path.parent:
            path = path.parent
        try:
            self._cached_free = int(self._disk_usage(str(path)).free)
        except OSError:
            self._cached_free = 0
        self._cached_at = self._clock()
        return self._cached_free

    def free_bytes(self) -> int:
        if self._cached_free is None or self._cached_at is None:
            return self.refresh()
        if self._clock() - self._cached_at >= self._cache_seconds:
            return self.refresh()
        return self._cached_free

    def emergency(self) -> bool:
        return self.free_bytes() < self._emergency_free_bytes

    def allow_write(self, size_bytes: int = 0) -> bool:
        if size_bytes < 0:
            raise ValueError("size_bytes must be >= 0")
        return self.free_bytes() - size_bytes >= self._min_free_bytes


def atomic_write_bytes(path: str | Path, data: bytes, *, fsync: bool = True) -> Path:
    """Write ``data`` to ``path`` atomically via a temp file + rename."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=str(destination.parent),
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            if fsync:
                os.fsync(handle.fileno())
        os.replace(temp_path, destination)
    except BaseException:
        try:
            temp_path.unlink()
        except OSError:
            pass
        raise
    return destination


def atomic_write_text(
    path: str | Path, text: str, *, encoding: str = "utf-8", fsync: bool = True
) -> Path:
    return atomic_write_bytes(path, text.encode(encoding), fsync=fsync)


def prune_empty_dirs(root: str | Path, *, keep_root: bool = True) -> int:
    """Remove empty directories under ``root`` bottom-up; return count removed."""

    root_path = Path(root)
    if not root_path.exists() or not root_path.is_dir():
        return 0
    removed = 0
    for dirpath, dirnames, filenames in os.walk(root_path, topdown=False):
        path = Path(dirpath)
        if path == root_path and keep_root:
            continue
        try:
            if path.is_symlink():
                continue
            if not any(path.iterdir()):
                path.rmdir()
                removed += 1
        except OSError:
            continue
    return removed
