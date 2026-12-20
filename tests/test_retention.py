"""Stage 1 retention tests: TTL, caps, emergency mode, atomic writes."""

from __future__ import annotations

import os
import types
from pathlib import Path

import pytest

from vms_vision.retention import (
    FileEntry,
    FreeSpaceGuard,
    RetentionCategory,
    RetentionPolicy,
    RetentionSweeper,
    atomic_write_bytes,
    atomic_write_text,
)


class FakeDisk:
    def __init__(self, free: int) -> None:
        self.free = free

    def __call__(self, path: str):
        return types.SimpleNamespace(
            total=10_000, used=10_000 - self.free, free=self.free
        )


def make_file(path: Path, size: int, mtime: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    os.utime(path, (mtime, mtime))
    return path


def make_policy(tmp_path: Path, category: RetentionCategory, **overrides):
    values = {
        "data_root": tmp_path,
        "categories": (category,),
        "min_free_bytes": 0,
        "emergency_free_bytes": 0,
        "max_deletes_per_sweep": 100,
    }
    values.update(overrides)
    return RetentionPolicy(**values)


def test_ttl_deletes_only_expired_files(tmp_path):
    root = tmp_path / "crops"
    old = make_file(root / "old.jpg", 10, 1000.0)
    new = make_file(root / "new.jpg", 10, 2000.0)
    category = RetentionCategory("crops", root, max_bytes=1000, ttl_seconds=500)
    policy = make_policy(tmp_path, category)
    result = RetentionSweeper(policy, clock=lambda: 2000.0).sweep()

    assert not old.exists()
    assert new.exists()
    assert result.deleted_counts == {"crops": 1}
    assert result.deleted_bytes == {"crops": 10}


def test_size_cap_deletes_oldest_first(tmp_path):
    root = tmp_path / "crops"
    first = make_file(root / "first.jpg", 6, 1000.0)
    second = make_file(root / "second.jpg", 6, 2000.0)
    third = make_file(root / "third.jpg", 6, 3000.0)
    category = RetentionCategory("crops", root, max_bytes=10, ttl_seconds=0)
    policy = make_policy(tmp_path, category)
    result = RetentionSweeper(policy, clock=lambda: 3000.0).sweep()

    assert not first.exists()
    assert not second.exists()
    assert third.exists()
    assert result.deleted_counts == {"crops": 2}
    assert sum(path.stat().st_size for path in root.iterdir()) <= 10


def test_keep_category_is_not_size_capped(tmp_path):
    root = tmp_path / "datasets"
    kept = make_file(root / "dataset.bin", 100, 1000.0)
    category = RetentionCategory(
        "datasets", root, max_bytes=1, ttl_seconds=0, keep=True
    )
    policy = make_policy(tmp_path, category)
    result = RetentionSweeper(policy, clock=lambda: 3000.0).sweep()

    assert kept.exists()
    assert result.deleted_counts == {}


def test_emergency_deletes_in_configured_order(tmp_path):
    crops_root = tmp_path / "crops"
    events_root = tmp_path / "events"
    crop_old = make_file(crops_root / "old.jpg", 40, 1000.0)
    crop_new = make_file(crops_root / "new.jpg", 40, 2000.0)
    event_old = make_file(events_root / "old.jsonl", 40, 1000.0)
    event_new = make_file(events_root / "new.jsonl", 40, 2000.0)

    policy = RetentionPolicy(
        data_root=tmp_path,
        categories=(
            RetentionCategory("crops", crops_root, max_bytes=10_000),
            RetentionCategory("events", events_root, max_bytes=10_000),
        ),
        min_free_bytes=100,
        emergency_free_bytes=50,
        max_deletes_per_sweep=10,
    )
    result = RetentionSweeper(
        policy, clock=lambda: 3000.0, disk_usage=FakeDisk(free=0)
    ).sweep()

    assert result.emergency is True
    assert result.estimated_free_bytes >= 100
    assert not crop_old.exists()
    assert not crop_new.exists()
    assert not event_old.exists()
    assert event_new.exists()


def test_max_deletes_per_sweep_is_respected(tmp_path):
    root = tmp_path / "crops"
    for index in range(10):
        make_file(root / f"{index}.jpg", 10, 1000.0 + index)
    category = RetentionCategory("crops", root, max_bytes=10_000, ttl_seconds=0)
    policy = make_policy(
        tmp_path,
        category,
        min_free_bytes=10_000,
        emergency_free_bytes=5_000,
        max_deletes_per_sweep=3,
    )
    result = RetentionSweeper(
        policy, clock=lambda: 3000.0, disk_usage=FakeDisk(free=0)
    ).sweep()

    assert result.total_deleted == 3


def test_sweeper_refuses_to_delete_outside_category_root(tmp_path):
    root = tmp_path / "crops"
    root.mkdir()
    outside = make_file(tmp_path / "outside.txt", 10, 1000.0)
    category = RetentionCategory("crops", root, max_bytes=1000, ttl_seconds=0)
    policy = make_policy(tmp_path, category)
    sweeper = RetentionSweeper(policy, clock=lambda: 3000.0)
    result = types.SimpleNamespace(errors=[], deleted_counts={}, deleted_bytes={})

    deleted = sweeper._delete(
        category, FileEntry(outside, size=10, mtime=1000.0), result
    )
    assert deleted is False
    assert outside.exists()
    assert result.errors


def test_scan_category_does_not_follow_symlinks(tmp_path):
    root = tmp_path / "crops"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    make_file(outside / "secret.txt", 10, 1000.0)
    try:
        os.symlink(outside, root / "link", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available on this system")

    category = RetentionCategory("crops", root, max_bytes=1000, ttl_seconds=0)
    entries = RetentionSweeper(
        make_policy(tmp_path, category), clock=lambda: 3000.0
    ).scan_category(category)
    assert entries == ()


def test_atomic_write_bytes_and_text(tmp_path):
    binary = tmp_path / "nested" / "data.bin"
    atomic_write_bytes(binary, b"hello")
    assert binary.read_bytes() == b"hello"
    assert not list(binary.parent.glob("*.tmp"))

    text = tmp_path / "nested" / "data.txt"
    atomic_write_text(text, "world")
    assert text.read_text(encoding="utf-8") == "world"


def test_atomic_write_failure_keeps_previous_file_and_cleans_temp(tmp_path, monkeypatch):
    target = tmp_path / "data.bin"
    target.write_bytes(b"original")

    def fail_replace(src, dst):
        raise OSError("simulated rename failure")

    monkeypatch.setattr("vms_vision.retention.os.replace", fail_replace)
    with pytest.raises(OSError, match="simulated rename failure"):
        atomic_write_bytes(target, b"new")

    assert target.read_bytes() == b"original"
    leftovers = [path for path in tmp_path.iterdir() if path.name.endswith(".tmp")]
    assert leftovers == []


def test_free_space_guard_caches_and_reports_emergency(tmp_path):
    disk = FakeDisk(free=100)
    guard = FreeSpaceGuard(
        tmp_path,
        min_free_bytes=50,
        emergency_free_bytes=20,
        disk_usage=disk,
        cache_seconds=0,
    )
    assert guard.allow_write(0) is True
    assert guard.allow_write(60) is False
    assert guard.emergency() is False

    disk.free = 10
    assert guard.emergency() is True
    assert guard.allow_write(0) is False


def test_policy_requires_consistent_thresholds(tmp_path):
    with pytest.raises(ValueError, match="emergency_free_bytes"):
        RetentionPolicy(
            data_root=tmp_path,
            categories=(RetentionCategory("crops", tmp_path / "crops", 1),),
            min_free_bytes=10,
            emergency_free_bytes=20,
        )


def test_policy_rejects_unknown_deletion_order(tmp_path):
    with pytest.raises(ValueError, match="unknown category"):
        RetentionPolicy(
            data_root=tmp_path,
            categories=(RetentionCategory("crops", tmp_path / "crops", 1),),
            min_free_bytes=0,
            emergency_free_bytes=0,
            deletion_order=("missing",),
        )
