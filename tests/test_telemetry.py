"""Stage 1 telemetry tests: statistics, registry, JSONL rotation, providers."""

from __future__ import annotations

import json

import pytest

from vms_vision.telemetry import (
    FakeVramProvider,
    JsonlRotatingWriter,
    MetricsRegistry,
    RollingWindow,
    TelemetrySampler,
    VramSample,
    collect_system_metrics,
    iter_jsonl,
    percentile,
    read_disk_usage,
    read_rss_mb,
)


def test_percentile_known_values():
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile([1, 2, 3, 4], 0) == 1
    assert percentile([1, 2, 3, 4], 100) == 4
    assert percentile([], 95) is None
    with pytest.raises(ValueError):
        percentile([1], 101)


def test_rolling_window_is_bounded():
    window = RollingWindow(3)
    for value in (1, 2, 3, 4):
        window.add(value)
    assert window.values() == (2, 3, 4)
    snapshot = window.snapshot()
    assert snapshot["count"] == 3
    assert snapshot["min"] == 2
    assert snapshot["max"] == 4
    assert snapshot["p50"] == pytest.approx(3.0)


def test_metrics_registry_snapshot_and_labels():
    registry = MetricsRegistry(histogram_maxlen=8)
    registry.inc("frames_dropped", labels={"camera": "cam1"})
    registry.inc("frames_dropped", 2, labels={"camera": "cam1"})
    registry.set_gauge("vram_used_mb", 1024)
    for value in (10, 20, 30):
        registry.observe("detect_ms", value)

    assert registry.counter_value("frames_dropped", labels={"camera": "cam1"}) == 3
    assert registry.gauge_value("vram_used_mb") == 1024
    snapshot = registry.snapshot()
    assert snapshot["counters"]["frames_dropped{camera=cam1}"] == 3
    assert snapshot["gauges"]["vram_used_mb"] == 1024
    histogram = snapshot["histograms"]["detect_ms"]
    assert histogram["count"] == 3
    assert histogram["p95"] == pytest.approx(29.0)


def test_jsonl_writer_rotates_and_keeps_bounded_files(tmp_path):
    path = tmp_path / "telemetry.jsonl"
    writer = JsonlRotatingWriter(path, max_bytes=90, keep_files=3)
    for index in range(30):
        writer.write({"ts": index, "vram_used_mb": 1000 + index, "padding": "x" * 20})
    writer.close()

    files = sorted(tmp_path.glob("telemetry.jsonl*"))
    assert len(files) == 3
    records = list(iter_jsonl(path))
    assert records
    assert all(record["padding"] == "x" * 20 for record in records)


def test_jsonl_writer_keep_one_file(tmp_path):
    path = tmp_path / "telemetry.jsonl"
    writer = JsonlRotatingWriter(path, max_bytes=40, keep_files=1)
    for index in range(10):
        writer.write({"ts": index, "padding": "y" * 20})
    writer.close()
    files = list(tmp_path.glob("telemetry.jsonl*"))
    assert files == [path]


def test_disk_usage_and_system_metrics(tmp_path):
    usage = read_disk_usage(tmp_path)
    assert usage.total_bytes > 0
    assert usage.free_bytes >= 0

    provider = FakeVramProvider(VramSample(used_mb=1024, total_mb=8192))
    sample = collect_system_metrics(provider, disk_path=tmp_path, now=123.0)
    assert sample["ts"] == 123.0
    assert sample["vram"]["used_mb"] == 1024
    assert sample["disk"]["total_gb"] > 0
    assert sample["rss_mb"] is None or sample["rss_mb"] > 0


def test_fake_vram_provider_repeats_last_sample():
    provider = FakeVramProvider(
        [VramSample(used_mb=100, total_mb=8192), VramSample(used_mb=200, total_mb=8192)]
    )
    assert provider.read().used_mb == 100
    assert provider.read().used_mb == 200
    assert provider.read().used_mb == 200


def test_vram_sample_rejects_impossible_values():
    with pytest.raises(ValueError):
        VramSample(used_mb=9000, total_mb=8192)
    with pytest.raises(ValueError):
        VramSample(used_mb=-1, total_mb=8192)


def test_telemetry_sampler_combines_registry_and_system(tmp_path):
    registry = MetricsRegistry()
    registry.inc("events")
    sampler = TelemetrySampler(
        registry,
        FakeVramProvider(VramSample(used_mb=512, total_mb=8192)),
        disk_path=tmp_path,
    )
    sample = sampler.sample()
    assert sample["metrics"]["counters"]["events"] == 1
    assert sample["vram"]["used_mb"] == 512
    assert sample["disk"]["free_gb"] >= 0


def test_rss_reader_returns_positive_or_none():
    value = read_rss_mb()
    assert value is None or value > 0
