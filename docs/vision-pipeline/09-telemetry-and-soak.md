# 09 — Telemetry and Soak Testing

**Status:** Stage 1 telemetry primitives (`telemetry.py`, 10 tests) and Stage 2
service telemetry sampler loop + local loopback status HTTP (`service.py`) are
implemented. `scripts/soak_test.py` remains a Stage 3 stub.

## 1. Objectives

- Prove the pipeline stays inside the 8 GB dedicated-VRAM budget.
- Prove queues stay bounded and do not grow over hours/days.
- Measure latency, throughput, OCR health, reconnects, and disk behavior.
- Detect leaks (RSS, VRAM, disk, file handles, queue depth trends) before they
  become outages.
- Keep existing VMS logging untouched; vision logs live under `logs/vision/`.

## 2. Metrics

### GPU / VRAM
- Dedicated VRAM used by the process and device total (NVML preferred;
  `nvidia-smi --query-gpu=memory.used,memory.total` fallback).
- Peak VRAM since start; VRAM delta over a rolling window (leak detector).
- GPU utilization (optional), batch size actually used, degradation level.
- OOM/fallback events.

### Queues / backlog
- Depth and capacity for: per-camera latest-frame queues, OCR queue, event
  queue, crop-save queue, telemetry queue.
- Drops by reason: stale frame, OCR queue full, event queue full, disk
  emergency, crop coalesced/replaced.
- Per-camera last-frame age (seconds) and processed FPS.

### Latency / throughput
- Capture → detection, detection → track, capture → event, OCR enqueue → result.
- p50/p95/p99 over a rolling window (e.g., 5 minutes) and run totals.
- Per-camera processed FPS; total inference FPS; OCR reads/minute.
- Track counts (active/confirmed/lost), plate gate pass/reject counts.

### Disk
- Free bytes/gigabytes on the data root; per-category usage and caps.
- Retention deletions/errors; emergency mode flag; JSONL rotation counts.
- Crop write failures.

### Errors / health
- Camera reconnects and RTSP timeouts.
- Detector load errors, TensorRT failures, ONNX fallback.
- OCR engine errors/timeouts/restarts, circuit breaker state.
- Event sink write failures; config reload failures.
- Process RSS and (Windows) handle count.

## 3. Telemetry format

- JSONL samples every `telemetry.log_interval_s` (default 5 s) under
  `logs/vision/`; rotation at 32 MB keeping 10 files. The Stage 1
  `JsonlRotatingWriter` rotates a single base path as `<path>`,
  `<path>.1`, … `<path>.N-1` (`keep_files` total including the active file;
  default `max_bytes=32 MiB`, `keep_files=10`). File naming/rotation for
  events in Stage 2 will reuse this writer. A single record larger than
  `max_bytes` is written whole to an empty file rather than dropped.
- Each line:
  ```json
  {
    "ts": 1790000000.0,
    "uptime_s": 3600,
    "vram_used_mb": 4321,
    "vram_total_mb": 8151,
    "vram_peak_mb": 5012,
    "rss_mb": 2100,
    "gpu_batch": 8,
    "queues": {
      "cam:hik_05": {"depth": 1, "cap": 2, "last_age_ms": 80},
      "ocr": {"depth": 3, "cap": 64},
      "events": {"depth": 0, "cap": 512}
    },
    "fps": {"cam:hik_05": 4.9},
    "latency_ms": {"detect_p95": 120, "track_p95": 130, "ocr_p95": 900},
    "drops": {"frames_stale": 12, "ocr_full": 0},
    "ocr": {"queue": 3, "reads_total": 42, "errors": 0},
    "disk": {"free_gb": 512.3, "crops_gb": 12.1, "plates_gb": 3.2},
    "status": "ok"
  }
  ```
- Optional lightweight HTTP status endpoint on `127.0.0.1:3010` (configurable)
  for operators and `soak_test.py`; not exposed publicly.
- Alerts are also emitted as `telemetry_alert` events in the event sink (VRAM
  warn/hard, disk warning/emergency, camera down, OCR circuit open).

## 4. `scripts/soak_test.py` (planned behavior — Stage 3)

Runs alongside the live service (or consumes its telemetry JSONL) for a
configured duration:

```text
python scripts/soak_test.py \
  --duration 24h \
  --interval 10s \
  --telemetry logs/vision/telemetry-*.jsonl \
  --status-url http://127.0.0.1:3010/status \
  --out logs/vision/soak-2026-12-19.jsonl \
  --max-vram-mb 6144 \
  --min-free-gb 50 \
  --max-queue-depth 64
```

Behavior:
1. Sample telemetry (prefer status endpoint; fall back to tailing JSONL) at
   `--interval`.
2. Record a normalized sample to `--out` and keep a bounded in-memory summary.
3. Compute run summary: min/max/mean/p95 for VRAM, RSS, queues, latency;
   disk free min; drop totals; reconnect/error totals; uptime.
4. Pass/fail checks (configurable):
   - dedicated VRAM max ≤ `--max-vram-mb` (default `gpu.vram_warn_mb`);
   - no sustained VRAM growth beyond a tolerance (e.g., +5% over the run after
     warm-up);
   - queue depths never exceed their configured caps;
   - no monotonic queue/RSS/disk trend indicating a leak;
   - disk free ≥ `--min-free-gb` (default `retention.min_free_gb`);
   - latency p95 within budget;
   - process stayed up (no unexpected restart) or restart count explained.
5. Exit `0` on pass, `1` on failure, `2` on harness error; print a compact
   report and write JSON summary.
6. Support `--dry-run`/synthetic mode to validate the harness itself without
   cameras (inject fake metrics).

The harness must not itself allocate unbounded memory: use a deque with a fixed
maximum for rolling windows and stream output to disk.

## 5. Acceptance criteria (proposal)

| Check | Threshold |
|---|---|
| Soak duration | 24 h minimum for release; 1 h for smoke |
| Dedicated VRAM | max ≤ configured budget (default 5120 MB); warn threshold not sustained |
| VRAM leak | no monotonic growth after warm-up beyond ±5% |
| Frame queue depth | ≤ 2 per camera at all times |
| OCR/event queue depth | ≤ configured caps; drops counted, not silent |
| RSS | stable; no monotonic growth after warm-up |
| Capture→track p95 | < 300 ms |
| OCR p95 | < 2 s when idle; documented degradation under load |
| Disk free | never below `min_free_gb`; emergency mode never triggered in normal run |
| Camera reconnects | counted; no crash loop |
| OCR errors | bounded; circuit breaker works |
| Logs | rotated; no single unbounded file |

## 6. Operational notes

- The soak test is read-only against the service; it does not change config.
- Run it during a representative period (day + night/IR transitions).
- Keep `logs/vision` under the retention cap; soak outputs count toward it.
- Record the exact git/working-tree state, config hash, model engine hash, and
  camera list in the soak summary so results are reproducible.
- If the service is stopped during the run, fail the soak unless `--allow-restart`
  and the restart reason is recorded.

## 7. Stage 1 primitives implemented (`telemetry.py`)

`telemetry.py` is standard-library only and performs no background sampling or
network I/O; optional NVML support is imported lazily inside the provider.

- **Statistics:** `percentile(values, p)` (linear interpolation, `p` in
  `[0, 100]`, returns `None` for empty input); `RollingWindow(maxlen=1024)` with
  `add`, `clear`, `count`, `values()`, `mean()`, `minimum()`, `maximum()`, and
  `snapshot()` (`count`, `mean`, `min`, `max`, `p50`, `p95`, `p99`). Non-finite
  values are rejected.
- **Metrics registry:** `MetricsRegistry(histogram_maxlen=1024)` with
  `inc(name, value=1.0, labels=None)`, `set_gauge(name, value, labels=None)`,
  `observe(name, value, labels=None)`, `counter_value`, `gauge_value`,
  `histogram_values`, `snapshot()` returning
  `{"counters": {...}, "gauges": {...}, "histograms": {...}}`, and `reset()`.
  Labeled names serialize deterministically as `name{k=v,...}` with sorted keys.
- **JSONL I/O:** `JsonlRotatingWriter(path, *, max_bytes=32 MiB, keep_files=10,
  fsync=False)` (thread-safe `write(record)`, `current_size`, `close()`,
  context manager; compact UTF-8 JSON lines, flush per record); `iter_jsonl(path)`
  yields dict records and skips blank lines.
- **VRAM providers** (all implement `read() -> VramSample | None`):
  - `VramSample(used_mb, total_mb, peak_mb=None)` with `as_dict()`; rejects
    negative values and `used_mb > total_mb * 1.05`.
  - `NullVramProvider` (returns `None`).
  - `FakeVramProvider(samples)` for tests: sequences are consumed in order and
    the last sample repeats.
  - `NvmlVramProvider(device_index=0)` using optional `pynvml` (dedicated
    device memory used/total); `available` reports whether NVML loaded;
    `close()` shuts NVML down.
  - `NvidiaSmiVramProvider` invoking
    `nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits`
    with a 2 s timeout; returns `None` on any failure.
  - `AutoVramProvider(device_index=0)`: NVML first, then `nvidia-smi`.
- **Disk / process:** `DiskUsage(total_bytes, used_bytes, free_bytes)` with
  `total_gb`/`used_gb`/`free_gb` and `as_dict()`; `read_disk_usage(path)`;
  `read_rss_mb()` (Windows working set via `psapi`, Linux `/proc/self/status`,
  `None` if unavailable).
- **Sampling helpers:** `collect_system_metrics(vram_provider=None, *,
  disk_path=".", include_rss=True, now=None)` returns
  `{"ts", "rss_mb", "disk": {...}|None, "vram": {...}|None}`;
  `TelemetrySampler(registry=None, vram_provider=None, *, disk_path=".",
  include_rss=True).sample()` adds `"metrics": registry.snapshot()`.
  The service (Stage 3) owns when to call `sample()` and writing JSONL lines;
  `soak_test.py` will parse those lines/status endpoint.

## 8. Test plan (Stage 1 implemented; Stage 3 for full soak)

`tests/test_telemetry.py` (10 tests, no GPU/network):
- `percentile` known fixtures/bounds/empty input; `RollingWindow` eviction and
  p50/min/max snapshot.
- `MetricsRegistry` counters/gauges/histograms, deterministic label keys, and
  snapshot shape.
- `JsonlRotatingWriter` rotation keeps at most `keep_files` files and preserves
  parseable records (`iter_jsonl`), including `keep_files=1`.
- `read_disk_usage` / `collect_system_metrics` with `FakeVramProvider` and temp
  dirs; `TelemetrySampler` merges registry + system data.
- `FakeVramProvider` sequence/repeat behavior; `VramSample` rejects impossible
  values; `read_rss_mb` returns positive or `None`.

Stage 3 will add: soak harness parsing/validation with synthetic JSONL,
pass/fail transitions for VRAM/queue/disk thresholds, and bounded memory over a
synthetic long run. No test requires a GPU; NVML is behind an injectable
provider. In the current Windows test run, the live `read_rss_mb()` call is
exercised and passes.
