# 15 — Stage 1 Report: Foundations

**Date:** 2026-12-19
**Scope:** Contracts, config, bounded queues, telemetry primitives, retention
primitives, unit tests, and documentation. **No live pipeline, GPU code,
camera access, or existing-stack edits.**
**Stage gate:** Complete; Stage 2 has **not** started and requires explicit
approval.

## 1. What changed

### Implemented modules (`src/vms_vision/`)

| Module | Contents |
|---|---|
| `contracts.py` | `SCHEMA_VERSION = 1`, `TrackKind`, `FrameSource`, `FramePacket`, `TrackedDetection`, `PlateRead`, `PlateOcrResult`, label sets (`PERSON_LABELS`, `VEHICLE_LABELS`, `PLATE_LABELS`, `KNOWN_LABELS`), `kind_for_label`. Stdlib-only; validates boxes with clamping/fit, confidence ranges, label/kind consistency, timestamp ordering, and image shape when `.shape` is exposed. Every `to_dict()` omits image data and includes `schema_version` where applicable. |
| `config.py` | `DEFAULT_CONFIG` mirroring `config/vision.example.yaml`, immutable typed config sections, `ConfigError`, `parse_config`, `load_config` (YAML via optional PyYAML; JSON stdlib), strict unknown-key rejection, per-camera override merge/disable, zone polygon validation, VRAM ordering, queue bounds, retention threshold/category validation, dataset split ratio validation, `VisionConfig.sha256()`. |
| `queues.py` | `PutStatus`, `QueueClosedError`, `QueueEmptyError`, `LatestFrameQueue` (default `maxsize=2`, latest-frame-wins, stale/superseded counters), `BoundedQueue` (drop-oldest `REPLACED` or reject `DROPPED`), `CoalescingQueue` (keyed by camera/track, keeps higher score, weakest-pending eviction when full, drops weaker new items; in-flight items removed from queue are never evicted). Close semantics wake blocked consumers. |
| `telemetry.py` | `percentile`, `RollingWindow`, thread-safe `MetricsRegistry` (counters/gauges/histograms with sorted label keys), `JsonlRotatingWriter` (fixed-count rotation), `iter_jsonl`, `VramSample`, `NullVramProvider`, `FakeVramProvider`, lazy NVML provider, `nvidia-smi` fallback, `AutoVramProvider`, disk usage helpers, RSS reader, `collect_system_metrics`, `TelemetrySampler`. No background thread, network, or hard GPU dependency. |
| `retention.py` | `RetentionCategory`, `RetentionPolicy`, `RetentionSweeper` (TTL, size caps, `keep` exemption from size caps, emergency flag, deletion order, `max_deletes_per_sweep`, root confinement, symlink skipping, empty-dir pruning), `FileEntry`, `SweepResult`, `FreeSpaceGuard`, `atomic_write_bytes`, `atomic_write_text`, `prune_empty_dirs`. |

All Stage 1 modules are standard-library-only; only YAML config parsing uses
the optional `PyYAML` package. `contracts.py` imports no NumPy/CUDA/OCR/web
code.

### Tests (`tests/`)

| File | Tests | Result |
|---|---:|---|
| `conftest.py` | — | Adds `src/` to `sys.path` |
| `test_contracts.py` | 11 | 11 passed |
| `test_config.py` | 19 | 19 passed (includes `config/vision.example.yaml` validation) |
| `test_queues.py` | 12 | 12 passed (including concurrent stress) |
| `test_telemetry.py` | 10 | 10 passed |
| `test_retention.py` | 12 | 11 passed, 1 skipped |
| **Total** | **64** | **63 passed, 1 skipped** |

Skipped test: `test_scan_category_does_not_follow_symlinks` — Windows host
lacks symlink privilege; it runs on POSIX hosts. No test touched the network,
a GPU, a camera, or `data/vision/`.

### Documentation and config updates

- `docs/vision-pipeline/00-overview.md`: status, doc map, current status.
- `docs/vision-pipeline/01-architecture.md`: implementation status.
- `docs/vision-pipeline/02-contracts.md`: implemented fields, invariants,
  clamping, serialization, tests.
- `docs/vision-pipeline/03-runtime-queues-and-gpu.md`: implemented queue APIs,
  return statuses, counters, tests.
- `docs/vision-pipeline/08-retention-and-storage.md`: implemented sweeper,
  policy/guard/atomic APIs, safety rules, tests.
- `docs/vision-pipeline/09-telemetry-and-soak.md`: implemented telemetry
  primitives, rotation naming, tests; soak harness still Stage 3.
- `docs/vision-pipeline/11-roadmap-and-stages.md`: Stage 1 marked done with
  deliverables/verification.
- `docs/vision-pipeline/12-risks-and-decisions.md`: added D-013–D-017.
- `docs/README.md`, `README.md`, `AGENTS.md`, `tests/README.md`: status,
  commands, and results.
- `config/vision.example.yaml`: header notes validation by Stage 1 loader.
- `pyproject.toml`, `requirements/vision.txt`: status/dependency comments.
- `tests/test_config.py`, `tests/test_retention.py`: added example-config and
  atomic-write failure tests after initial draft.

### Files not changed

Existing `adapter/`, `web/`, `docker-compose.yml`, and MediaMTX configuration
were not modified. No credentials or secrets were added.

## 2. Verification commands

```powershell
python -m pytest -ra
# 63 passed, 1 skipped in 0.26s

python -m pytest --collect-only -q
# test_config 19, test_contracts 11, test_queues 12, test_retention 12, test_telemetry 10

python -m compileall -q src tests scripts vms_adapter.py
# exit 0
```

Config example validated both by test and direct load:
`load_config("config/vision.example.yaml")` →
`queue frame_maxsize=2`, `vram_budget_mb=5120`, camera override
`hik_05_cam_192_168_1_64` resolves to 8 FPS, `sub` source, `main` plate source.

## 3. Decisions recorded

- **D-013:** Stage 1 stdlib-only; optional PyYAML for YAML config, JSON fallback.
- **D-014:** `FramePacket.image` typed `Any` in contracts; shape checked when
  `.shape` exists.
- **D-015:** Custom bounded queues: latest-frame-wins, bounded drop/reject, and
  score-based keyed coalescing.
- **D-016:** Injectable telemetry providers, sorted metric label keys, fixed
  count JSONL rotation, no background thread in primitives.
- **D-017:** Retention configured in bytes/seconds per category root,
  root-confined deletion, symlink skipping, config-to-policy wiring deferred to
  Stage 3.

## 4. Deviations / notes

- `LatestFrameQueue.put()` always returns `PutStatus.INSERTED` when open;
  drops are reported through `dropped_count` (the original draft idea of
  returning whether a drop happened is covered by the counter).
- `JsonlRotatingWriter` rotates a single file base path (`name`, `name.1`, …)
  rather than timestamped time-window filenames; Stage 2/3 writers may choose
  windowed base names using the same rotation primitive.
- `retention.py`'s `RetentionSweeper` deletes until the estimated free space
  reaches `min_free_bytes` even when the `emergency` flag is set; the flag and
  logger warning are emitted, while stopping runtime writes/telemetry alert
  events is Stage 3 wiring.
- Soak harness (`scripts/soak_test.py`) remains a stub; only telemetry
  primitives exist.

## 5. Stage 2 preview (not started)

Stage 2 would implement:
- `frame_sources.py`: MediaMTX RTSP capture via PyAV into `FramePacket` with
  reconnect/backoff and configurable per-camera bounds.
- `detector.py`: YOLO/ONNX runtime wrapper with batch/warm-up and VRAM
  degradation hooks behind a testable fake backend.
- `tracker.py`: ByteTrack integration producing `TrackedDetection` with zones.
- `zones.py`: polygon/zone gating.
- `events.py`: bounded event sink with JSONL rotation.
- `vms_adapter.py`: bridge stub wiring to the existing VMS contract boundary
  (without changing existing adapter/web/compose).

**Open decisions needed before Stage 2:** CPU/runtime dependency set and
pinning for RTX 5050 (D-003/A6 license choice), first camera set/FPS (A2), and
confirmation of MediaMTX RTSP path format (A3). No Stage 2 code has been
written.
