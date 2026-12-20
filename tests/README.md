# Tests — Matrix and Current Results

**Status:** Stage 1 + Stage 2 test suites implemented. **167 tests collected:
166 passed, 1 skipped** (Windows test host lacks symlink privilege for the
retention symlink-refusal test; it runs on POSIX hosts). Stage 2 adds 103 tests
for the person/vehicle tracking MVP. Remaining rows define what later stages
must add. Unit tests run **without GPU, cameras, network, or real NVR data**
(HTTP tests use loopback fakes; no real credentials or live `data/vision`).
Heavy/integration tests are opt-in and documented with commands.

## Conventions

- Framework: `pytest` (`pyproject.toml` sets `pythonpath = ["src"]`).
- Pure logic tests use temp dirs (`tmp_path`) and injectable clocks/providers.
- GPU/NVML/OCR engines are behind interfaces with fakes; no CUDA required in CI.
- Every stage must keep the full suite green and add tests for new failure modes.
- Tests must never read/write real camera credentials or the live `data/vision`
  directory.

## Matrix and status

| Area | File | Stage | Status | Key cases / result |
|---|---|---|---|---|
| Contracts | `test_contracts.py` | 1 | ✅ **11 passed** | field validation, coordinate clamping/fit, label/kind checks, `PlateOcrResult` reads/time ordering, `to_dict()` omits image, schema version |
| Config | `test_config.py` | 1 | ✅ **19 passed** | defaults/immutability, nested overrides, unknown key rejection, queue bounds, VRAM ordering, retention thresholds, camera override merge/disable, zone validation, ratio sum, YAML+JSON load, hash stability, example config file validates |
| Latest-frame & bounded queues | `test_queues.py` | 1 | ✅ **12 passed** | maxsize=2 evict oldest, stale counters, close unblocks, drop-oldest vs reject, coalescing keeps higher score, weakest eviction, concurrent stress bounded |
| Telemetry | `test_telemetry.py` | 1 | ✅ **10 passed** | percentiles, rolling window bounds, registry + sorted labels, JSONL rotation/keep counts, disk sampling, fake VRAM provider, sampler merge, RSS reader |
| Retention | `test_retention.py` | 1 | ✅ **11 passed, 1 skipped** (symlink privilege) | TTL, size caps oldest-first, `keep` exemption, emergency order, delete budget, root confinement, symlink refusal, atomic writes + simulated rename failure cleanup, free-space guard, policy validation |
| OCR queue/coalescing (runtime) | `test_queues.py` | 3 | primitives done | per-track coalescing keeps better crop, bounded under burst, no eviction of in-flight item (worker wiring in Stage 3) |
| Zones | `test_zones.py` | 2 | ✅ **18 passed** | boundary-inclusive point-in-polygon, invalid polygons/duplicate names rejected, anchors, label filters, require_match + camera zones_required, from_config validation |
| Tracker mapping | `test_tracker.py` | 2 | ✅ **17 passed** | normalized boxes, two-stage ByteTrack association, tiny-box center similarity, instant confirm/min_hits, hits/lost lifecycle + TTL/track_buffer, low-confidence rules, class-aware ids, Kalman recovery, prompt removal, BoT-SORT rejection |
| Detector wrapper | `test_detector.py` | 2 | ✅ **9 passed** | `RawDetection` validation, engine/ONNX path resolution, lazy load/warm-up/describe, class/confidence/max filter, backend error handling, VRAM guard WARN/HARD hysteresis |
| Frame source | `test_frame_sources.py` | 2 | ✅ **9 passed** | packet metadata, scripted reader capture, reconnect/backoff state machine, stale drop behavior, stop/close, URL redaction |
| Events | `test_events.py` | 2 | ✅ **11 passed** | envelope/builders, recursive secret/image/URL redaction, rotating JSONL bounds, bounded dispatcher backpressure/flush/drain/errors, unsupported sqlite/webhook sinks rejected, `events.track_emit_interval_ms` config parsing/validation |
| Pipeline | `test_pipeline.py` | 2 | ✅ **12 passed** | per-camera tracking + zone filtering + event throttling, queue overflow, multi-camera batch inference, FPS cadence, VRAM degradation, detector errors, dispatcher integration, bounded close |
| VMS adapter bridge | `test_vms_adapter.py` | 2 | ✅ **9 passed** | `/api/cameras` parsing + embed skip, id validation, auth (Bearer/env key) errors, atomic cache + corrupt cache handling, provider refresh/cache fallback, `refresh_if_due`, MediaMTX URL resolution, include/exclude/override selection + warnings |
| Service | `test_service.py` | 2 | ✅ **10 passed** | lifecycle/status HTTP/degraded health/405/404, detector failure retry, `run_forever`, start rollback, reconcile add/remove/restart/replace/capture retry, bounded warnings, telemetry loop/sample, end-to-end fake capture + detector + pipeline → JSONL event |
| CLI entry point | `test_run_vision.py` | 2 | ✅ **8 passed** | arg parsing/camera filter, dry-run via `main()` against fake adapter with auth, config/inventory/model/zone errors + exit codes, rotating logging setup, live-run summary/shutdown/signals/failure redaction |
| Plate gate | `test_plate_gate.py` | 3 | planned | confidence, pixel size, sharpness, track hits, cooldown, zone, per-camera budget, accept path |
| OCR worker | `test_ocr_worker.py` | 3 | planned | fake engine, timeout/retry, circuit breaker, normalization, aggregation emit/flush/dedupe/revise, bounded queue |
| Soak harness | `test_soak.py` | 3 | planned | synthetic JSONL, threshold pass/fail, rolling window memory bound, restart handling |
| Dataset split | `test_split_by_clip.py` | 4 | planned | no group overlap, determinism, ratios, missing clip_id failure, dry-run, duplicate paths, split.json round-trip |
| Dataset export | `test_dataset.py` | 4 | planned | manifest validation, label/image pairing, class names, atomic writes, sampling bounds |
| Training wrapper | `test_training.py` | 4 | planned | GPU lock mutual exclusion, preflight hashes, run metadata, no concurrent live service, refuse overwrite |
| Export | `test_export.py` | 4 | planned | ONNX/TensorRT preflight, engine versioning, rollback path, model card fields (fake exporter) |
| Integration smoke | `test_service.py` / `test_pipeline.py` | 2 | ✅ fake-source path done | fake scripted frames → fake detector → real pipeline/tracker → JSONL event + status; optional real GPU clip remains manual operator smoke |
| End-to-end soak | manual | 3/5 | planned | `scripts/soak_test.py` 1 h / 24 h; report archived under `logs/vision` |

## Test doubles

- `FakeDetectorBackend` / scripted detector factory (in `test_pipeline.py`, `test_service.py`).
- `FakeOcrEngine` (Stage 3).
- `FakeVramProvider` / `FakeDiskUsage`: injectable telemetry values.
- Scripted/fake frame readers (`ScriptedStream`/`ScriptedReader`) yielding `FramePacket`s without RTSP.
- `FakeInventory` / loopback fake adapter HTTP server; `FakeWorker` fleet.

## Commands (Stage 2)

```powershell
python -m pip install --user pytest PyYAML
python -m pytest -ra
python -m compileall -q src vms_adapter.py scripts tests
python scripts/run_vision.py --help
python scripts/run_vision.py --config config/vision.example.yaml --dry-run
```

`PyYAML` is needed only for YAML config loading tests; JSON config tests work
without it. Automated tests need no runtime inference packages (heavy backends
are lazy/optional). Live GPU smoke needs the operator venv with
`requirements/vision.txt` pinned and installed.

## Shared fixtures

- `tests/conftest.py` adds `src/` to `sys.path` so `pytest` and direct
  invocation behave the same.
- No GPU, camera, network, or real data directory access is required.

## Not in automated tests

- Real NVR credentials/network, live RTSP, real GPU training, actual 24/7 runs.
  These are manual stage gates with documented commands and soak reports.
