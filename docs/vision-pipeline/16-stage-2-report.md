# 16 — Stage 2 Report: Person/Vehicle Tracking MVP

**Status:** CODE + TESTS COMPLETE (2026-12-19) — **pending operator 1-hour live
GPU smoke and user approval before Stage 3.**
**Scope delivered:** RTSP capture via MediaMTX, detector wrapper, ByteTrack-style
tracking, zones/polygon gating, JSONL event sink, pipeline/service wiring, local
status endpoint, `vms_adapter.py` bridge, and `scripts/run_vision.py`.
**Hardware note:** this host has no NumPy, PyAV, OpenCV, ONNX Runtime, Torch,
Ultralytics, or GPU packages installed, and no live adapter/MediaMTX/GPU check
was possible. Heavy backends are lazy/optional and imported only inside methods;
all automated tests use fakes and synthetic frames. Real live inference/RTSP is
the manual operator verification below.

## 1. Delivered modules

| File | What was implemented |
|---|---|
| `src/vms_vision/zones.py` | Polygon validation, boundary-inclusive point-in-polygon, bottom-center/center anchors, per-zone label filters, `ZoneMatcher` with `require_match` / camera `zones_required` semantics |
| `src/vms_vision/detector.py` | `RawDetection`, `Detector` wrapper (lazy load, warm-up, `detect_batch`, filtering by class/confidence/max detections, describe, error state), `FakeDetectorBackend`, lazy `UltralyticsBackend`, `VramGuard` degradation ladder |
| `src/vms_vision/tracker.py` | Per-camera ByteTrack-style two-stage association, constant-velocity Kalman motion, IoU + center similarity for tiny boxes, confirm/lost/removed lifecycle, TTL expiry, monotonic IDs, `TrackedDetection` mapping |
| `src/vms_vision/frame_sources.py` | `FrameSource`/`CaptureWorker` per-camera worker with reconnect/backoff, `ReconnectPolicy`, lazy `PyAvReader`, secret-safe `redact_url`, stop request support |
| `src/vms_vision/events.py` | Event envelope/builders (`tracked_detection`, `plate_ocr_result`, `camera_status`, `telemetry_alert`), recursive secret/image/URL redaction, `JsonlEventSink` (rotating bounded files), `NullEventSink`, bounded `EventDispatcher` with drop/error counters and flush |
| `src/vms_vision/pipeline.py` | `VisionPipeline` + per-camera `CameraPipeline`: latest-frame input, single inference worker/chunks, detection FPS throttle, zone gating after tracking, throttled event emission (new/lost/recovered/interval), VRAM guard batch degradation, metrics integration, graceful close |
| `vms_adapter.py` | Adapter `/api/cameras` discovery (optional bearer auth from env), NVR-only filtering with embed skip, strict camera-id validation, MediaMTX RTSP URL resolution (`<id>` sub, `<id>_main` main) from `runtime.mediamtx_rtsp_base`, atomic inventory cache with corrupt-cache fallback, `refresh_if_due`, include/exclude/override selection with unknown-id warnings |
| `src/vms_vision/service.py` | `VisionService`: config load-once lifecycle state machine, adapter/detector retry with backoff, per-camera workers with reconcile (add/remove/restart/replace on signature change and capture-failure retry), bounded operational warnings, degraded-state detection, loopback-only `/status` + `/health` HTTP status server, telemetry sampler writing `logs/vision/telemetry.jsonl`, ordered graceful shutdown |
| `scripts/run_vision.py` | CLI (`--config`, repeatable `--camera`, `--dry-run`), secret-free JSON startup/dry-run summary, rotating file logging to `logs/vision/vision.log`, SIGINT/SIGTERM/Ctrl+Break handling, exit codes 0/1/2 |
| `src/vms_vision/config.py`, `config/vision.example.yaml` | Added `events.track_emit_interval_ms` (default 1000 ms, 0 = emit every frame) with parser/dataclass/template changes and config parsing tests in `test_events.py` |

Existing `adapter/`, `web/`, `docker-compose.yml`, MediaMTX configuration, and
adapter camera config were **not modified**.

## 2. Progress log

- [x] Documentation/status opened (roadmap marked Stage 2 in progress).
- [x] `zones.py` + tests (18 tests).
- [x] `detector.py` + tests (9 tests). `UltralyticsBackend` is lazy; not exercised on this GPU-less host.
- [x] `tracker.py` + tests (17 tests).
- [x] `frame_sources.py` + tests (9 tests; added `CaptureWorker.request_stop()`; lazy `PyAvReader` not exercised on this host).
- [x] `events.py` + tests (11 tests); added `events.track_emit_interval_ms` to `config.py`, `config/vision.example.yaml`, and config parsing tests in `test_events.py`.
- [x] `pipeline.py` + tests (12 tests).
- [x] `vms_adapter.py` + tests (9 tests).
- [x] `service.py` + tests (10 tests: lifecycle, status HTTP, degraded health, telemetry loop/manual sample, reconcile add/remove/restart/replace/failure retry, end-to-end fake capture+detector+pipeline event flow).
- [x] `scripts/run_vision.py` + tests (8 tests: CLI args, camera filter, dry-run against fake adapter with auth, config/inventory/model/zone errors, logging rotation config, live-run summary/shutdown/signal-handler/failure redaction).
- [x] Stage 2 docs updated, full test suite green, verified backup created.

## 3. Verification

### Automated (this host, 2026-12-19)

| Command | Result |
|---|---|
| `python -m pytest` | **166 passed, 1 skipped, 167 collected** in ~6 s |
| `python -m compileall -q src vms_adapter.py scripts tests` | success (no syntax errors) |
| `python scripts/run_vision.py --help` | usage printed, exit 0 |
| `python scripts/run_vision.py --config config/vision.example.yaml --dry-run` | structured summary printed, exit 1 as expected (no local adapter and no model file on this host), secrets/RTSP URLs not echoed |

Skipped test: `tests/test_retention.py::...` symlink-privilege case on Windows
(unchanged from Stage 1).

Stage 2 test breakdown (103 new tests): zones 18, detector 9, tracker 17,
frame_sources 9, events 11, pipeline 12, vms_adapter 9, service 10,
run_vision 8. Stage 1 suite (64 collected) remains green.

### Manual live smoke (operator, GPU host) — required before Stage 3

1. Activate the runtime venv and install pinned runtime dependencies from
   `requirements/vision.txt` (versions still to be pinned on the RTX 5050 host:
   CUDA 12.8+ wheels, PyAV, NumPy, OpenCV, ONNX Runtime/TensorRT as chosen).
2. Copy `config/vision.example.yaml` to `config/vision.yaml` (untracked, no
   credentials). Enable one or two cameras via `cameras.include`/overrides,
   configure zones if required, and point `detector.engine_path` at a real
   engine/ONNX file. Set `VISION_ADAPTER_API_KEY` or `ADAPTER_API_KEY` in the
   environment only if the Node adapter requires auth.
3. Ensure the existing adapter (`http://127.0.0.1:3002`) and MediaMTX
   (`rtsp://127.0.0.1:8554`) are running.
4. Dry run:
   `python scripts/run_vision.py --config config/vision.yaml --dry-run`
   → expect `"ok": true`, inventory source `adapter` (or `cache` degraded),
   model resolved, cameras listed and zones validated.
5. Run: `python scripts/run_vision.py --config config/vision.yaml`
   → verify status with `Invoke-RestMethod http://127.0.0.1:3010/status` and
   `/health`.
6. Let it run **at least 1 hour** on one camera, then add the second camera via
   config change + restart (no code changes):
   - `/status` reaches `running` (or `degraded` only with a documented reason);
   - telemetry in `logs/vision/telemetry.jsonl` shows dedicated VRAM peak under
     `gpu.vram_budget_mb` (hard limit 8 GB, no shared-memory spillover);
   - per-camera queue depth never exceeds 2 and stale-drop counters increment
     under load;
   - `data/vision/events/events.jsonl` receives `tracked_detection` events for
     person/vehicle tracks;
   - `logs/vision/vision.log` rotates and contains no credentials/RTSP URLs.
7. Stop with Ctrl+C and verify clean exit (capture workers joined, inference
   thread stopped, dispatcher flushed, telemetry writer and detector closed).
8. Record results (VRAM peak, latency, drops, disk free) in this report; confirm
   `adapter/`, `web/`, `docker-compose.yml` are unchanged.

## 4. Decisions and deviations

Recorded in [12-risks-and-decisions](12-risks-and-decisions.md) as D-018–D-024
(config loaded once at startup, JSONL-only event sink in Stage 2, zone gating
semantics, lazy optional backends with fake-driven CI, MediaMTX URL construction,
loopback-only status HTTP, VRAM guard hysteresis). D-017 retention wiring stays
deferred to Stage 3.

Deviations / known limits:

- Real `UltralyticsBackend` and `PyAvReader` are implemented as lazy adapters and
  are **not verified on real GPU/RTSP** on this host; only fakes/scripted readers
  were exercised.
- `scripts/soak_test.py` remains a stub (Stage 3 deliverable); service telemetry
  sampling is implemented and unit-tested.
- No live 1-hour smoke run was possible here.
- `service.py` does not hot-reload `config/vision.yaml`; restart the service to
  pick up config changes. Inventory/detector retries happen in-process.
- `CaptureWorker.stop()` join timeout may leave a daemon capture thread sleeping
  through a reconnect backoff; it exits when the backoff ends/queue closes.

## 5. Open questions still needing user input

- Q-001 detector weights/license (Ultralytics AGPL vs D-FINE/RT-DETR/YOLOX).
- Q-002 first cameras and detection FPS (needed for live smoke).
- Q-003 clip recorder path/`clip_id` format (needed by Stage 4).
- Q-004 OCR engine/languages (needed by Stage 3).
- Q-005 UI overlay requirement/latency (Stage 5).
- Q-006 long-term event storage (Stage 5).
- Q-007 privacy/retention policy for plate crops/person images (Stage 3/5).

## 6. Next stage preview (not started)

Stage 3 would touch: `plate_gate.py`, `ocr_worker.py`, `ocr_engine.py`,
`scripts/soak_test.py`, optional retention-policy wiring in `service.py`
(D-017), and tests `test_plate_gate.py`, `test_ocr_worker.py`, `test_soak.py`.
**Stage 3 has not started and awaits explicit user approval after reviewing this
report and (recommended) the live smoke result.**
