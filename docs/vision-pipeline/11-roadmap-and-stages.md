# 11 — Roadmap and Stage Gates

**Status:** Stage 0 complete (skeleton + docs); Stage 1 complete (63 passed,
1 skipped; 64 collected); Stage 2 **code + tests complete** (103 new tests;
166 passed, 1 skipped, 167 collected; operator 1-hour live GPU smoke pending;
see [16-stage-2-report](16-stage-2-report.md)). Stages 3–6 are **not started**
and require explicit user approval.

## Stage overview

| Stage | Theme | Status | Requires GPU? | Touches existing stack? |
|---|---|---|---|---|
| 0 | Skeleton, docs, config template, test matrix | ✅ Done | No | No |
| 1 | Contracts, config, bounded queues, telemetry/retention primitives + unit tests | ✅ Done | No | No |
| 2 | RTSP capture, YOLO/ONNX detector, ByteTrack, zones, JSONL events, `vms_adapter.py` bridge | ✅ Code + tests (live smoke pending) | Yes (inference) | No |
| 3 | Plate gate, async OCR worker, aggregation, retention integration, soak harness | ⏳ Pending | Optional (OCR CPU) | No |
| 4 | Dataset export, clip-grouped split, offline fine-tune, TensorRT export/eval | ⏳ Pending | Yes (training) | No |
| 5 | UI/API integration for server tracks/events + optional compose service | ⏳ Pending | Yes (inference) | **Yes, explicitly scoped** |
| 6 | Optional BoT-SORT/ReID if metrics justify | ⏳ Pending | Yes | No |

## Stage 0 — Skeleton and documentation (done)

**Deliverables**
- Root `AGENTS.md` with constraints and working rules.
- `docs/vision-pipeline/00..14` design set, `docs/README.md` index.
- `config/vision.example.yaml` fully commented.
- `pyproject.toml`, `requirements/` plans, module/script stubs with docstrings.
- `tests/README.md` planned test matrix; data/log directory placeholders.
- `docs/vision-pipeline/14-operations-runbook.md` operations reference.

**Exit criteria**
- No runtime behavior added; existing adapter/web/compose untouched.
- User has a complete design to review and can approve the next stage.

## Stage 1 — Foundations (no GPU, no cameras) — done

**Implemented**
- `contracts.py`: `FramePacket`, `TrackedDetection`, `PlateRead`,
  `PlateOcrResult`, `TrackKind`, `FrameSource`, validation/clamping,
  `to_dict()` (never includes raw image), `SCHEMA_VERSION = 1`.
- `config.py`: `load_config` (YAML via PyYAML, JSON stdlib), `parse_config`,
  defaults mirroring `config/vision.example.yaml`, per-camera overrides,
  unknown-key rejection, VRAM/ratio/zone validation, `sha256()`.
- `queues.py`: `LatestFrameQueue` (default maxsize=2, evict oldest, stale
  counters), `BoundedQueue` (drop-oldest or reject), `CoalescingQueue`
  (per-key quality coalescing, weakest-eviction, bounded), `PutStatus`,
  `QueueClosedError`/`QueueEmptyError`, close semantics.
- `telemetry.py`: `RollingWindow`, `percentile`, `MetricsRegistry`,
  `JsonlRotatingWriter` (bounded rotation), `iter_jsonl`, `VramSample`,
  `NvmlVramProvider`/`NvidiaSmiVramProvider`/`AutoVramProvider`/
  `FakeVramProvider`, disk/RSS sampling, `TelemetrySampler`.
- `retention.py`: `RetentionCategory`, `RetentionPolicy`, `RetentionSweeper`
  (TTL, size caps, emergency mode, deletion order, root confinement, symlink
  refusal), `FreeSpaceGuard`, atomic writes, empty-dir pruning, `SweepResult`.
- Unit tests: `test_contracts.py`, `test_config.py`, `test_queues.py`,
  `test_telemetry.py`, `test_retention.py`, `tests/conftest.py`.
- Documentation updated: overview, contracts, queues, retention, telemetry,
  decisions, roadmap, test matrix, AGENTS/README, and
  [15-stage-1-report](15-stage-1-report.md).

**Verification**
- `python -m pytest -ra` → **63 passed, 1 skipped** (64 collected; the skip is
  the Windows symlink-privilege test; all others pass without
  GPU/network/cameras).
- `config/vision.example.yaml` validates: `load_config(...)` succeeds and
  resolves `hik_05_cam_192_168_1_64` override (8 FPS, sub source, plate main).
- Existing adapter/web/MediaMTX/compose files untouched.

**Exit criteria**
- [x] `pytest` passes without GPU/network.
- [x] Queue stress test proves bounded memory and latest-frame-wins.
- [x] Config template loads and validates; invalid configs fail clearly.
- [x] Retention tests run entirely in temp dirs.
- [ ] Soak harness consuming synthetic telemetry — deferred to Stage 3
      (`scripts/soak_test.py` remains a stub; telemetry primitives are ready).

## Stage 2 — Person/vehicle tracking MVP (code + tests complete; live smoke pending)

**Deliverables**
- `frame_sources.py`: RTSP via MediaMTX, reconnect/backoff, `FramePacket`.
- `detector.py`: TensorRT/ONNX loader, warm-up, batch inference, VRAM
  guard/degradation hooks.
- `tracker.py`: ByteTrack wrapper, normalized `TrackedDetection`, TTL/hits.
- `zones.py`: polygon gating + validation.
- `events.py`: rotating JSONL sink (bounded queue).
- `pipeline.py`, `service.py`, `vms_adapter.py`, `scripts/run_vision.py`.
- Local status endpoint (127.0.0.1) and telemetry integration.
- Unit tests for zones/tracker mapping/event rotation; integration smoke test
  with a recorded sample clip or a fake source (no live NVR required in CI).

**Implemented (2026-12-19)**
- All deliverables above are implemented; details and file map in
  [16-stage-2-report](16-stage-2-report.md).
- `frame_sources.py` (`CaptureWorker`, `ReconnectPolicy`, lazy `PyAvReader`),
  `detector.py` (`Detector`, lazy `UltralyticsBackend`, `FakeDetectorBackend`,
  `VramGuard`), `tracker.py` (ByteTrack-style tracker), `zones.py`
  (`ZoneMatcher`), `events.py` (`EventDispatcher`, `JsonlEventSink`),
  `pipeline.py` (`VisionPipeline`), `service.py` (`VisionService` + loopback
  status HTTP + telemetry sampler loop), `vms_adapter.py`
  (`CameraInventoryProvider`, MediaMTX URL resolution, selection),
  `scripts/run_vision.py` CLI (`--config`, `--camera`, `--dry-run`).
- Added `events.track_emit_interval_ms` (default 1000) to config/template/tests.
- Heavy GPU/RTSP backends import optional dependencies lazily; automated tests
  use fakes and synthetic frames.

**Verification**
- `python -m pytest` → **166 passed, 1 skipped, 167 collected** (Stage 1: 64
  collected; Stage 2 adds 103 tests across `test_zones.py` 18,
  `test_detector.py` 9, `test_tracker.py` 17, `test_frame_sources.py` 9,
  `test_events.py` 11, `test_pipeline.py` 12, `test_vms_adapter.py` 9,
  `test_service.py` 10, `test_run_vision.py` 8).
- `python -m compileall -q src vms_adapter.py scripts tests` passes.
- `scripts/run_vision.py --dry-run` validated against a fake adapter HTTP
  server; summary output contains no credentials or RTSP URLs.
- Existing adapter/web/MediaMTX/compose files untouched (verified by working
  tree scope; repo is not a git checkout).

**Exit criteria**
- [x] One camera end-to-end: synthetic `FramePacket` source → fake detector →
      tracks → JSONL events (automated in `test_service.py`).
- [x] A second camera added without code changes (config include/overrides;
      unit/integration tested with fake workers; live check in manual smoke).
- [x] Frame queues never exceed 2; stale drop counters increment under load
      (unit tests in `test_pipeline.py` / `test_frame_sources.py`).
- [ ] VRAM stays under budget during a 1-hour smoke run — **manual operator
      step on the RTX 5050 host** (see [16-stage-2-report](16-stage-2-report.md)
      §3; this host has no GPU/NumPy/PyAV stack).
- [x] Existing adapter/web/compose unchanged.

## Stage 3 — Plate gating + async OCR + soak

**Deliverables**
- `plate_gate.py`: confidence/size/sharpness/hits/cooldown/zone/budget gates,
  crop extraction, coalescing, counters.
- `ocr_worker.py` + `ocr_engine.py`: bounded worker, PaddleOCR/Tesseract/fake,
  timeout/retry/circuit breaker, normalization, per-track aggregation.
- `PlateOcrResult` events; crop retention.
- `scripts/soak_test.py`: real/synthetic sampling, pass/fail summary.
- Unit tests with fake OCR engine; gate matrix; aggregation; retention.

**Exit criteria**
- No OCR call for ungated/weak crops (assert counters).
- OCR never blocks tracking; queue bounded under burst.
- Aggregated results emitted with raw reads; dedupe/revise behavior tested.
- 24 h soak (or 1 h smoke) passes VRAM/queue/disk/latency thresholds.
- Existing stack unchanged.

## Stage 4 — Dataset, fine-tune, export

**Deliverables**
- `dataset.py` + `scripts/capture_dataset.py`: manifest, sampling, YOLO export.
- `split_by_clip.py` + `scripts/split_by_clip.py`: leak-free group split,
  `split.json`, assertions, CLI.
- `training.py` + `scripts/train_yolo.py`: GPU lock, preflight hashes, run
  metadata, bounded outputs.
- `export.py` + `scripts/export_tensorrt.py`: ONNX → TensorRT FP16, smoke test,
  model card, versioned path.
- `scripts/eval_model.py`: mAP/per-class/FP-per-hour/latency report.
- Unit tests for split leakage, GPU lock, metadata, export preflight.

**Exit criteria**
- Zero group overlap in split; reproducible with seed; missing clip_id fails.
- Fine-tuned engine beats or matches baseline on the held-out local test set.
- Engine stays within VRAM/FPS budget; rollback path documented.
- Training never runs concurrently with live service (lock enforced).
- Existing stack unchanged.

## Stage 5 — UI/API integration (explicit approval required)

**Deliverables (scope TBD)**
- Adapter proxy/SSE or WebSocket for server tracks/events.
- Web overlay consumes server tracks for selected cameras; timestamp alignment
  strategy implemented and measured.
- Optional compose `vision` service with GPU reservation and healthcheck.
- Alert/event history UI (optional).
- End-to-end latency/alignment tests; load test with the wall open.

**Exit criteria**
- Existing camera playback/PTZ/browser tracking unaffected.
- Boxes align within an agreed tolerance; documented behavior for HLS latency.
- No public exposure of the vision service; auth/reverse-proxy plan documented.
- Full-stack soak passes.

## Stage 6 — Optional BoT-SORT/ReID

Only if Stage 2/4 metrics show unacceptable ID switches/fragmentation.
- Add CMC/ReID behind a config flag with a measured VRAM/latency cost.
- Side-by-side evaluation vs ByteTrack; keep ByteTrack default if no clear win.

## Cross-stage quality gates

- [ ] Docs updated before/with code.
- [ ] Unit tests added; `pytest` green.
- [ ] Soak/telemetry still works (once Stage 3 lands).
- [ ] No unbounded queues/buffers/logs.
- [ ] VRAM budget respected and measured.
- [ ] Existing stack unchanged unless scoped.
- [ ] Stage report + wait for approval before the next stage.

## Suggested approval order

1. Approve Stage 1 (pure Python, no hardware risk).
2. Approve Stage 2 after reviewing the detector/tracker choices and camera list.
3. Approve Stage 3 after a 1-hour smoke run on one camera.
4. Approve Stage 4 after the dataset/clip source is confirmed.
5. Approve Stage 5 only after server tracks are stable and alignment strategy is
   agreed.
