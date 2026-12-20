# 12 — Risks and Decisions

**Status:** living document. Update whenever a stage makes or changes a decision.

## Decision log

| ID | Decision | Status | Rationale | Revisit when |
|---|---|---|---|---|
| D-001 | Build a Python sidecar (`src/vms_vision/` + `vms_adapter.py`) rather than embedding inference in the Node adapter | Accepted (Stage 2) | Python CV/ML ecosystem, process isolation, no changes to existing adapter routes | Adapter needs synchronous track access |
| D-002 | Read video from MediaMTX RTSP paths, not directly from NVRs | Accepted (Stage 2) | Reuses on-demand paths, single ingest policy, no duplicate NVR credentials | MediaMTX becomes a bottleneck |
| D-003 | YOLO11s fine-tuned from COCO as the baseline detector | Proposed | Best tooling/export, fits 8 GB at 640–960; AGPL acceptable for internal use | License changes or accuracy/speed target missed |
| D-004 | ByteTrack first; BoT-SORT/ReID only if metrics justify | Accepted (Stage 2) | Low cost, proven, fits VRAM; ReID adds model/VRAM/latency | ID-switch rate unacceptable on review clips |
| D-005 | Plate OCR runs on CPU (PaddleOCR/Tesseract), gated and async | Proposed | Preserves VRAM for detection; OCR is bursty; protects latency | CPU can't meet OCR throughput or accuracy |
| D-006 | Events go to rotating JSONL first; SQLite optional | Accepted in part (Stage 2: JSONL only; see D-019) | Zero integration risk, easy debugging/eval; adapter/web untouched | UI needs live/queryable events |
| D-007 | Dataset splits group by `clip_id`/event window, never frame-random | Accepted (spec) | Prevents near-duplicate leakage | — |
| D-008 | Live inference and training are mutually exclusive on the GPU | Accepted (spec) | 8 GB cannot reliably host both; avoids OOM/contention | Separate training machine/GPU |
| D-009 | No clip recorder exists in this repo yet; treat clips as external read-only input | Proposed | Avoids inventing a recorder; preserves future integration | Recorder added/confirmed (A1) |
| D-010 | Stage-gated implementation with a stop/report checkpoint | Accepted (user) | Keeps changes reviewable and reversible | — |
| D-011 | Vision config lives in `config/vision.yaml`, not `adapter/config/cameras.yaml` | Proposed | Avoids coupling to the Node adapter's schema and restart behavior | A unified config is explicitly desired |
| D-012 | No UI changes until Stage 5 approval | Proposed | Prevents breaking the working VMS; alignment strategy needs measurement | Server tracks proven stable |
| D-013 | Stage 1 foundations stay stdlib-only; YAML config loading uses optional PyYAML with JSON fallback | Accepted (Stage 1) | Tests/CI run without GPU/NumPy; only the config loader needs a parser dependency | Packaging/install requirements are pinned for Stage 2 |
| D-014 | `FramePacket.image` is typed `Any` in `contracts.py`; shape is validated only if `.shape` exists | Accepted (Stage 1) | Keeps contracts free of NumPy/OpenCV imports while still rejecting mismatched real frames | Runtime image type needs stricter protocol |
| D-015 | Queues are custom `threading.Condition` primitives: latest-frame-wins `LatestFrameQueue` (default 2), `BoundedQueue` with drop-oldest/reject, and score-based keyed `CoalescingQueue` | Accepted (Stage 1) | Non-blocking producers, deterministic bounded counts/statuses, testable without GPU | Runtime throughput requires a different structure |
| D-016 | Telemetry primitives use injectable VRAM/disk readers, sorted-key metric labels, and fixed-count JSONL rotation (`<path>`, `.1`…); primitives own no background thread | Accepted (Stage 1) | Deterministic unit tests, no GPU dependency, service controls sampling cadence | Soak harness needs a different schema |
| D-017 | Retention sweeper is configured in bytes/seconds with per-category roots; deletes are root-confined and skip symlinks; config-to-policy mapping is deferred to Stage 3 service wiring | Accepted (Stage 1) | Prevents accidental deletion outside vision artifacts; keeps config units human-friendly | Category taxonomy changes |
| D-018 | `VisionService` loads `config/vision.yaml` once at startup; config changes require a restart. Inventory and detector startup retry in-process | Accepted (Stage 2) | Simple, deterministic lifecycle and safe shutdown; avoids partial live reload semantics while camera/tracker state is in flight | Operator needs hot reload without interrupting cameras |
| D-019 | Stage 2 event sink supports rotating JSONL (`JsonlEventSink`) and `null` only; `sqlite`/`webhook` raise `EventError` until a later stage | Accepted (Stage 2) | Keeps Stage 2 zero-integration and bounded; avoids silently unimplemented sinks | UI/event history or webhook integration is scoped |
| D-020 | Zone gating: boundary-inclusive point-in-polygon; default anchor `bottom_center` (config `zones.anchor` overrides); empty zone `labels` matches all; no zones on a camera passes all detections and `zones_required` without zones is a config error | Accepted (Stage 2) | Matches ground-contact semantics and keeps config validation explicit | Anchor/dwell/loitering requirements change |
| D-021 | Heavy detector/RTSP dependencies are lazy optional imports behind interfaces; automated tests use `FakeDetectorBackend`, scripted frame readers, and synthetic frames | Accepted (Stage 2) | CI/host can run the full suite without GPU/NumPy/PyAV; real integrations remain smoke-tested by the operator | Runtime dependency pinning changes |
| D-022 | MediaMTX RTSP URLs are built from `runtime.mediamtx_rtsp_base` (`<camera_id>` sub, `<camera_id>_main` main), not copied from adapter DTO stream URLs; adapter API key comes from env only | Accepted (Stage 2) | Single ingest policy through MediaMTX and no secrets persisted in config/cache/logs/events | MediaMTX path naming changes |
| D-023 | Local status HTTP (`/status`, `/health`) is loopback-only (`127.0.0.1`/`::1`/`localhost`), non-GET → 405, unknown path → 404, `/health` 503 unless `running`/`degraded`; responses are secret-free; non-loopback bind rejected when status enabled | Accepted (Stage 2) | Operator visibility without exposing camera/event metadata or credentials publicly | Approved reverse-proxy/auth plan in Stage 5 |
| D-024 | VRAM guard hysteresis: WARN halves effective batch, HARD forces batch 1; downward level changes apply immediately, upward recovery requires 2 consecutive lower samples | Accepted (Stage 2) | Prevents batch-size thrash near the 8 GB budget while reacting fast to pressure | Soak telemetry shows slower recovery needed |

## Open decisions (need user input before the relevant stage)

| ID | Question | Needed by |
|---|---|---|
| Q-001 | Is Ultralytics AGPL acceptable, or must the detector be D-FINE/RT-DETR/YOLOX? | Stage 4 (and engine choice in Stage 2) |
| Q-002 | Which cameras are enabled first, and at what FPS? | Stage 2 |
| Q-003 | Where will clips live and how is `clip_id` encoded? | Stage 4 |
| Q-004 | PaddleOCR vs Tesseract for Nepali/English plates? | Stage 3 |
| Q-005 | Is server-side box overlay in the UI required, and with what latency tolerance? | Stage 5 |
| Q-006 | Where should events be stored long-term (JSONL only, SQLite, Postgres)? | Stage 5 |
| Q-007 | What is the privacy/retention policy for plate crops and person images? | Stage 3/5 |

## Risk register

| ID | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R-001 | VRAM spillover/OOM on 8 GB under multi-camera load | Medium | High | Budget + NVML telemetry, single GPU worker, batch/resolution degradation ladder, soak test |
| R-002 | NVR/RTSP overload from 24/7 pulls | Medium | High | Read via MediaMTX, enable subset of cameras, monitor reconnects/load, per-camera FPS caps |
| R-003 | Queue/memory leak over long runs | Medium | High | Bounded queues, latest-frame-wins, soak assertions, no frame retention |
| R-004 | OCR blocks or overloads CPU | Medium | Medium | Async bounded queue, coalescing, per-camera budget, timeouts/circuit breaker, CPU-only |
| R-005 | Dataset leakage inflates metrics | High if unguarded | High | Mandatory clip grouping, assertions, tests, split manifest |
| R-006 | Plate reads inaccurate (angle/distance/IR) | High | Medium | Gate on size/sharpness, multi-read aggregation, main-stream crops, document limits |
| R-007 | Night/IR false positives | High | Medium | Local fine-tuning with hard negatives, zones, per-camera thresholds, validation by time-of-day |
| R-008 | TensorRT engine incompatible after driver/GPU change | Medium | Medium | Rebuild on target, versioned engines, ONNX fallback, model card |
| R-009 | Disk exhaustion from crops/logs/datasets | Medium | High | Category caps, TTL, rotation, emergency free-space guard, 1 TB budget |
| R-010 | Existing VMS regressions | Low if staged | High | No changes to adapter/web/compose until scoped Stage 5; smoke tests |
| R-011 | AGPL/license violation | Low internal / medium distribution | High | License review, permissive alternatives, document in model card |
| R-012 | Privacy/legal exposure (faces/plates/person images) | Medium | High | Retention limits, access control, policy decision before Stage 5, no public exposure |
| R-013 | Overlay misalignment with delayed HLS playback | High | Medium | Keep browser inference for live boxes initially; WebRTC + timestamp alignment later |
| R-014 | Single-node failure (power/disk/GPU) | Medium | High | Systemd/Docker restart policy, health checks, watchdog, documented recovery |
| R-015 | Training/live contention | Medium | High | GPU lock, mutually exclusive runbook, separate envs |

## Assumptions to validate

- A1 clip recorder path/format (`clip_id` source).
- A2 first camera set and FPS budget.
- A3 MediaMTX RTSP source URLs and on-demand behavior under continuous reads.
- A4 OCR engine/languages availability and disk footprint.
- A5 UI integration need and latency tolerance.
- A6 license choice for detector/OCR/ReID weights.
- A7 operator access to events/status (local-only vs proxied).

Stage 1 status: D-013–D-017 accepted and verified by 63 passing unit tests
(1 Windows symlink test skipped; 64 tests collected); no assumption was resolved
and no live-stack file was modified.

Stage 2 status (2026-12-19): D-018–D-024 accepted and verified with fakes
(166 passed, 1 skipped, 167 collected); D-001/D-002/D-004 accepted and D-006
accepted only for JSONL. D-003 and D-005 remain proposed (license/engine
choices Q-001/Q-004); D-009/A1 (clip recorder) remains open; A2 (first camera
set/FPS) still needs operator config; A3 live MediaMTX on-demand behavior and
the 1-hour GPU smoke remain manual operator checks. No live-stack file was
modified.

## Change process

1. Add a decision row with status `proposed`.
2. Implement only after the relevant stage is approved; mark `accepted` when
   merged and tested.
3. If a decision changes, keep the old row and add a superseding row rather
   than rewriting history.
4. Update the affected design doc and the roadmap in the same change.
