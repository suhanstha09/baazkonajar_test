# AGENTS.md — Single-Node VMS Person, Vehicle & License Plate Pipeline

> **Status: Stage 2 code + tests complete — awaiting operator live smoke and
> approval before Stage 3.** Stage 1 foundations (`contracts.py`, `config.py`,
> `queues.py`, `telemetry.py`, `retention.py`) and Stage 2 runtime modules
> (`frame_sources.py`, `detector.py`, `tracker.py`, `zones.py`, `events.py`,
> `pipeline.py`, `service.py`, `vms_adapter.py`, `scripts/run_vision.py`) are
> implemented and tested with fakes/synthetic frames (166 passed, 1 skipped,
> 167 collected). The 1-hour live GPU smoke is a manual operator step. See
> `docs/vision-pipeline/16-stage-2-report.md`. Do **not** begin Stage 3+ until
> the user gives an explicit go-ahead.
>
> Documentation index: [`docs/README.md`](docs/README.md)
> Implementation roadmap: [`docs/vision-pipeline/11-roadmap-and-stages.md`](docs/vision-pipeline/11-roadmap-and-stages.md)

## Objective

Integrate person tracking, vehicle/license-plate detection and tracking, async
license-plate OCR, clip-grouped dataset splitting, and offline YOLO fine-tuning
into an existing single-node VMS without breaking existing stream ingest, clip
recording, or UI/logging.

## Hardware & Runtime Constraints

- **GPU:** NVIDIA RTX 5050 with **8 GB dedicated GDDR6 VRAM**. Treat 8 GB
  dedicated VRAM as the hard high-speed limit; **avoid shared system RAM
  spillover over PCIe**.
- **CPU & RAM:** Intel Core i7-14700K, **32 GB system RAM**. Use RAM for
  bounded frame ring buffers, queues, and CPU/DB tasks.
- **Disk:** **1 TB total storage**. Implement explicit retention/rotation so
  clips, crops, and logs cannot exhaust disk space.
- **Execution Separation:** Keep **offline model training separate from live
  24/7 inference** so training and live streams do not contend for VRAM or
  compute.

## Reference Patterns to Adapt (Do Not Blindly Copy)

- Use **manikandan-mk007/ai-vehicle-recognition-system** ideas for modular
  model paths and API/event separation.
- Use **K-saif/PlateVision-AI** (`ocr_worker.py` style) ideas for non-blocking
  background OCR queues and region/zone gating.
- Use **NirAharon/BoT-SORT** ideas **only if** stronger track
  association/CMC/Re-ID is needed alongside ByteTrack.

> Verify each reference repository's license before reusing any code. Prefer
> adapting ideas with clean-room implementations. See
> [`docs/vision-pipeline/13-reference-patterns.md`](docs/vision-pipeline/13-reference-patterns.md).

## Architecture & Coding Rules

- Isolate VMS internals behind `src/vms_vision/contracts.py`: keep
  `FramePacket`, `TrackedDetection`, and `PlateOcrResult` clean. Adapter code
  in `vms_adapter.py` bridges to the existing VMS.
- **Bounded queues only:** Per-camera inference queues must drop stale frames
  (`maxsize=2` or latest-frame-wins) rather than growing unboundedly.
- **Gate license plates before OCR:** Only enqueue crops for `license_plate`
  above confidence threshold, above minimum pixel width/height, passing
  sharpness check, and meeting minimum track hits/cooldown. Aggregate OCR reads
  per `track_id` in the async worker.
- **Prevent dataset leakage:** `split_by_clip.py` must group splits by
  `clip_id` (or event window), never randomly across consecutive frames from
  the same pass.
- **Keep changes incremental:** Make small, testable edits per stage; include
  unit tests and a soak/telemetry script (`scripts/soak_test.py`) that logs
  dedicated VRAM, queue depths, latency, and disk free space.

## Repository Orientation (current state)

| Path | Role | Status |
|---|---|---|
| `adapter/` | Node.js/Fastify control-plane adapter; MediaMTX path sync, camera inventory, PTZ | Existing — do not break |
| `web/` | Next.js UI; live wall, fullscreen player, browser-side MediaPipe/face-api/plate scan | Existing — do not break |
| `docker-compose.yml` | Single-node stack: MediaMTX + adapter + web | Existing — do not break |
| `src/vms_vision/` | New Python vision pipeline package | **Stage 1 foundations + Stage 2 tracking MVP implemented**; OCR/dataset/training/export modules remain stubs |
| `vms_adapter.py` | Python bridge between vision pipeline and existing VMS | **Implemented** (Stage 2; adapter inventory, MediaMTX URL resolution, selection) |
| `scripts/` | Operational, dataset, training, and soak-test entry points | `run_vision.py` **implemented** (Stage 2); dataset/training/soak scripts remain stubs |
| `config/vision.example.yaml` | Documented configuration template | Validated by Stage 1 loader (`config.py`) + `events.track_emit_interval_ms` (Stage 2) |
| `docs/vision-pipeline/` | Design, contracts, operations, roadmap, and stage reports | Written (Stage 0 + Stage 1 + Stage 2 reports) |
| `tests/` | Unit/integration tests | **Stage 1 + Stage 2 suites** (166 passed, 1 skipped; 167 collected) |

### Known gaps between this spec and the current repository

1. **No clip recorder exists in this repository yet.** The spec mentions
   preserving existing clip recording. The vision pipeline treats clips as an
   external, read-only input (`data/vision/clips/` or a configured recorder
   directory) and adds its own retention only for vision-owned artifacts.
   Confirm the recorder path and format at Stage 4 before wiring datasets.
2. **The Python package is partially implemented.** Stage 1 and Stage 2
   runtime modules exist with unit/integration tests using fakes; OCR, dataset,
   training, export, retention sweeper wiring, and `scripts/soak_test.py` remain
   stubs (Stages 3–4). Runtime dependencies beyond PyYAML are still unpinned
   planning artifacts until verified on the RTX 5050 host; the 1-hour live GPU
   smoke is a manual operator step.
3. **No UI/event endpoint for server-side tracks exists yet.** The service emits
   events to a local JSONL sink; adapter/web integration is a later, separately
   approved stage.

## Working Rules for Future Stages

1. **Documentation first.** Before or alongside each stage, update the relevant
   doc under `docs/vision-pipeline/` and the status table in
   `11-roadmap-and-stages.md`. Record new decisions in `12-risks-and-decisions.md`.
2. **Stage-gated changes.** Implement one stage at a time. Each stage must list
   its deliverables, unit tests, and exit criteria in the roadmap before coding
   starts.
3. **No heavy imports in `contracts.py`.** Contracts are pure dataclasses/enums
   with no CUDA, camera, OCR, or web dependencies.
4. **Bounded everything.** Every queue, buffer, cache, log, and dataset write
   has an explicit bound or retention rule. No unbounded lists of frames or
   OCR crops.
5. **VRAM is a hard budget.** Inference must stay within the configured
   dedicated-VRAM budget; measure with NVML and degrade batch size/resolution
   instead of spilling to shared memory.
6. **Async OCR never blocks tracking.** Plate OCR runs on a worker with a
   bounded queue and per-track coalescing.
7. **Leak-free datasets.** Any split script groups by `clip_id`/event window
   and fails loudly if a clip cannot be identified.
8. **Existing stack stays intact.** Do not change existing adapter routes,
   MediaMTX paths, web behavior, or ports unless a stage explicitly says so.
9. **Tests and soak telemetry are required.** Each implemented module gets unit
   tests. The pipeline must be measurable with `scripts/soak_test.py` (dedicated
   VRAM, queue depths, latency, disk free).
10. **Stop at the checkpoint.** At the end of each stage, report what changed,
    test results, and what the next stage would touch; wait for approval.

## Planned Layout (skeleton created in Stage 0; Stage 1 modules implemented)

```text
AGENTS.md
pyproject.toml
vms_adapter.py
config/
  vision.example.yaml
src/vms_vision/
  __init__.py
  contracts.py        # FramePacket, TrackedDetection, PlateOcrResult
  config.py           # config loading/validation
  queues.py           # bounded latest-frame / OCR / event queues
  frame_sources.py    # RTSP -> FramePacket capture (MediaMTX)
  detector.py         # YOLO / ONNX runtime detector wrapper
  tracker.py          # ByteTrack primary (BoT-SORT optional)
  zones.py            # polygon/region gating
  plate_gate.py       # pre-OCR gating (confidence, size, sharpness, hits, cooldown)
  ocr_worker.py       # async bounded OCR queue + per-track aggregation
  ocr_engine.py       # PaddleOCR / Tesseract adapters
  pipeline.py         # per-camera pipeline wiring
  service.py          # process entry point, shutdown, watchdogs
  events.py           # event sinks (JSONL / SQLite / webhook)
  retention.py        # disk budgets, TTL rotation, emergency free-space guard
  telemetry.py        # VRAM, queue, latency, disk metrics
  dataset.py          # clip discovery + label export
  split_by_clip.py    # clip-grouped train/val/test split
  training.py         # offline YOLO fine-tune wrapper
  export.py           # ONNX / TensorRT engine export
scripts/
  run_vision.py
  soak_test.py
  split_by_clip.py
  capture_dataset.py
  train_yolo.py
  export_tensorrt.py
  eval_model.py
tests/                # unit tests (planned matrix in tests/README.md)
data/vision/          # runtime-owned data (clips, crops, plates, events, datasets, models)
logs/vision/          # rotating logs/telemetry
docs/vision-pipeline/ # all design, operations, and stage-report documentation
```

**Stage 1 implemented:** `contracts.py`, `config.py`, `queues.py`, `telemetry.py`,
`retention.py` plus `tests/` (see `docs/vision-pipeline/15-stage-1-report.md`).
**Stage 2 implemented:** `frame_sources.py`, `detector.py`, `tracker.py`,
`zones.py`, `events.py`, `pipeline.py`, `service.py`, `vms_adapter.py`,
`scripts/run_vision.py` plus `tests/` (see
`docs/vision-pipeline/16-stage-2-report.md`; live GPU smoke pending).
OCR, dataset, training, export, and soak modules/scripts remain docstring-only
stubs for Stages 3–4.

## Definition of Done for Any Coding Stage

- [ ] Relevant docs updated (design, config template, roadmap status, decisions).
- [ ] Unit tests added and passing for new logic (no GPU required for pure
      queue/gate/split/retention tests).
- [ ] `scripts/soak_test.py` still runs and reports VRAM, queue depth, latency,
      and disk free.
- [ ] Existing stack unchanged (adapter, web, MediaMTX config, compose) unless
      the stage explicitly scopes an integration edit.
- [ ] No secret values or camera credentials written to tracked files.
- [ ] Report left for the user; next stage not started.
