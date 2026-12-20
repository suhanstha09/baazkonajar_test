# 00 — Overview

**Status:** Stage 2 person/vehicle tracking MVP implemented and unit-tested
with fakes (`frame_sources`, `detector`, `tracker`, `zones`, `events`,
`pipeline`, `service`, `vms_adapter`, `scripts/run_vision.py`); plate OCR,
datasets, training, and the soak harness remain Stage 3–4. Operator 1-hour live
GPU smoke is still pending (see
[16-stage-2-report](16-stage-2-report.md)).

**Last updated:** 2026-12-19

## 1. Purpose

Add a server-side vision pipeline to the existing single-node VMS that provides:

1. **Person & vehicle tracking** across camera feeds.
2. **License-plate detection & tracking**, gated before OCR.
3. **Async plate OCR**, non-blocking and aggregated per track.
4. **Clip-grouped dataset export & splitting** that cannot leak frames from the
   same clip/event window across train/val/test.
5. **Offline YOLO fine-tuning** and TensorRT export, separated from 24/7
   inference.
6. **Bounded resource usage**: 8 GB dedicated VRAM, 32 GB RAM, 1 TB disk, with
   telemetry and a soak-test harness.

The existing Node adapter, MediaMTX ingest, Next.js UI, browser-side tracking,
and plate scan remain untouched until an explicitly scoped integration stage.

## 2. Non-goals (for the first implementation pass)

- Multi-node clustering, cloud inference, or remote training orchestration.
- Replacing MediaMTX, the Node adapter, or the web UI.
- Training a model from scratch (fine-tune pretrained weights instead).
- Recording video (the vision pipeline consumes clips; it does not become the
  recorder).
- Continuous OCR of every frame (OCR is gated and on-demand per track).
- Face recognition in the initial pipeline (existing browser watchlist stays
  as-is; revisit later if needed).
- Internet exposure of any new service.

## 3. Hardware & runtime constraints

| Resource | Constraint | Design consequence |
|---|---|---|
| GPU | RTX 5050, **8 GB dedicated GDDR6 VRAM** | Hard inference VRAM budget; no PCIe spillover; one GPU worker; small batch sizes; FP16 TensorRT; OCR on CPU by default |
| CPU | Intel Core i7-14700K | Handles FFmpeg/PyAV decode, sharpness checks, OCR, retention, and DB work |
| RAM | 32 GB | Bounded frame queues, crop queues, and event buffers; no unbounded accumulation |
| Disk | 1 TB total | Explicit per-category budgets + TTL rotation; minimum free-space reserve; datasets/runs are capped |
| GPU scheduling | Live 24/7 inference vs offline training | Training never runs concurrently with the live service on the same GPU |

## 4. Design principles

1. **Contracts isolate internals.** Everything crossing module boundaries uses
   the plain types in `src/vms_vision/contracts.py`.
2. **Latest-frame-wins.** Per-camera frame queues have `maxsize=2`; stale frames
   are dropped and counted, never queued without bound.
3. **Track before OCR.** Plate crops are only enqueued after confidence, pixel
   size, sharpness, track-hit, and cooldown gates pass.
4. **No leakage in datasets.** Splits group by `clip_id` or event window.
5. **VRAM is capped, not hoped for.** A budget is configured and monitored;
   the pipeline degrades before the driver spills to shared memory.
6. **Disk space is a feature.** Retention, rotation, and emergency mode are
   part of the runtime, not an afterthought.
7. **Incremental and reversible.** Each stage is small, testable, documented,
   and stops at a review checkpoint.
8. **Observe everything.** Dedicated VRAM, queue depths, latency percentiles,
   drop counters, reconnects, OCR outcomes, and disk free are logged.

## 5. Current repository baseline (checked 2026-12-19)

```text
NVRs (RTSP/TCP) → MediaMTX (RTSP 8554 / HLS 8888 / WebRTC 8889)
                    → Node adapter (Fastify, 3002 host / 3000 container)
                    → Next.js web UI (3000 compose / 3001 dev)
```

- `adapter/` resolves camera inventory from `adapter/config/cameras.yaml`,
  syncs MediaMTX paths, and exposes `/api/cameras`, `/api/cameras/:id`,
  `/api/cameras/:id/streams`, `/api/nvrs`, `/api/sync`,
  `/api/cameras/:id/ptz`, `/health`.
  - Each NVR camera gets paths `<id>` (sub) and `<id>_main`, plus on-demand
    HEVC→H.264 transcode paths when needed.
  - Embed cameras (`kind: embed`, e.g. `fleet_01_vehicle_live`) have no
    MediaMTX paths and must be skipped by the vision pipeline.
- `web/` runs all current AI in the browser:
  - MediaPipe EfficientDet-Lite2 + BlazeFace on one camera
    (`hik_05_cam_192_168_1_64`).
  - face-api.js watchlist in `localStorage`.
  - On-demand D-FINE plate ONNX + Tesseract via ONNX Runtime Web.
- **No clip recording exists in this repository yet.** The spec's requirement
  to preserve clip recording is therefore an integration boundary that must be
  confirmed before Stage 4. See §7.

## 6. Proposed runtime shape (not built yet)

```text
MediaMTX RTSP ──▶ capture threads (one per camera, bounded latest-frame queue)
                       │
                       ▼
             single GPU inference worker (batched TensorRT YOLO)
                       │
                       ▼
             per-camera ByteTrack + zone filter
                       │                    │
                       ▼                    ▼
              person/vehicle events    plate gate (conf/size/sharp/hits/cooldown)
                       │                    │
                       │                    ▼
                       │           bounded OCR queue (coalesced per track)
                       │                    │
                       │                    ▼
                       │           CPU OCR worker → per-track aggregation
                       ▼                    ▼
               event sink (JSONL/SQLite) ◀── PlateOcrResult
                       │
             retention worker + telemetry sampler + soak test
```

See [01-architecture](01-architecture.md) for details.

## 7. Open assumptions to confirm before implementation

| # | Assumption / question | Impact | Needed by |
|---|---|---|---|
| A1 | Where will clip recording live, and what format/manifest identifies `clip_id`? | Dataset splitting, retention boundaries, not breaking recorder | Stage 4 (dataset) |
| A2 | Which cameras should run server-side vision first? All NVR cameras, or a priority subset? | VRAM/FPS budget, NVR load | Stage 2 |
| A3 | Should the Python service read MediaMTX RTSP (`rtsp://…:8554/<id>`) as planned? | Ingest design, NVR load, on-demand paths | Stage 2 |
| A4 | OCR engine choice for Nepali + English plates: PaddleOCR vs Tesseract vs both? | CPU budget, accuracy, dependency size | Stage 3 |
| A5 | How will tracks reach the UI — JSONL only first, then adapter WebSocket/proxy? | Integration scope | Stage 5 |
| A6 | Is AGPL acceptable for the detector (Ultralytics YOLO), or should the license-safe alternative (D-FINE/YOLOX) be used? | Base model choice | Stage 4 |
| A7 | Where are event/snapshot JSONL/SQLite files exposed for operators? | Observability | Stage 2 |

## 8. Document map

| Doc | Read it for |
|---|---|
| [01-architecture](01-architecture.md) | Processes, threads, data flow, VRAM budget, failure isolation |
| [02-contracts](02-contracts.md) | Exact planned fields/invariants for the three boundary contracts |
| [03-runtime-queues-and-gpu](03-runtime-queues-and-gpu.md) | Queue sizes, drop policy, batching, VRAM guardrails |
| [04-detection-tracking](04-detection-tracking.md) | Detector, tracker, zones |
| [05-plate-gating-and-ocr](05-plate-gating-and-ocr.md) | Plate gate, crop normalization, async OCR, aggregation |
| [06-dataset-and-splitting](06-dataset-and-splitting.md) | Clip IDs, leak-free split, dataset layout, CLI |
| [07-training-and-export](07-training-and-export.md) | Offline training, GPU lock, TensorRT export, evaluation |
| [08-retention-and-storage](08-retention-and-storage.md) | Disk budgets, TTL, rotation, emergency mode |
| [09-telemetry-and-soak](09-telemetry-and-soak.md) | Metrics, soak script, pass/fail thresholds |
| [10-vms-integration](10-vms-integration.md) | `vms_adapter.py`, MediaMTX/adapter/web touch points |
| [11-roadmap-and-stages](11-roadmap-and-stages.md) | Stage gates, deliverables, tests |
| [12-risks-and-decisions](12-risks-and-decisions.md) | Decision log and risk register |
| [13-reference-patterns](13-reference-patterns.md) | Reference repos and what to adapt |
| [14-operations-runbook](14-operations-runbook.md) | Lifecycle, daily checks, camera onboarding, model rollout, troubleshooting |
| [15-stage-1-report](15-stage-1-report.md) | Stage 1 deliverables, test results, decisions, and Stage 2 preview |
| [16-stage-2-report](16-stage-2-report.md) | Stage 2 in-progress log, files changed, test results, decisions |

## 9. Current status

- [x] Stage 0: skeleton directories, module docstrings, config template,
      documentation set, test matrix, this overview.
- [x] Stage 1 (foundations): `contracts.py`, `config.py`, `queues.py`,
      `telemetry.py`, `retention.py` implemented; 63 unit tests pass, 1 skipped
      (64 collected; Windows hosts without symlink privilege skip one test).
      See [15-stage-1-report](15-stage-1-report.md).
- [ ] Stage 2+: not started. Wait for explicit user go-ahead; see
      [11-roadmap-and-stages](11-roadmap-and-stages.md).
