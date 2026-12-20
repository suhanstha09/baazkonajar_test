# Documentation Index

## Existing VMS docs

- [Root README](../README.md) — single-node stack quick start and ports.
- [Adapter README](../adapter/README.md) — MediaMTX path sync, API, PTZ.
- [Web README](../web/README.md) — Next.js UI, browser-side tracking, plate scan.

## Vision pipeline docs (Stage 1 + Stage 2 tracking MVP implemented; later stages pending)

Start with [`vision-pipeline/00-overview.md`](vision-pipeline/00-overview.md).
Status: Stage 1 primitives and Stage 2 person/vehicle tracking MVP (capture,
detector wrapper, ByteTrack-style tracker, zones, JSONL events, pipeline,
service, `vms_adapter.py`, `scripts/run_vision.py`) are implemented and tested
with fakes; live GPU smoke, plate OCR, datasets, training, and soak remain
pending (see [`vision-pipeline/16-stage-2-report.md`](vision-pipeline/16-stage-2-report.md)).

| Doc | Contents |
|---|---|
| [00-overview](vision-pipeline/00-overview.md) | Goals, non-goals, constraints, current repo baseline, status |
| [01-architecture](vision-pipeline/01-architecture.md) | Component and process model, data flow, VRAM budget, failure isolation |
| [02-contracts](vision-pipeline/02-contracts.md) | `FramePacket`, `TrackedDetection`, `PlateOcrResult` schemas and invariants |
| [03-runtime-queues-and-gpu](vision-pipeline/03-runtime-queues-and-gpu.md) | Bounded queues, drop policies, batching, VRAM guardrails |
| [04-detection-tracking](vision-pipeline/04-detection-tracking.md) | Detector classes, ByteTrack baseline, optional BoT-SORT, zones |
| [05-plate-gating-and-ocr](vision-pipeline/05-plate-gating-and-ocr.md) | Pre-OCR gate, crop rules, async worker, per-track aggregation |
| [06-dataset-and-splitting](vision-pipeline/06-dataset-and-splitting.md) | Clip IDs, leak-free split algorithm, dataset layout, CLI contract |
| [07-training-and-export](vision-pipeline/07-training-and-export.md) | Offline training separation, YOLO fine-tune, TensorRT export, evaluation |
| [08-retention-and-storage](vision-pipeline/08-retention-and-storage.md) | 1 TB disk budget, TTL rotation, emergency free-space guard, atomic writes |
| [09-telemetry-and-soak](vision-pipeline/09-telemetry-and-soak.md) | Metrics, soak test behavior, acceptance criteria |
| [10-vms-integration](vision-pipeline/10-vms-integration.md) | How `vms_adapter.py` plugs into adapter/MediaMTX/web without breakage |
| [11-roadmap-and-stages](vision-pipeline/11-roadmap-and-stages.md) | Stage-by-stage deliverables, tests, exit criteria, status |
| [12-risks-and-decisions](vision-pipeline/12-risks-and-decisions.md) | Decision log (proposed/accepted) and risk register |
| [13-reference-patterns](vision-pipeline/13-reference-patterns.md) | Reference repos, what to adapt, license caution |
| [14-operations-runbook](vision-pipeline/14-operations-runbook.md) | Lifecycle, daily checks, camera onboarding, model rollout/rollback, troubleshooting |
| [15-stage-1-report](vision-pipeline/15-stage-1-report.md) | Stage 1 scope, files changed, test results, decisions, next-stage preview |
| [16-stage-2-report](vision-pipeline/16-stage-2-report.md) | Stage 2 in-progress log, files changed, test results, decisions |

## Related docs

- [Vision pipeline config template](../config/vision.example.yaml) — every knob
  documented inline; validated by the Stage 1 loader.
- [Vision package modules](../src/vms_vision/) — Stage 1 modules implemented;
  remaining files are docstring-only stubs.
- [Test matrix and results](../tests/README.md).
- [Agent rules](../AGENTS.md).
