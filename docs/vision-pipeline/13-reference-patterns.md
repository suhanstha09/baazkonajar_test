# 13 — Reference Patterns (Adapt Ideas, Do Not Blindly Copy)

**Status:** Stage 0 notes. No reference code has been copied.

## 1. Why this doc exists

The implementation should learn from proven open-source designs without
importing unknown licenses, dead code, or incompatible assumptions. For every
reference: read the license, understand the pattern, then implement a
clean-room version that fits this repo's contracts, bounded-resource rules, and
8 GB VRAM budget.

## 2. manikandan-mk007/ai-vehicle-recognition-system

**What to adapt (ideas):**
- Separation of **model loading/paths** from **pipeline/API** concerns: model
  registry/config, detector, recognizer, and event/API layers do not bleed into
  each other.
- Explicit **model artifact paths** and configuration instead of hard-coded
  weights in pipeline code.
- **API/event separation**: detection/tracking emits events; a separate layer
  exposes them (HTTP/WebSocket/queue), so the core pipeline is testable without
  the web server.
- Vehicle/person recognition organized as modular stages rather than one
  monolithic script.

**How it maps here:**
| Reference idea | Our module |
|---|---|
| Model path/config separation | `config.py`, `detector.py`, `export.py` |
| Detector/tracker pipeline split | `detector.py`, `tracker.py`, `pipeline.py` |
| Event/API separation | `events.py`, `vms_adapter.py`, future adapter proxy |
| Modular vehicle recognition | plate branch (`plate_gate.py`, `ocr_worker.py`) |

**Caution:** Verify the repository license and dependency versions before
copying anything. Prefer reimplementing the structure, not the code.

## 3. K-saif/PlateVision-AI (`ocr_worker.py` style)

**What to adapt (ideas):**
- **Non-blocking OCR:** detection/tracking continues while a background worker
  consumes OCR jobs.
- **Bounded job queue** with workers, timeouts, and failure isolation.
- **Region/zone gating** before OCR: only relevant crops are processed.
- **Result association** back to a detection/track id, rather than fire-and-
  forget OCR text.
- Operational logging of OCR latency/failures.

**How it maps here:**
| Reference idea | Our module |
|---|---|
| Background OCR worker | `ocr_worker.py` |
| Bounded job queue | `queues.py` OCR queue, coalescing |
| Region/zone gating | `zones.py`, `plate_gate.py` |
| Track-associated results | `PlateOcrResult` aggregation |
| OCR telemetry | `telemetry.py` |

**Caution:** Verify license; do not copy model files/weights. Our gate adds
sharpness, pixel-size, track-hit, cooldown, and per-camera budget rules beyond a
basic region gate.

## 4. NirAharon/BoT-SORT

**Use only if ByteTrack proves insufficient.** Possible ideas:
- Camera Motion Compensation (CMC) for PTZ/moving cameras.
- Better association (IoU + appearance/ReID) for occlusion and re-entry.
- Track management tuned for crowded scenes.

**Costs on this node:**
- ReID model adds VRAM and latency; must fit the single-GPU worker and the
  8 GB budget.
- CMC adds CPU work and complexity; only useful if cameras move (the current
  PTZ camera can).
- More tuning/validation effort; no benefit if ByteTrack already meets ID-switch
  targets.

**Adoption rule:** measure ID switches/fragmentation on review clips first;
add BoT-SORT behind a config flag with a side-by-side evaluation and a clear
VRAM/latency budget. Keep ByteTrack as the default.

## 5. Other patterns worth borrowing (generic, no code copy)

| Pattern | Source type | Use here |
|---|---|---|
| Latest-frame-wins queues | Real-time inference systems | `LatestFrameQueue(maxsize=2)` |
| Two-stage high/low-confidence association | ByteTrack paper/implementations | Tracker baseline |
| Per-track result voting | ALPR systems | Plate aggregation |
| Clip/group-aware dataset splits | Video ML practice | `split_by_clip.py` |
| Rotating JSONL + retention budgets | Observability practice | `events.py`, `telemetry.py`, `retention.py` |
| Graceful degradation ladders | Edge inference systems | VRAM guardrails |

## 6. License checklist before using any reference

- [ ] Identify the exact repository license (root `LICENSE`, model weights
      license, dataset license).
- [ ] Confirm whether the license permits your use (internal vs distributed vs
      SaaS).
- [ ] Do not copy code/weights without recording the source, license, commit,
      and attribution in the model card/decision log.
- [ ] Prefer clean-room implementations of ideas; keep copied code isolated and
      attributed if unavoidable.
- [ ] Record the decision in [12-risks-and-decisions](12-risks-and-decisions.md).

## 7. Current license notes for planned components

| Component | License note | Action |
|---|---|---|
| Ultralytics YOLO | AGPL-3.0; commercial license available | Decide before Stage 4 (Q-001) |
| D-FINE | Verify repo/weights license | Check before reuse |
| PaddleOCR | Apache-2.0 (verify version) | Preferred OCR candidate |
| Tesseract | Apache-2.0 | Fallback OCR candidate |
| ByteTrack | Verify repo license | Reimplement/adapt after check |
| BoT-SORT | Verify repo license | Only if needed |
| PyAV/FFmpeg | LGPL/GPL depending on build | Verify distribution terms if shipping |

No reference code is included in this repository at Stage 0.
