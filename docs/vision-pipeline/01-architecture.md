# 01 — Architecture

**Status:** Stage 1 foundations (`contracts.py`, `config.py`, `queues.py`,
`telemetry.py`, `retention.py`) and Stage 2 tracking runtime (`frame_sources.py`,
`detector.py`, `tracker.py`, `zones.py`, `events.py`, `pipeline.py`, `service.py`,
`vms_adapter.py`, `scripts/run_vision.py`) are implemented and unit-tested with
fakes. OCR, dataset/training, and the soak harness remain planned for Stages
3–4 (see [16-stage-2-report](16-stage-2-report.md)).

## 1. Context

The existing VMS is a single-node stack:

```text
NVRs (Tiandy 192.168.1.3, Hikvision 192.168.1.250)
  │ RTSP/TCP
  ▼
MediaMTX (RTSP :8554, HLS :8888, WebRTC :8889, API :9997)
  │                                   ▲
  │ on-demand paths per camera        │ /api/cameras, /api/sync
  ▼                                   │
Node adapter (Fastify :3002 host) ────┘
  │ /backend/* proxy
  ▼
Next.js web UI (:3000 / dev :3001)
```

The vision pipeline is a **new Python sidecar** on the same node. It does not
sit in the browser/MediaMTX path and does not change existing endpoints or
streams.

```text
                    ┌────────────────────────────── new Python sidecar ─────────────────────────────┐
MediaMTX RTSP ─────▶│ vms_adapter.py ── camera inventory + RTSP URL resolution + config overlay       │
  (sub + main)      │      │                                                                          │
                    │      ▼                                                                          │
                    │ frame_sources.py  (one capture worker per camera)                               │
                    │      │  LatestFrameQueue(maxsize=2)  [drops stale frames]                      │
                    │      ▼                                                                          │
                    │ pipeline.py / service.py                                                        │
                    │   ├─ GPU inference worker (single thread, batched TensorRT YOLO)               │
                    │   ├─ tracker.py (per-camera ByteTrack, light CPU tracking)                      │
                    │   ├─ zones.py (polygon gating)                                                  │
                    │   ├─ plate_gate.py (conf + size + sharpness + hits + cooldown)                  │
                    │   │      │ PlateCrop (bounded, coalesced per track_id)                          │
                    │   │      ▼                                                                      │
                    │   │  ocr_worker.py (CPU thread/process, bounded queue)                          │
                    │   │      └─ ocr_engine.py (PaddleOCR / Tesseract)                               │
                    │   │             └─ per-track aggregation → PlateOcrResult                        │
                    │   ▼                                                                              │
                    │ events.py (JSONL / SQLite / optional adapter webhook)                            │
                    │ retention.py ── TTL + size budgets, emergency free-space guard                   │
                    │ telemetry.py ── dedicated VRAM, queues, latency, disk free → logs/telemetry      │
                    │ service.py   ── optional local HTTP status/health for operators (not public)     │
                    └──────────────────────────────────────────────────────────────────────────────────┘
```

## 2. Process and thread model (planned)

| Unit | Count | Responsibility | Blocking behavior |
|---|---|---|---|
| `vms_adapter.py` | 1 | Loads/refreshes camera inventory from adapter/MediaMTX; merges `config/vision.yaml`; starts/stops camera pipelines | Never in frame path |
| Capture worker | 1 per camera | Pulls RTSP via PyAV/FFmpeg, decodes latest frame, wraps into `FramePacket`, puts into latest-frame queue | Blocks only on RTSP I/O; drops stale frames, never waits for inference |
| GPU inference worker | **1** | Takes ready frames round-robin/batched, runs detector, returns detections tagged with frame seq | Single owner of CUDA context; batches across cameras |
| Per-camera post-processing | 1 per camera (or inline on inference result) | Tracker update, zone filter, plate gate, event emission | Light CPU; must not do OCR inline |
| OCR worker | 1 (thread or subprocess) | Pops gated plate crops, runs OCR, normalizes, aggregates per track, emits `PlateOcrResult` | CPU-bound; isolated from tracking |
| Event writer | 1 | Serializes events to JSONL/SQLite; rotates | Bounded queue; never blocks tracker |
| Retention worker | 1 | Periodic sweep, budget enforcement, old-file deletion, emergency guard | I/O only; throttled |
| Telemetry sampler | 1 | Samples NVML VRAM, RSS, queue depths, latencies, disk free; writes rotating JSONL | Low overhead; faulted exceptions contained |

Threading rules:
- Only the GPU inference worker touches the detector/TensorRT engine.
- Only the OCR worker touches OCR engine handles.
- Every inter-thread handoff uses a bounded queue defined in `queues.py`.
- Shutdown is ordered: stop capture → drain/stop inference → flush OCR (bounded
  timeout) → flush events → stop telemetry/retention.
- A crash in a camera capture worker triggers reconnect with backoff and does
  not stop other cameras. An OCR error isolates to that crop/track.

## 3. Frame path and latency

1. Capture worker reads decoded frame at the configured per-camera rate (e.g.,
   5 FPS on sub-stream; main stream only for plate/face crops later).
2. `FramePacket` is written into `LatestFrameQueue(maxsize=2)`:
   - queue full → drop the **oldest** item, increment `frames_dropped_stale` and
     `frames_dropped_stale{camera_id}`, insert newest.
3. GPU worker checks which cameras have a new frame and builds a batch up to
   `runtime.batch_size` or `batch_timeout_ms`.
4. Detections are converted to `TrackedDetection[]` after per-camera tracking
   and zone filtering.
5. Tracking events are emitted immediately. Plate candidates pass through the
   gate; accepted crops go to the bounded OCR queue.
6. OCR completes asynchronously; aggregated `PlateOcrResult` events are emitted
   later, without ever delaying boxes/tracks.

Targets (to be verified by soak tests, not assumptions):
- capture → tracked detection: p95 < 300 ms on LAN/localhost.
- OCR enqueue → result: p95 < 2 s idle; degrades gracefully under load; never
  blocks tracking.
- No queue depth grows monotonically over a soak run.

## 4. Why a single GPU worker

- Consumer RTX 5050 has 8 GB dedicated VRAM. Multiple CUDA contexts/threads
  waste memory and cause unpredictable allocation spikes.
- Batching across cameras in one process maximizes throughput per MB of VRAM
  and keeps batch sizes under our control.
- If TensorRT engine creation fails or VRAM budget is exceeded, the worker can
  fall back (smaller input size / smaller batch / ONNX Runtime CUDA / disable
  plate branch) in one place.

## 5. VRAM budget (initial proposal)

| Consumer | Approx. reservation (MB) | Notes |
|---|---:|---|
| CUDA context + TensorRT runtime | 300–500 | Driver/runtime overhead |
| Person/vehicle detector engine | 700–1500 | YOLO11s-class FP16 at 640–960; larger models grow fast |
| Plate detector (separate or shared) | 300–800 | D-FINE plate ONNX/TensorRT at 640, only if loaded |
| Inference buffers + batch activations | 500–1500 | Scales with batch size and input resolution |
| **Configured budget (`gpu.vram_budget_mb`)** | **5120 default** | Must stay below 8 GB leaving driver/desktop headroom |
| **Hard warning/cap** | **6144 / 7168 warn** | Telemetry warns; worker reduces batch/load before hitting cap |

- OCR defaults to **CPU** (`ocr.device: cpu`) to keep VRAM free.
- Training is forbidden while the live service holds the GPU (see
  [07-training-and-export](07-training-and-export.md), GPU lock).
- Monitoring uses NVML (pynvml / `nvidia-smi` fallback) to read **dedicated**
  dedicated VRAM use. Process `torch.cuda.mem_get_info` alone is insufficient
  because other processes on the desktop may share the GPU.
- Spilling to shared GPU memory over PCIe is treated as a failure: telemetry
  records dedicated VRAM and alerts when it approaches the cap; the inference
  worker sheds batch size/resolution before that point.

## 6. Disk architecture

All paths are under configurable roots (defaults):

```text
data/vision/
  crops/<camera_id>/<YYYY-MM-DD>/<track_id>_<ts>.jpg     # person/vehicle/plate crops (TTL)
  plates/<camera_id>/<YYYY-MM-DD>/<track_id>_<ts>.jpg   # plate crops for OCR (TTL)
  events/events-YYYYMMDD-HHMMSS.jsonl                    # rotating event log
  events/vision.sqlite                                   # optional SQLite sink
  datasets/<name>/...                                    # clip-grouped YOLO exports (capped)
  models/                                                # ONNX/TensorRT engines (versioned)
  clips/                                                 # read-only recorder input (assumption A1)
logs/vision/
  telemetry-YYYYMMDD-HHMMSS.jsonl                        # telemetry samples
  vision.log                                             # rotating app log
```

Every vision-owned directory has a size/TTL budget in `config/vision.yaml`
(see [08-retention-and-storage](08-retention-and-storage.md)). The retention
worker never deletes files outside configured vision-owned roots and never
touches the external clip recorder's files unless explicitly configured.

## 7. Failure isolation and degradation

| Failure | Behavior |
|---|---|
| Camera RTSP drops | Capture worker reconnects with exponential backoff; other cameras unaffected; telemetry counts reconnects |
| Frame queue full | Drop oldest; count; tracking keeps latest frame (low latency) |
| GPU worker slow / queue backlog | Always latest-frame-wins, so latency stays bounded; batch size may be reduced |
| VRAM near budget | Reduce batch size → reduce input resolution → drop optional plate branch → alert; never intentionally spill |
| TensorRT engine missing/corrupt | Fall back to ONNX Runtime CUDA/CPU if configured; status reports degraded |
| OCR worker hangs/crashes | Bounded queue drops/coalesces; worker restart with circuit breaker; tracking unaffected |
| Disk low | Retention sweep runs; emergency mode stops non-critical writes (crops) and alerts; event writes fail gracefully |
| DB/event write error | Log and drop with counter, do not crash capture/inference |
| Adapter unavailable | `vms_adapter.py` uses last known camera inventory/config; retries discovery |

## 8. Integration boundary

`vms_adapter.py` is the only module aware of the existing VMS:
- pulls camera inventory from the Node adapter (`/api/cameras`) or falls back
  to reading `adapter/config/cameras.yaml` with env credentials,
- resolves RTSP URLs via MediaMTX path naming (`rtsp://<host>:<port>/<camera-id>`
  for sub; `<camera-id>_main` for main),
- merges `config/vision.yaml` per-camera overrides,
- starts/stops per-camera capture workers and the service,
- emits events to the configured sink (JSONL/SQLite first, optional webhook to
  the adapter later).

The browser UI is not changed in early stages. A future stage may proxy
server-side tracks/events through the adapter; see
[10-vms-integration](10-vms-integration.md).

## 9. Module responsibility map (skeleton)

| Module | Responsibility | Stage |
|---|---|---|
| `contracts.py` | Pure dataclasses/enums: `FramePacket`, `TrackedDetection`, `PlateOcrResult` | 1 |
| `config.py` | Load/validate `config/vision.yaml`; defaults; env overrides | 1 |
| `queues.py` | `LatestFrameQueue`, bounded `EventQueue`, OCR queue with coalescing | 1 |
| `telemetry.py` | Sample VRAM/RSS/queues/latency/disk; rotating JSONL | 1 |
| `retention.py` | Sweep TTL/size per category; emergency free-space guard | 1 |
| `frame_sources.py` | RTSP capture → `FramePacket`; reconnect/backoff | 2 |
| `detector.py` | TensorRT/ONNX detector loading/inference; batching contract | 2 |
| `tracker.py` | ByteTrack wrapper + normalized `TrackedDetection` output | 2 |
| `zones.py` | Polygon/region gating by camera | 2 |
| `events.py` | JSONL/SQLite/webhook event sink + rotation hook | 2 |
| `pipeline.py` | Per-camera wiring of frame → detection → track → events | 2 |
| `plate_gate.py` | Pre-OCR gate + crop extraction/normalization | 3 |
| `ocr_worker.py` | Bounded async OCR worker + per-track aggregation | 3 |
| `ocr_engine.py` | OCR backend adapters (PaddleOCR/Tesseract) | 3 |
| `service.py` | Process lifecycle, threads, signal handling, status | 2 |
| `vms_adapter.py` | VMS-facing bridge (inventory, URLs, config, event emit) | 2 |
| `dataset.py` | Clip discovery, frame sampling, label export | 4 |
| `split_by_clip.py` | Leak-free group split by clip_id/event window | 4 |
| `training.py` | Offline YOLO fine-tune wrapper with GPU lock | 4 |
| `export.py` | ONNX/TensorRT export and checks | 4 |
| `scripts/soak_test.py` | Long-run telemetry validation harness | 3 |
