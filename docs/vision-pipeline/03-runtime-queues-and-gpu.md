# 03 — Runtime Queues and GPU Guardrails

**Status:** Stage 1 queue primitives (`queues.py`, 12 tests) and Stage 2 runtime
wiring (`pipeline.py`, `service.py`, `frame_sources.py`, `events.py`) are
implemented and tested with fakes. `LatestFrameQueue(maxsize=2)` remains the
authoritative per-camera freshness buffer; see
[16-stage-2-report](16-stage-2-report.md).

## 1. Hard rules

1. **Every queue is bounded.** No unbounded `queue.Queue()`, list, or deque in
   the runtime path. Each bound is configurable under `queues:` and has a
   documented overflow policy.
2. **Per-camera inference input uses `maxsize=2` latest-frame-wins.** Staleness
   is worse than a missed frame: drop the oldest packet synchronously on `put`
   when full, insert the new one, and increment a drop counter by reason.
3. **Capture never blocks on inference.** Camera workers only replace the
   latest frame and move on.
4. **One CUDA owner.** A single GPU inference worker is the only thread that
   calls the detector. All other threads exchange plain Python/NumPy data.
5. **No frame retention.** Consumers must not keep `FramePacket.image`
   references beyond their processing step. Plate crops are copied to a small
   owned image before enqueueing.
6. **Backpressure is explicit:** drop, coalesce, or reject with a counted
   outcome. Never silently grow memory.

## 2. Queue catalog (planned)

| Queue | Owner | Bound (default) | Overflow policy | Drops measured as |
|---|---|---|---|---|
| `LatestFrameQueue` (one per camera) | `frame_sources.py` | `queues.frame_maxsize = 2` | Evict oldest, keep newest | `frames_dropped_stale{camera_id}` |
| Inference-ready index | `service.py` / GPU worker | `queues.inference_ready_maxsize = 32` | Only camera ids/unseen-frame flags; replace pending id for same camera | `inference_skipped{camera_id}` |
| OCR crop queue | `ocr_worker.py` | `queues.ocr_maxsize = 64` | Coalesce per `(camera_id, track_id)` by keeping the better pending crop; if still full, drop lowest-priority oldest batch and count | `ocr_crops_dropped{reason}` |
| Crop-save queue (optional disk writes) | `retention`/event writer | `queues.crop_save_maxsize = 32` | Drop oldest crop save; increment counter; never block tracking | `crops_not_saved{reason}` |
| Event queue | `events.py` | `queues.event_maxsize = 512` | Drop oldest tracking event first; never block tracker; count and surface in telemetry | `events_dropped{type}` |
| Dataset frame queue (optional capture) | `dataset.py` | `queues.dataset_maxsize = 16` | Latest frames only per camera; capture budget enforced | `dataset_frames_dropped` |
| Telemetry queue | `telemetry.py` | `queues.telemetry_maxsize = 128` | Drop oldest telemetry sample | `telemetry_dropped` |

Design note: the per-camera `LatestFrameQueue` is the authoritative freshness
mechanism. The inference-ready index must not duplicate frames; it only marks
"camera X has a new frame sequence N" so the GPU worker can pull the newest
packet at batch time.

### Queue primitives implemented in Stage 1 (`queues.py`)

`queues.py` is stdlib-only (`threading`, `collections.deque`, `enum`) and
imports no config, camera, model, or OCR modules. All queues bound their
in-memory storage, count outcomes, and raise/return explicit statuses:

- `PutStatus` (`str, Enum`): `INSERTED`, `REPLACED`, `COALESCED`, `EVICTED`,
  `DROPPED`, `CLOSED`. Stale internal counter aliases map to `PutStatus.CLOSED`.
- `LatestFrameQueue(maxsize=2, *, name="frames")`:
  - `put(item) -> PutStatus` — non-blocking; when full, pops the oldest item
    first (latest-frame-wins), increments `dropped_count`, and returns
    `PutStatus.INSERTED` (the overflow is counted internally). Use
    `dropped_count` for stale-frame telemetry.
  - `get_latest(timeout=None)` — waits for an item, then returns the newest
    packet and discards older superseded packets (counted in
    `superseded_count`). Raises `QueueEmptyError` on timeout and
    `QueueClosedError` when closed and empty. `try_get_latest()` is the
    non-blocking variant returning `None` if empty.
  - Diagnostics: `depth`, `maxsize`, `name`, `dropped_count`,
    `superseded_count`, `put_count`, `last_put_monotonic`, `closed`.
  - `close()` wakes all blocked consumers; `put()` afterwards returns
    `PutStatus.CLOSED`.
- `BoundedQueue(maxsize, *, name="queue", drop_oldest=True)`:
  - FIFO with explicit overflow policy: `drop_oldest=True` evicts the oldest
    and returns `PutStatus.REPLACED`; `drop_oldest=False` rejects the new item
    with `PutStatus.DROPPED`. Both increment `dropped_count`.
  - `get(timeout=None)`, `get_nowait()` (raises `QueueEmptyError` or
    `QueueClosedError`), `try_get() -> item | None`; `depth`, `put_count`,
    `closed`; `close()` unblocks waiters.
- `CoalescingQueue(maxsize, *, key, score, name="coalescing")`:
  - Intended for the OCR crop queue: one pending item per `key`
    (e.g. `(camera_id, track_id)`). Re-putting the same key increments
    `coalesced_count`; a strictly higher score replaces the pending item and
    increments `replaced_count` (`PutStatus.REPLACED`), otherwise the new item
    is discarded (`PutStatus.COALESCED`).
  - When full with a new key: the weakest pending item is evicted and counted
    (`evicted_count`, `PutStatus.EVICTED`) only if the new score is strictly
    higher; otherwise the new item is dropped (`dropped_count`,
    `PutStatus.DROPPED`). Items handed to a worker are removed, so in-flight
    crops are never evicted.
  - Same `get` / `get_nowait` / `try_get` / `close` semantics as
    `BoundedQueue`, plus `coalesced_count`, `replaced_count`, `evicted_count`,
    `dropped_count`, `put_count`, `depth`.
- All constructors reject non-integer/bool or `< 1` `maxsize` values.

The per-camera `LatestFrameQueue` remains the authoritative freshness
mechanism; the Stage 2 pipeline will wrap it in the inference-ready index
described in the catalog above.

## 3. Scheduler behavior (planned)

- Inference runs continuously when at least one camera has a new frame.
- Round-robin over ready camera ids; respect `cameras.defaults.detection_fps`
  per camera by skipping if the last processed frame for that camera is newer
  than the per-camera interval.
- Batch construction: collect up to `gpu.batch_size` ready cameras (or frames)
  until `gpu.batch_timeout_ms` elapses; run one batched forward pass.
- If a camera's queue has moved to a newer frame while waiting, process the
  newest (older frames were already dropped).
- Per-camera slow path: if a camera's frames are systematically dropped, log
  once per interval, not per frame.

## 4. VRAM guardrails

Configured under `gpu:` (defaults in `config/vision.example.yaml`):

| Setting | Default | Meaning |
|---|---:|---|
| `device` | `0` | CUDA device index |
| `vram_budget_mb` | `5120` | Target maximum dedicated VRAM for the vision process |
| `vram_warn_mb` | `6144` | Telemetry warning threshold |
| `vram_hard_mb` | `7168` | Hard ceiling; degrade before this |
| `batch_size` | `8` | Max frames per GPU forward pass |
| `batch_timeout_ms` | `15` | Max wait to fill a batch |
| `enable_fp16` | `true` | TensorRT FP16 |
| `fallback_cpu_on_error` | `false` | Optional slow fallback; off by default to protect latency |

Degradation ladder when dedicated VRAM or latency exceeds thresholds
(evaluated every `gpu.guard_interval_s`, default 5 s):
1. Reduce `batch_size` (8 → 4 → 2 → 1).
2. Reduce detector input resolution (e.g., 960 → 640) if built with a dynamic
   shape engine; otherwise skip to 3.
3. Disable the optional plate detector branch (keep person/vehicle tracking).
4. Raise a telemetry/status alert; do not allocate more VRAM. If allocation
   fails, log the OOM and continue with the next frame rather than crashing the
   process.

Rules:
- Measurement uses **NVML dedicated memory** for the process/device plus
  driver totals; do not rely only on PyTorch's allocator because TensorRT
  allocations are invisible to it.
- OCR runs on CPU by default so its memory lives in RSS, not VRAM.
- The soak test asserts dedicated VRAM stays under `vram_budget_mb` (with a
  small tolerance) and never trends upward.

## 5. Batching and latency budget

- **Frame freshness beats throughput.** A frame queued while a batch runs is
  replaced by the newer one; stale frames are dropped rather than processed
  late.
- Target per-camera detection cadence: 5 FPS default (configurable per camera;
  start lower on weak hardware, tune from soak data).
- Target capture→track latency: p95 < 300 ms (without network jitter).
- OCR runs completely off this path; its queue/worker timeouts never delay
  frame processing.

## 6. Shutdown and thread-safety rules

- Every queue exposes `close()`; blocked `get()` calls wake and return a
  sentinel so workers exit promptly.
- Signal handling (`SIGINT`/`SIGTERM`, Windows console events) triggers ordered
  shutdown: capture workers → inference worker → OCR worker (drain timeout
  configurable, default 5 s) → event writer flush → telemetry flush.
- Never hold locks while running model inference or OCR. Snap references under
  a lock, process outside it.
- Watchdog: each worker updates a heartbeat; a stuck OCR worker is restarted
  with backoff and its in-flight item is requeued/dropped with a counter.

## 7. Test plan (Stage 1 — implemented)

Unit tests (`tests/test_queues.py`, implemented, no GPU/network):
- `LatestFrameQueue(maxsize=2)` put 3 frames → depth capped at 2, drop count 1;
  `get_latest` returns newest and clears superseded older packets.
- Concurrent put stress (4 threads × 1000 puts) keeps queue depth ≤ maxsize,
  counts all drops, and completes without exceptions.
- `CoalescingQueue` per-key keeps the higher-score pending crop; weaker new
  items are dropped/coalesced; full-queue weakest eviction keeps depth bounded;
  burst of 1000 items stays ≤ maxsize with every put accounted for.
- `close()` unblocks waiting consumers with `QueueClosedError`.
- `BoundedQueue` drop-oldest and reject-new policies, timeout/empty errors, and
  concurrent close behavior.
- Config validation rejects non-positive queue sizes or missing VRAM budget
  (`tests/test_config.py`).
