# 04 — Detection, Tracking, and Zones

**Status:** Stage 2 implemented in `detector.py`, `tracker.py`, `zones.py`, and
wired by `pipeline.py` (unit-tested with fakes/synthetic frames; real GPU
backend is lazy/optional and awaits the operator live smoke). See
[16-stage-2-report](16-stage-2-report.md).

## 1. Detection classes

| Class | Kind | Notes |
|---|---|---|
| `person` | `person` | Primary tracking target |
| `bicycle`, `car`, `motorcycle`, `bus`, `truck` | `vehicle` | COCO-compatible vehicle set (matches existing browser `VEHICLES`) |
| `license_plate` | `license_plate` | Separate plate branch; gated before OCR |

Classes not in the list are ignored (or appear as `other` only in debug
output). The detector can expose an allowlist matching existing browser classes
for consistency.

## 2. Detector choice and loading

- **Person/vehicle model:** YOLO11s (or `m` if soak telemetry shows VRAM and
  latency margin) fine-tuned from COCO weights on local footage.
  - Ultralytics licensing: AGPL-3.0; internal use is fine, but review before
    redistribution or offering as a service. License-safe alternatives:
    D-FINE-S/M (already used for plates in the repo), RT-DETR, YOLOX-s.
  - Runtime format: TensorRT FP16 engine built on the target RTX 5050 for the
    exact TensorRT/driver version; ONNX fallback optional.
  - Input size: 640 default; evaluate 960 for distant people/vehicles at the
    cost of throughput.
  - Confidence/NMS thresholds configurable (`detector.confidence` default 0.35,
    `detector.nms_iou` default 0.5).
- **Plate detector:** reuse/fine-tune the existing D-FINE plate ONNX
  (`web/public/models/plates/plate-small-quantized.onnx`) or fold a plate class
  into the YOLO detector if evaluation proves better.
  - Plates are small. Evaluate full-frame detection on the sub-stream versus
    cropped vehicle regions from the main stream before choosing.
  - The plate branch can be disabled independently if VRAM is tight.
- **Loading contract:** one detector instance owned by the GPU worker; model
  loading happens at startup with a warm-up inference; load errors put the
  service in `degraded` status rather than crashing unrelated components.
- **No training at runtime.** The service only loads prebuilt engines.

## 3. Detector interface

```text
Detector.load(config) -> Detector
Detector.warmup()
Detector.detect_batch(frames: list[FramePacket]) -> list[list[RawDetection]]
Detector.describe() -> {engine, imgsz, classes, precision}
```

`RawDetection` is internal (not in `contracts.py`): normalized box, class id,
label, confidence. `pipeline.py` converts raw detections + tracker output into
`TrackedDetection` contract objects.

Implemented in `detector.py` as `Detector` (`ensure_ready`, `ready`, `state`,
`last_error`, `detect_batch`, `describe`, `close`) with `FakeDetectorBackend`
for tests and a lazy `UltralyticsBackend` whose optional dependencies are
imported only when loaded. `resolve_model_path` resolves the engine or ONNX
fallback relative to the repo/data root and rejects missing files. `VramGuard`
(lazy import of `pynvml`) implements WARN/HARD degradation levels: WARN halves
the effective batch, HARD forces batch 1, downward steps are immediate, upward
recovery requires two consecutive lower samples.

## 4. Tracking

**Baseline: ByteTrack** (per camera).
- Two-stage association: high-confidence detections matched first, then
  low-confidence detections used to recover occluded/uncertain tracks.
- Motion model: Kalman filter constant-velocity; IoU + optional center-distance
  matching for tiny boxes (distant people/vehicles).
- Track lifecycle: tentative → confirmed → lost/coasting → removed.
  - `min_hits` (default 2) before emitting a track; optionally instant-confirm
    for very high-confidence detections (like the existing browser tracker).
  - `lost_ttl_ms` (default 1500) and max missed frames; drop tracks leaving the
    frame promptly.
  - `track_id` per camera, monotonically increasing.
- Output is filtered and converted to `TrackedDetection` with `hits`, `lost`,
  normalized box, label, confidence, timestamps.
- Keep the tracker CPU-light and deterministic; it must not call the detector
  or OCR.

**BoT-SORT / ReID: only if justified.**
- Add Camera Motion Compensation (CMC) and/or ReID embedding association only
  if soak/validation metrics show meaningful ID switches or fragmented tracks
  (e.g., target < X% ID switches on review clips).
- Cost warning: ReID adds another model, VRAM, and latency on an 8 GB card; it
  must fit the same VRAM budget and stay single-worker.
- No BoT-SORT code is copied; adapt ideas only after license review (see
  [13-reference-patterns](13-reference-patterns.md)).

## 5. Zones / region gating

Per-camera polygon definitions in `config/vision.yaml`:

```yaml
zones:
  hik_05_cam_192_168_1_64:
    - name: main_road
      points: [[0.05, 0.55], [0.95, 0.55], [1.0, 1.0], [0.0, 1.0]]
      labels: [car, truck, bus, motorcycle, bicycle, license_plate]
    - name: sidewalk
      points: [[0.0, 0.45], [1.0, 0.45], [1.0, 0.60], [0.0, 0.60]]
      labels: [person]
```

Rules:
- Points are normalized `[0,1]` `(x, y)`; polygons are simple (non-self-
  intersecting), at least 3 points; validated at config load.
- Gate by box center or bottom-center anchor (configurable per zone; default
  bottom-center for ground contacts, i.e., `(x + w/2, y + h)`), because feet/
  wheels touch the ground region even if the box spans outside.
- A detection may match zero or more zones; `zone_hits` records names.
  - `zones.require_match` default `true` only if zones are defined for that
    camera; cameras with no zones pass all detections.
  - Zone `labels` filter applies before event emission/tracking counting.
  - Optionally `min_dwell_ms` (future) for loitering; not in Stage 2.
- Zone checks run after tracking (stable track ids) and before event emission
  and plate-gate enqueueing; a plate whose vehicle is outside the vehicle zone
  can be excluded via its own zone list.
- Testing: point-in-polygon unit tests including border/edge cases; invalid
  polygons rejected with clear config errors.

## 6. Pipeline behavior per frame (planned)

1. GPU worker gets the newest `FramePacket` per ready camera.
2. Runs detector; if the plate detector is separate, runs it only when enabled
   and frame has vehicle/person context or on configured cadence.
3. Per camera: update tracker, map raw detections to tracks, attach
   `zone_hits`, build `TrackedDetection[]`.
4. Emit tracking events (subject to config; e.g., emit on new track, update at
   max rate, lost/ended).
5. Offer plate tracks to `plate_gate.py` (Stage 3); accepted crops enter the
   OCR queue.
6. Telemetry records per-camera FPS, frame drops, inference latency, track
   count, and stage timings.

**Stage 2 implementation notes (`pipeline.py`, `service.py`):**
- `pipeline.py` exposes `VisionPipeline.register_camera` / `remove_camera` /
  `step` / `run_forever` / `snapshot`; per-camera `LatestFrameQueue(maxsize=2)`
  feeds one inference loop that batches ready frames across cameras using the
  VRAM-guard-effective batch size. Detection FPS throttling leaves not-yet-due
  frames queued for the next step. Tracking and zone gating run per camera after
  inference; `TrackedDetection` events are emitted through the bounded
  `EventDispatcher`.
- Event emission: new tracks and lost/recovered transitions emit immediately;
  otherwise one update per track per `events.track_emit_interval_ms` (default
  1000 ms; 0 = every frame), evaluated against `captured_at_monotonic`.
- Telemetry records `frames_inferred_total`, detection counts, inference and
  pipeline latency, detector errors, batch size, VRAM sample/peak, queue depth,
  active tracks, and active cameras; `VisionService` samples the telemetry
  registry plus system metrics to `logs/vision/telemetry.jsonl`.
- `VisionService` loads config once at startup (restart to apply config
  changes), reconciles cameras when adapter inventory refreshes, retries
  failed detector/inventory/capture starts with bounded warnings, and reports
  `degraded` when the detector is not ready or a worker/error condition exists.
  Status HTTP (`/status`, `/health`) binds loopback only.
- Plate gate, OCR worker, crop retention, and soak harness remain Stage 3.

## 7. Configuration (planned keys)

```yaml
detector:
  engine_path: data/vision/models/person_vehicle.engine
  fallback_onnx_path: null
  input_size: 640
  confidence: 0.35
  nms_iou: 0.5
  classes: [person, bicycle, car, motorcycle, bus, truck]
  max_detections: 100

plate_detector:
  enabled: true
  engine_path: data/vision/models/plate.engine
  fallback_onnx_path: web/public/models/plates/plate-small-quantized.onnx
  input_size: 640
  confidence: 0.35

tracker:
  kind: bytetrack
  track_high_thresh: 0.5
  track_low_thresh: 0.1
  new_track_thresh: 0.6
  match_thresh: 0.8
  track_buffer: 30
  min_hits: 2
  lost_ttl_ms: 1500
  instant_confirm_confidence: 0.75

zones:
  require_match: true
  anchor: bottom_center
  cameras: {}
```

## 8. Evaluation criteria (feed into Stage 4)

| Metric | Target (proposal, tune on local data) |
|---|---|
| Person recall (useful distance, day/night) | > 90% |
| Vehicle recall | > 92% |
| Small-object recall at chosen `imgsz` | Compare 640 vs 960 on validation clips |
| False positive boxes/hour (empty/night scenes) | < 5 per camera before zone gating |
| ID switches on person/vehicle review clips | Measure; consider BoT-SORT only if clearly poor |
| Detection+track latency p95 | < 300 ms capture→event |
| GPU throughput | 16 sub-streams × 5 FPS with VRAM under budget (measure) |
