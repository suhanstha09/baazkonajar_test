# 05 — License-Plate Gating and Async OCR

**Status:** Stage 0 design. Planned modules: `plate_gate.py`, `ocr_worker.py`,
`ocr_engine.py` (plus `events.py` and `contracts.py`).

## 1. Goals

- Never send every plate-shaped detection to OCR.
- Never block tracking or events on OCR.
- Use multiple reads of the same plate track to improve accuracy.
- Stay inside CPU/RAM bounds and keep VRAM free for detection.

## 2. Pre-OCR gate (`plate_gate.py`)

A candidate is enqueued **only if all enabled gates pass**:

| Gate | Default | Notes |
|---|---|---|
| Label | `license_plate` (or configured plate label) | Only plate tracks; person/vehicle never reach OCR |
| Detection confidence | `>= plate.gate.min_confidence` (0.55) | Separate from detector threshold (0.35) |
| Pixel size | `w_px >= 48`, `h_px >= 16` | Derived from normalized box × frame dims; reject tiny unreadable crops |
| Sharpness | variance-of-Laplacian `>= 80.0` on grayscale crop | Configurable; threshold depends on resolution/zoom; calibrate on local samples and record chosen value in docs |
| Track hits | `hits >= 3` | Avoid single-frame plate noise |
| Track cooldown | `now - last_enqueued[track_id] >= 15_000 ms` | Prevents hammering OCR for one moving plate |
| Zone gate (optional) | plate/vehicle must match a configured zone if zones are required | Region gating from `zones.py` |
| Per-camera budget | `<= 60` crops/minute default | Hard budget to protect CPU/disk under busload |
| Global queue bound | OCR queue `maxsize=64` | Bounded; never grows |

Notes:
- Sharpness is computed on the padded, grayscale, size-normalized crop (or the
  raw crop consistently — decide once and test). Record both raw and normalized
  values if helpful.
- Track hits/cooldown state is per camera, keyed by `track_id`, with periodic
  cleanup when tracks disappear (bounded dict/`OrderedDict`).
- Rejected candidates increment labeled counters:
  `plate_gate_rejected{reason=confidence|size|sharpness|hits|cooldown|zone|budget}`.
- The gate never runs OCR or touches the OCR engine.

### Crop extraction

1. Pad the box by `plate.crop.padding_fraction` (default 0.12), clamped to frame.
2. Crop from the source frame (sub or main stream according to
   `cameras.defaults.plate_source`; default main if available, else sub).
3. Optional: upscale so the crop width is at least `plate.crop.upscale_min_width`
   (default 320 px) using a high-quality interpolation; grayscale/contrast
   normalization may happen in the OCR adapter.
4. Save JPEG (`plate.crop.jpeg_quality: 90`) under
   `data/vision/plates/<camera_id>/<YYYY-MM-DD>/<track_id>_<epoch_ms>.jpg` if
   `plate.crop.save_crops: true`, subject to retention and disk guard.
   Saving happens through a bounded crop-save queue; failure never blocks.
5. Build an internal `PlateCrop` item: camera_id, track_id, frame_seq, box,
   normalized image bytes/dtype, detector confidence, sharpness, capture time,
   clip_id, crop_path.
6. Put into the OCR queue using **coalescing per `(camera_id, track_id)`**:
   - if an unstarted crop for that track is already queued, keep the better one
     (higher sharpness × detector confidence, with size as tie-breaker) and
     replace the pending item (count `ocr_crops_coalesced`);
   - if the queue is full and the new item is not better than the weakest
     queued item, drop the new item; otherwise evict the weakest pending item
     and count `ocr_crops_dropped{reason=queue_full}`.
   - Never evict an item currently being processed.

## 3. Async OCR worker (`ocr_worker.py`, `ocr_engine.py`)

- Runs in one dedicated thread (or subprocess if an engine leaks memory).
- Defaults to **CPU only** (`ocr.device: cpu`) to protect the 8 GB VRAM budget.
- Engines:
  - Primary candidate: **PaddleOCR** (English + Nepali/Devanagari support,
    good accuracy; check dependency/disk cost).
  - Fallback/alternative: **Tesseract** (`eng+nep`, already present in the web
    stack's approach), with configurable PSM (`ocr.tesseract.psm`).
  - Engine choice is configurable (`ocr.engine`); unit tests use a fake engine.
- Per item:
  1. Optional preprocessing in `ocr_engine.py` (grayscale, contrast, threshold
     or upscale) with the exact steps recorded in telemetry/config.
  2. Run inference with timeout (`ocr.timeout_ms: 4000`) and retry limit
     (`ocr.max_attempts: 2`) for transient failures.
  3. Clean/normalize plate text:
     - uppercase, strip whitespace/punctuation, collapse internal spaces;
     - configurable character confusion fixes (e.g., `O↔0`, `I↔1` only when
       the plate pattern requires digits);
     - **do not** invent characters; keep `raw_text` in `PlateRead`.
  4. Record a `PlateRead` (text, raw text, OCR confidence, sharpness,
     detector confidence, timestamp, crop path) against the `(camera, track)`
     aggregation entry.
  5. Emit `PlateOcrResult` when aggregation thresholds are met or when the
     track ends and a best candidate exists.

- Failure handling: engine crash/timeout → restart with backoff, increment
  `ocr_errors{engine,reason}`, drop or requeue at most once; never propagate
  exceptions into the tracking thread. A circuit breaker stops OCR attempts for
  a cool-down period if consecutive failures exceed a configured threshold.

## 4. Per-track aggregation (`PlateOcrResult`)

Keyed by `(camera_id, track_id)`; bounded by TTL and max active tracks.

- **Window:** `ocr.aggregate.window_ms` (default 20 000 ms). Reads older than
  the window are discarded from voting.
- **Voting:** group reads by normalized text. Score a text candidate by the sum
  of `ocr_confidence × detector_confidence × sharpness_weight` over its reads
  (simple weighted vote; exact formula implemented and unit-tested in Stage 3).
- **Emit conditions (proposal):**
  - at least `min_reads` (2) reads agree on the winning text AND agreement
    ratio `>= min_agreement` (0.6), or
  - a single read exceeds `emit_confidence` (0.75) with sufficient sharpness,
    or
  - the track is confirmed lost/ended and at least one read exists
    (`flush_on_track_end: true`).
- **Confidence:** aggregated confidence is clamped to `[0, 1]`; combine mean
  weighted read confidence with agreement ratio. Formula documented and tested.
- **Deduplication:** once emitted, do not re-emit the same normalized text for
  the same `(camera, track_id)` within `dedupe_ms` (default 60 000 ms); if the
  winning text changes, emit the new best text (count `plate_text_revised`).
- **Emission:** `PlateOcrResult` includes raw reads so downstream consumers can
  audit; event `plate_ocr_result` is written to the event sink.
- **Cleanup:** active entries expire when the track has been absent for
  `window_ms + lost_ttl_ms`; bounded map size and periodic sweep.

## 5. Telemetry for plate/OCR

- `plate_gate_rejected{reason}` counters per camera.
- `ocr_queue_depth`, `ocr_crops_coalesced`, `ocr_crops_dropped{reason}`.
- `ocr_latency_ms` histogram (enqueue → result), `ocr_engine_errors`.
- `plate_reads_total`, `plate_results_emitted`, `plate_empty_reads` (engine
  returned no text).
- `plate_crop_bytes_written` and disk category usage (via retention).
- Sample OCR results (without credentials) in logs at debug level only.

## 6. Configuration summary

See `config/vision.example.yaml` for the full commented template. Key groups:

```yaml
plate:
  enabled: true
  label: license_plate
  gate:
    min_confidence: 0.55
    min_pixel_width: 48
    min_pixel_height: 16
    min_sharpness: 80.0
    min_track_hits: 3
    cooldown_ms: 15000
    per_camera_per_minute: 60
  crop:
    padding_fraction: 0.12
    upscale_min_width: 320
    jpeg_quality: 90
    save_crops: true

ocr:
  enabled: true
  engine: paddleocr          # paddleocr | tesseract | fake (tests)
  device: cpu
  languages: [en, ne]
  timeout_ms: 4000
  max_attempts: 2
  aggregate:
    min_reads: 2
    min_agreement: 0.6
    emit_confidence: 0.75
    flush_on_track_end: true
    window_ms: 20000
    dedupe_ms: 60000
```

## 7. Test plan (Stage 3)

Pure unit tests (no camera/GPU/OCR engine):
- Gate rejects wrong label, low confidence, too-small box, low-sharpness crop,
  insufficient hits, cooldown, zone mismatch, per-camera rate-limit.
- Gate accepts a valid candidate and produces normalized crop metadata.
- Cooldown expires and allows a new crop; track disappearance cleans state.
- OCR queue coalesces per track and keeps the better crop; bounded under burst.
- Fake OCR engine: aggregation emits after 2 agreeing reads; single high-conf
  read emits; no-text reads do not emit; flush on track end emits best read.
- Normalization tests (spacing, uppercase, confusable digit fixes, never
  inventing characters).
- Retry/timeout/circuit-breaker behavior with a deterministic fake engine.
- `PlateOcrResult` schema/serialization tests.
