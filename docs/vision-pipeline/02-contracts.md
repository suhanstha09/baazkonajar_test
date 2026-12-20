# 02 — Contracts (`src/vms_vision/contracts.py`)

**Status:** Stage 1 implemented in `contracts.py`; unit-tested by
`tests/test_contracts.py` (11 tests).
**Rule:** `contracts.py` must stay free of heavy imports (no OpenCV, NumPy
runtime requirements beyond type references, no CUDA, no network, no OCR, no
filesystem side effects). Other modules may import it freely. It currently uses
only the standard library; `FramePacket.image` is typed `Any` and its `.shape`
is validated only when the supplied object exposes one.

## 1. Purpose

The three boundary contracts isolate the VMS integration (`vms_adapter.py`)
and storage/events/tests from internal pipeline implementation:

| Type | Produced by | Consumed by |
|---|---|---|
| `FramePacket` | `frame_sources.py` / `vms_adapter.py` tests | detector, zones, plate gate, dataset capture |
| `TrackedDetection` | detector + tracker + zones | events, plate gate, UI/telemetry, dataset labels |
| `PlateOcrResult` | `ocr_worker.py` aggregation | events, adapter bridge, dataset/ALPR evaluation |

Internal types (raw model output, tracker internal state, plate crop queue item)
are **not** part of this boundary and live in their owning modules.

## 2. Shared conventions

- **Coordinates:** normalized floats in `[0, 1]` relative to frame
  `(x, y, w, h)` with origin at top-left. Clamp before emission. Pixel sizes are
  derived with frame `width`/`height` when needed by gates.
- **Time:** wall-clock timestamps are UTC epoch seconds (`float`); elapsed-time
  logic uses a monotonic clock (`float`, seconds, from `time.monotonic()`) and
  is never mixed with wall clock for durations.
- **IDs:** `camera_id` matches the adapter camera id (`hik_05_cam_192_168_1_64`);
  `track_id` is a per-camera monotonic integer assigned by the tracker and is
  unique only within that camera's lifetime.
- **Frame ownership:** `FramePacket.image` is an owned, read-only NumPy array
  (BGR, `uint8`, shape `H×W×3`) copied from the decoder. It is bounded by the
  latest-frame queue; consumers must not retain it after processing.
- **Serialization:** all contracts support a `to_dict()` view that omits or
  replaces `image` (never serialize raw frames to events). Events include
  `schema_version`.
- **Versioning:** additive fields keep `schema_version = 1`; breaking changes
  bump the version in `contracts.py` and this doc.

## 3. `FramePacket`

Fields (`@dataclass(slots=True)`):

| Field | Type | Required | Notes |
|---|---|---|---|
| `camera_id` | `str` | yes | Adapter camera id; non-empty |
| `frame_seq` | `int` | yes | Per-camera capture sequence, `>= 0` (gap means dropped frames) |
| `captured_at_monotonic` | `float` | yes | Seconds from `time.monotonic()`, `>= 0` |
| `captured_at_wall` | `float` | yes | UTC epoch seconds, `>= 0` |
| `width` | `int` | yes | Pixel width, `>= 1` |
| `height` | `int` | yes | Pixel height, `>= 1` |
| `image` | `Any` | yes | Normally BGR `uint8` NumPy array, shape `(height, width, 3)`; see invariants |
| `source` | `FrameSource \| str` | no (default `sub`) | `"sub"` or `"main"`; normalized to `FrameSource` |
| `media_ts` | `float \| None` | no | Source PTS if the demuxer exposes it |
| `clip_id` | `str \| None` | no | Recording/event-window id for dataset provenance |

Invariants:
- `width > 0`, `height > 0`, `image is not None`; when `image` exposes a
  `.shape`, it must match `(height, width)` or construction raises `ValueError`.
  An object with no `.shape` attribute is accepted (fake images in pure tests).
- `frame_seq` is a non-negative integer (strictly increasing by convention; may
  skip after drops).
- `to_dict()` emits `schema_version`, `camera_id`, `frame_seq`,
  `captured_at_monotonic`, `captured_at_wall`, `width`, `height`,
  `source` (string value), `media_ts`, and `clip_id`; it never contains
  `image`.
- No credentials or RTSP URLs containing credentials are stored in fields
  serialized to events/logs.

Exported label sets: `PERSON_LABELS`, `VEHICLE_LABELS`, `PLATE_LABELS`,
`KNOWN_LABELS`, plus `kind_for_label(label) -> TrackKind` (`other` for unknown
labels; `TrackedDetection` itself rejects labels outside `KNOWN_LABELS`).

## 4. `TrackedDetection`

Fields (`@dataclass(slots=True)`):

| Field | Type | Required | Notes |
|---|---|---|---|
| `camera_id` | `str` | yes | Non-empty |
| `track_id` | `int` | yes | Tracker-assigned, stable in track, `>= 0` |
| `frame_seq` | `int` | yes | Frame that produced the update, `>= 0` |
| `captured_at_monotonic` | `float` | yes | Frame capture time, `>= 0` |
| `captured_at_wall` | `float` | yes | UTC epoch seconds, `>= 0` |
| `label` | `str` | yes | Lowercased; one of `person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`, `license_plate` |
| `x`, `y`, `w`, `h` | `float` | yes | Normalized box `[0, 1]`; validated/clamped, see below |
| `confidence` | `float` | yes | Detection confidence in `[0, 1]` |
| `hits` | `int` | yes | Consecutive/total matched detections for this track, `>= 0` |
| `lost` | `bool` | yes | True while coasting through a detection gap |
| `kind` | `TrackKind \| None` | no | Inferred from `label` when omitted; inconsistent value raises `ValueError` |
| `zone_hits` | `tuple[str, ...]` | no (default `()`) | Zone names whose polygons contain the box center/anchors; a bare string is rejected |
| `clip_id` | `str \| None` | no | Provenance for dataset capture |

`to_dict()` emits `schema_version` plus every field (`kind` as its string
value, `zone_hits` as a list).

Notes:
- Box validation/clamping: `x`, `y` are clamped to `[0, 1]`; `w`, `h` must be
  `> 0`; `w` is capped at `1 - x` and `h` at `1 - y`; if the clamped box becomes
  empty, construction raises `ValueError`.
- A `schema_version` constant (`SCHEMA_VERSION = 1`) is included in every
  `to_dict()`; it is not a stored dataclass field.
- `license_plate` is a supported detection label/kind, but plates are only
  forwarded to OCR after passing `plate_gate.py`; a `TrackedDetection` itself
  is never an OCR request.
- Tracker-specific fields (Kalman state, raw detection score vector) stay in
  `tracker.py`.
- The plate gate derives pixel width/height as `w * frame.width`,
  `h * frame.height` using the current frame dims.

## 5. `PlateOcrResult`

Fields (`@dataclass(slots=True)`):

| Field | Type | Required | Notes |
|---|---|---|---|
| `camera_id` | `str` | yes | Non-empty |
| `track_id` | `int` | yes | Plate track the reads belong to, `>= 0` |
| `plate_text` | `str` | yes | Winning normalized text (e.g. `BA 12 PA 1234`); stripped, non-empty |
| `confidence` | `float` | yes | Aggregated confidence in `[0, 1]` |
| `reads` | `tuple[PlateRead, ...]` | yes | Non-empty sequence of `PlateRead` (a single `PlateRead` is rejected) |
| `first_seen_monotonic` | `float` | yes | First read for the track, `>= 0` |
| `last_seen_monotonic` | `float` | yes | Latest read for the track, `>= first_seen_monotonic` |
| `captured_at_wall` | `float` | yes | Wall time of the best/last frame, `>= 0` |
| `box` | `tuple[float, float, float, float]` | yes | Normalized best plate box `(x, y, w, h)`; validated/clamped like detection boxes |
| `engine` | `str` | yes | Lowercased non-empty engine name (`paddleocr`, `tesseract`, `fake`, …) |
| `crop_path` | `str \| None` | no | Retained crop path if saved |
| `clip_id` | `str \| None` | no | Provenance |

`to_dict()` emits `schema_version` plus every field; `reads` becomes a list of
each read's `to_dict()` and `box` becomes a list of four floats.

`PlateRead` (auxiliary value object in the same module):

| Field | Type | Notes |
|---|---|---|
| `text` | `str` | Normalized text for this read; may be empty for unusable reads |
| `raw_text` | `str` | Engine output before normalization; may be empty |
| `confidence` | `float` | OCR confidence in `[0, 1]` |
| `sharpness` | `float` | Variance-of-Laplacian at gate time, `>= 0` |
| `detector_confidence` | `float` | Plate detection confidence at gate time in `[0, 1]` |
| `captured_at_monotonic` | `float` | Frame time, `>= 0` |
| `crop_path` | `str \| None` | Saved crop for this read |

`PlateRead.to_dict()` emits all fields listed above.

Aggregation rules (owned by `ocr_worker.py`, documented in
[05-plate-gating-and-ocr](05-plate-gating-and-ocr.md)) decide when a
`PlateOcrResult` is emitted and which text wins.

## 6. Planned event payloads

Events cross to `events.py` and later to the VMS adapter. Proposed envelope:

```json
{
  "schema_version": 1,
  "event_type": "tracked_detection | plate_ocr_result | camera_status | telemetry_alert",
  "camera_id": "hik_05_cam_192_168_1_64",
  "emitted_at_wall": 1790000000.0,
  "data": { }
}
```

- `tracked_detection.data` mirrors `TrackedDetection.to_dict()`.
- `plate_ocr_result.data` mirrors `PlateOcrResult.to_dict()`.
- Event sinks rotate files and never include credentials or raw frames.

## 7. Compatibility and testing

- Unit tests (`tests/test_contracts.py`, implemented) assert valid
  construction, coordinate clamping and box-fit rules, label/kind mismatch
  rejection, unknown-label rejection, confidence range validation,
  `PlateOcrResult` timestamp ordering and read requirements, `to_dict()` shape,
  schema version presence, and that `to_dict()` never contains an `image` key.
- Keep constructors keyword-friendly and fields typed with
  `@dataclass(slots=True)`.
- Any field addition must update this doc, the JSON examples, and the contract
  tests in the same change.
