# 06 — Dataset Export and Clip-Grouped Splitting

**Status:** Stage 0 design. Planned modules: `dataset.py`,
`split_by_clip.py`; script: `scripts/split_by_clip.py`; capture helper:
`scripts/capture_dataset.py`.

## 1. Why clip grouping is mandatory

Consecutive frames from the same pass are near-duplicates. A random frame-level
split puts near-identical frames in train and validation/test, inflating
metrics and hiding real generalization failures. Therefore:

- Every sample must resolve to a **group key**: `clip_id` (recording segment) or
  an **event window id** when clips are not available.
- All frames of a group go to exactly one split: train, val, or test.
- If a sample's group key cannot be determined, the splitter **fails loudly**
  (default) or skips it with an explicit `--allow-missing-clip-id` flag; it never
  falls back to random frame assignment.

## 2. Clip / group sources (to confirm at Stage 4 — assumption A1)

Planned precedence:

1. **Manifest** (`clips_manifest.jsonl`/CSV) with `clip_id`, `camera_id`,
   `started_at`, `ended_at`, `path`, `sha256` (optional).
2. **Directory convention:** `clips/<camera_id>/<clip_id>.<ext>` where the
   filename stem is the clip id.
3. **Event windows:** `event_id` derived from the recorder/event metadata; all
   frames inside the window share the key.
4. **Embedded metadata** (container tags/filename timestamps) only if it yields
   a stable clip/event id; document the exact rule before use.

Never derive a group from frame index alone.

## 3. Capture and labeling flow (planned)

```text
MediaMTX RTSP ──▶ scripts/capture_dataset.py
   (1) sample frames at a configured rate, optionally by motion/person trigger
   (2) write images + a manifest row: camera_id, frame_seq, captured_at,
       clip_id/event_id, source, resolution
   (3) export to dataset/<name>/images/{split} and labels/{split}
```

- Sampling: 1 frame/second default, bounded total per camera/day, stratified by
  time-of-day and camera (config in `config/vision.yaml`).
- Labels: YOLO text format (`class cx cy w h`, normalized) or COCO JSON.
  Person/vehicle classes; plate labels only for the plate detector dataset.
- Include hard negatives: empty night scenes, poles/wires/shadows/headlights.
- Record provenance (`camera_id`, `clip_id`, `frame_ts`) in a manifest next to
  images so splitting can group correctly.

## 4. Dataset layout (planned)

```text
data/vision/datasets/<name>/
  images/
    train/  val/  test/
  labels/
    train/  val/  test/
  manifest.jsonl            # one row per image: path, group_id, camera_id, ts
  split.json                # {seed, ratios, groups: {split: [clip_id...]}, counts}
  data.yaml                 # YOLO dataset descriptor (paths + class names)
  README.md                 # generation command, config hash, source clips
```

- Image/label basenames stay paired; copying or symlinking is configurable.
- `data.yaml` uses relative paths and the class list:
  `names: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}` for
  the person/vehicle dataset; plate dataset has its own names file.
- All output writes are atomic (temp file + rename); refuse to overwrite a
  non-empty dataset unless `--overwrite`.

## 5. Split algorithm

Inputs: manifest rows with `group_id` (clip/event), optional `camera_id`,
`captured_at`, `label_counts`.

Steps:
1. Validate rows; reject or skip missing `group_id` per flag; reject duplicate
   image paths and label/image mismatches.
2. Build groups; compute per-group frame count and class counts.
3. Optional stratification: order groups by camera and day-part (day/night/IR)
   so each split receives a similar mix **without breaking groups**.
4. Shuffle groups deterministically with `--seed` (default 42).
5. Allocate whole groups to train/val/test targeting `--ratios` (default
   `0.70,0.15,0.15`) using a greedy closest-target assignment; never split a
   group.
6. Assert:
   - group intersection across splits is empty;
   - every group appears exactly once;
   - resulting frame ratios are within a configurable tolerance (e.g., ±5
     percentage points) or warn;
   - no duplicate image hashes/paths across splits.
7. Write `split.json` (seed, ratios, group→split map, counts, input manifest
   hash) and copy/link files into the dataset layout.

Edge cases:
- A group larger than a target split: still assigned whole; ratios may skew;
  warn and record. Optionally cap per-clip frames before splitting (sample at
  most N frames per clip) to reduce imbalance.
- Single-frame groups are allowed but cannot dominate; report counts.
- Tiny datasets: require at least 3 groups; otherwise fail with guidance.
- Symlinks on Windows require privileges; default is copy.

## 6. CLI contract (`scripts/split_by_clip.py`)

```text
python scripts/split_by_clip.py \
  --manifest data/vision/clips/manifest.jsonl \
  --out data/vision/datasets/person_vehicle_v1 \
  --ratios 0.70,0.15,0.15 \
  --seed 42 \
  --stratify camera,daypart \
  --class-names person,bicycle,car,motorcycle,bus,truck \
  --copy \
  [--allow-missing-clip-id] \
  [--dry-run] \
  [--overwrite]
```

Exit codes: `0` success, `2` validation/leakage failure, `3` output exists
without `--overwrite`, `4` I/O failure. `--dry-run` prints the group/split
assignment and invariants without writing files.

## 7. Leakage checks (unit tests, Stage 4)

- Construct synthetic groups with near-identical frames; assert no group spans
  splits.
- Same seed + same manifest → identical split; different seed → different
  assignment but same invariants.
- Missing `clip_id` fails by default; `--allow-missing-clip-id` skips and
  reports.
- Group count/ratio assertions; no duplicate paths; labels match images.
- `split.json` round-trips and contains the manifest hash.
- A regression test replays a real manifest snapshot (once available) and
  asserts zero group overlap.

## 8. Relationship to training

The training script consumes only a split produced here (`data.yaml` +
`split.json`). Training must record `split.json` hash and the dataset manifest
hash in its run metadata so metrics are reproducible. See
[07-training-and-export](07-training-and-export.md).
