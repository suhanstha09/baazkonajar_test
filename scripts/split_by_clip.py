"""Planned clip-grouped split CLI — Stage 0 skeleton.

Stage: 4 (implemented later).

Planned CLI (draft):
    python scripts/split_by_clip.py \
        --manifest data/vision/clips/manifest.jsonl \
        --out data/vision/datasets/person_vehicle_v1 \
        --ratios 0.70,0.15,0.15 --seed 42 \
        --stratify camera,daypart \
        --class-names person,bicycle,car,motorcycle,bus,truck \
        [--copy] [--allow-missing-clip-id] [--dry-run] [--overwrite]

Guarantees:
- Whole ``clip_id``/event-window groups go to exactly one split.
- Missing group ids fail by default (no random frame fallback).
- Writes ``split.json`` with seed/ratios/group map/input hash and asserts zero
  overlap/duplicate paths.

See ``docs/vision-pipeline/06-dataset-and-splitting.md``.

No implementation in Stage 0.
"""

from __future__ import annotations
