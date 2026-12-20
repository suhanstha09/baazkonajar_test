"""Clip-grouped dataset splitting — Stage 0 skeleton.

Stage: 4 (implemented later).

Planned behavior:
- Group samples by ``clip_id`` or event-window id; assign whole groups to
  train/val/test (deterministic seed, optional camera/day-part stratification).
- Fail loudly on missing group ids unless explicitly allowed; never fall back
  to frame-random assignment.
- Assert zero group overlap, duplicate paths, or image/label mismatches.
- Write ``split.json`` (seed, ratios, group→split map, input hash) and the
  YOLO dataset layout; support ``--dry-run``/``--overwrite``.

See ``docs/vision-pipeline/06-dataset-and-splitting.md``.

No implementation in Stage 0.
"""

from __future__ import annotations

__all__: list[str] = []
