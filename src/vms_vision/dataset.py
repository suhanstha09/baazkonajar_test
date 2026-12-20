"""Dataset discovery/export — Stage 0 skeleton.

Stage: 4 (implemented later).

Planned behavior:
- Read clip/event manifests and sample frames at a bounded rate.
- Write YOLO images/labels + a manifest row per sample with camera_id,
  frame_seq, timestamps, and ``clip_id``/``event_id`` provenance.
- Validate image/label pairing, class names, and output bounds.
- Atomic writes; never modify or delete source clips.
- Feed ``split_by_clip.py``; never perform a frame-random split.

See ``docs/vision-pipeline/06-dataset-and-splitting.md``.

No implementation in Stage 0.
"""

from __future__ import annotations

__all__: list[str] = []
