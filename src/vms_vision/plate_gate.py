"""License-plate pre-OCR gate — Stage 0 skeleton.

Stage: 3 (implemented later).

Planned behavior:
- Accept only ``license_plate`` detections passing confidence, pixel width/
  height, sharpness (variance of Laplacian), track hits, cooldown, zone, and
  per-camera rate gates.
- Extract a padded, optionally upscaled crop; save it through the bounded
  crop-save path (retention-aware).
- Coalesce pending crops per ``(camera_id, track_id)`` by crop quality.
- Increment labeled rejection/coalescing counters; never call OCR inline.

See ``docs/vision-pipeline/05-plate-gating-and-ocr.md``.

No implementation in Stage 0.
"""

from __future__ import annotations

__all__: list[str] = []
