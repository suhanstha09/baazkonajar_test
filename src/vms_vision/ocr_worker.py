"""Async plate OCR worker — Stage 0 skeleton.

Stage: 3 (implemented later).

Planned behavior:
- One dedicated worker (thread/subprocess) consuming a bounded OCR queue.
- Timeout, retry, circuit breaker, and clean shutdown; never blocks tracking.
- Normalize text safely; keep raw engine output in ``PlateRead``.
- Aggregate reads per ``(camera_id, track_id)`` with a time window, weighted
  voting, agreement threshold, dedupe/revise, and flush on track end.
- Emit ``PlateOcrResult`` events and telemetry.

See ``docs/vision-pipeline/05-plate-gating-and-ocr.md``.

No implementation in Stage 0.
"""

from __future__ import annotations

__all__: list[str] = []
