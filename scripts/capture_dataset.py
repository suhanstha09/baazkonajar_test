"""Planned dataset capture CLI — Stage 0 skeleton.

Stage: 4 (implemented later).

Planned CLI (draft):
    python scripts/capture_dataset.py --config config/vision.yaml \
        --out data/vision/datasets/raw --fps 1 --duration 1h \
        [--camera <id>] [--clip-manifest <path>]

Behavior:
- Read MediaMTX RTSP (or an existing clip directory) and sample bounded frames.
- Write images + manifest rows with camera_id/frame_seq/timestamps/clip_id.
- Enforce per-camera/day caps and disk reserve; never modify source clips.

No implementation in Stage 0.
"""

from __future__ import annotations
