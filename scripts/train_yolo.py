"""Planned offline YOLO fine-tuning CLI — Stage 0 skeleton.

Stage: 4 (implemented later).

Planned CLI (draft):
    python scripts/train_yolo.py --data data/vision/datasets/person_vehicle_v1/data.yaml \
        --base yolo11s.pt --imgsz 640 --batch 8 --epochs 150 --amp \
        --out data/vision/runs/person_vehicle_v1

Behavior:
- Acquire the GPU lock; refuse to run while the live service is active.
- Preflight dataset/split hashes and class names.
- Train with AMP and OOM guardrails; write run.json metadata.
- Bound checkpoints/runs; never start inference automatically.

See ``docs/vision-pipeline/07-training-and-export.md``.

No implementation in Stage 0.
"""

from __future__ import annotations
