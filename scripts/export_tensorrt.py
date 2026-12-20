"""Planned TensorRT export CLI — Stage 0 skeleton.

Stage: 4 (implemented later).

Planned CLI (draft):
    python scripts/export_tensorrt.py --weights data/vision/runs/best.pt \
        --imgsz 640 --batch 8 --fp16 \
        --out data/vision/models/person_vehicle/2026-12-19

Behavior:
- Export ONNX then build a TensorRT engine on the target RTX 5050.
- Cap workspace to the VRAM budget; smoke-test warm-up + one batch.
- Write a model card (hashes, metrics, versions, license notes) and keep the
  prior known-good engine for rollback.

No implementation in Stage 0.
"""

from __future__ import annotations
