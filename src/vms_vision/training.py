"""Offline training wrapper — Stage 0 skeleton.

Stage: 4 (implemented later).

Planned behavior:
- Enforce mutual exclusion with live inference via a GPU lock.
- Preflight dataset/split files and hashes; validate class names.
- Fine-tune a pretrained detector (YOLO11s baseline; license decision Q-001)
  with AMP, bounded batch/resolution, and OOM guardrails.
- Write ``run.json`` metadata (base model, dataset/split hashes, hyperparams,
  GPU/CUDA/TensorRT versions, metrics, license notes).
- Bound checkpoints/runs via retention (keep last/best N).

No implementation in Stage 0.
"""

from __future__ import annotations

__all__: list[str] = []
