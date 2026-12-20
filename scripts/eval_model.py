"""Planned offline evaluation CLI — Stage 0 skeleton.

Stage: 4 (implemented later).

Planned CLI (draft):
    python scripts/eval_model.py --engine data/vision/models/.../model.engine \
        --data data/vision/datasets/person_vehicle_v1/data.yaml \
        --split test --out data/vision/runs/eval-<date>.json

Behavior:
- Report mAP@50, mAP@50-95, per-class precision/recall, small-object slice.
- Measure false positives per camera-hour on negative/empty clips.
- Benchmark latency/throughput at target batch/resolution under the VRAM budget.
- Compare against the prior known-good engine; no model promotion without a
  documented comparison.

No implementation in Stage 0.
"""

from __future__ import annotations
