"""ONNX / TensorRT export — Stage 0 skeleton.

Stage: 4 (implemented later).

Planned behavior:
- Export a trained checkpoint to ONNX (documented opset/static shape).
- Build a TensorRT FP16 engine on the target RTX 5050 with the exact
  TensorRT/driver version; cap workspace to the VRAM budget.
- Smoke-test the engine (warm-up + one batch; compare boxes to PyTorch/ONNX).
- Version artifacts under ``models/<name>/<version>/`` with a model card
  (dataset/split hashes, metrics, export command, versions, license notes).
- Keep the current + one prior known-good engine; support rollback.

INT8 only after an FP16 baseline, with calibration and side-by-side validation.

No implementation in Stage 0.
"""

from __future__ import annotations

__all__: list[str] = []
