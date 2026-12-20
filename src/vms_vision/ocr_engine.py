"""OCR engine adapters — Stage 0 skeleton.

Stage: 3 (implemented later).

Planned backends:
- PaddleOCR (preferred candidate; English + Nepali/Devanagari).
- Tesseract (fallback; ``eng``/``nep`` data, configurable PSM).
- Fake engine for unit tests (scripted text/confidence/latency/errors).

Rules:
- CPU by default to protect the 8 GB VRAM budget.
- Record preprocessing steps and engine/version in telemetry.
- No secrets; no network downloads at runtime (models provisioned offline).

See ``docs/vision-pipeline/05-plate-gating-and-ocr.md``.

No implementation in Stage 0.
"""

from __future__ import annotations

__all__: list[str] = []
