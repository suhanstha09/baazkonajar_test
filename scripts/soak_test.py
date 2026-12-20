"""Planned soak/telemetry harness — Stage 0 skeleton.

Stage: 3 (implemented later).

Planned CLI (draft):
    python scripts/soak_test.py --duration 24h --interval 10s \
        --status-url http://127.0.0.1:3010/status \
        --out logs/vision/soak.jsonl \
        --max-vram-mb 6144 --min-free-gb 50 --max-queue-depth 64

Behavior:
- Sample dedicated VRAM, RSS, queue depths, latency, drops, OCR health, and
  disk free from the local status endpoint (or tail telemetry JSONL).
- Write bounded rolling samples; compute summary (min/max/mean/p95, trends).
- Pass/fail on VRAM cap, queue bounds, disk reserve, latency, leaks, restarts.
- Exit 0 pass / 1 fail / 2 harness error; support a synthetic dry-run mode.

No implementation in Stage 0.
"""

from __future__ import annotations
