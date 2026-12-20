# Vision logs (Stage 0 skeleton)

Planned rotating logs and telemetry for the vision pipeline:

- `vision.log` — application log (rotating).
- `telemetry-YYYYMMDD-HHMMSS.jsonl` — VRAM, queues, latency, disk, drops.
- `soak-*.jsonl` — soak-test samples/summaries.

Retention: size + TTL per `config/vision.example.yaml` (`logs` category).
Do not commit generated logs.
