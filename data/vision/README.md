# Vision runtime data (Stage 0 skeleton)

This directory is for artifacts owned by the planned vision pipeline. It is
**not** the external clip recorder; clips are read-only input when a recorder is
added (assumption A1).

| Subdirectory | Contents | Retention |
|---|---|---|
| `clips/` | Read-only recorder input (placeholder; confirm path/format) | Not managed by vision |
| `crops/` | Person/vehicle debug/evidence crops | TTL + size cap |
| `plates/` | Plate crops used for OCR | TTL + size cap |
| `events/` | Rotating JSONL / optional SQLite events | TTL + size cap |
| `datasets/` | Clip-grouped YOLO datasets | Size cap, manual pruning |
| `runs/` | Training runs/checkpoints | Size cap, keep last/best N |
| `models/` | ONNX/TensorRT engines + model cards | Keep current + prior known-good |

Rules:
- Never place credentials here.
- Retention must not delete files outside configured vision roots.
- Do not commit generated artifacts when this becomes a git repository.
- Default budgets live in `config/vision.example.yaml` and
  `docs/vision-pipeline/08-retention-and-storage.md`.
