# 07 — Offline Training and Export

**Status:** Stage 0 design. Planned modules: `training.py`, `export.py`;
scripts: `scripts/train_yolo.py`, `scripts/export_tensorrt.py`,
`scripts/eval_model.py`.

## 1. Separation from live inference (hard rule)

Training and 24/7 inference must not contend for the RTX 5050.

- The live vision service and training both require the GPU; they are mutually
  exclusive on this single node.
- Planned enforcement:
  - training script checks for a **GPU lock file** (e.g.,
    `data/vision/models/.gpu.lock`) and refuses to start if the live service is
    active unless `--force` is passed after stopping it;
  - service startup warns/refuses if a training lock exists;
  - document a stop-training-start-service runbook;
  - optionally run training on a different machine/cloud GPU; never assume
    both fit in 8 GB.
- Training artifacts live under `runs/` (or `data/vision/runs/`) with a size
  cap and retention (keep last N or best N, see
  [08-retention-and-storage](08-retention-and-storage.md)).

## 2. Environment

- Python 3.11+; dedicated venv (e.g., `.venv-train`) separate from the runtime
  venv.
- Dependencies in `requirements/train.txt` (planned): PyTorch with CUDA 12.8+
  wheels for Blackwell (sm_120), torchvision, Ultralytics (or chosen detector
  framework), OpenCV, NumPy, PyYAML, TensorRT tooling (export/eval).
- Pin versions after verifying they work on the RTX 5050; record them in the
  run metadata. Do not rely on system-wide installs.
- Windows note: TensorRT export/eval is most reliable inside WSL2 or a Linux
  container; document the chosen path at Stage 4.

## 3. Base model and licensing

| Option | Notes | License caution |
|---|---|---|
| YOLO11s (Ultralytics) | Best tooling/community, easy export; default proposal | AGPL-3.0; internal use acceptable, review before redistribution/SaaS |
| D-FINE-S/M | Strong real-time detector; already used for plates in this repo | Verify repository/model license before use |
| RT-DETR / YOLOX-s | Permissive alternatives | Verify specific weights' licenses |

Fine-tune from COCO-pretrained weights. **Do not train from scratch** (data and
compute cost; worse accuracy on a few thousand local frames).

## 4. Training data

Produced by [06-dataset-and-splitting](06-dataset-and-splitting.md):

- Person/vehicle dataset: classes `person, bicycle, car, motorcycle, bus, truck`.
- Plate dataset: plate bounding boxes (and optionally vehicle context crops).
- Validation/test splits are clip-grouped; never re-split randomly.
- Include day/night/IR, weather, empty scenes, and known hard negatives.
- Record dataset hash and `split.json` hash in the run metadata.

## 5. Hyperparameters (initial proposal for 8 GB VRAM)

| Setting | Value | Notes |
|---|---|---|
| Base weights | `yolo11s.pt` (COCO) | Or `yolo11m.pt` only if VRAM headroom is proven |
| `imgsz` | 640 first; evaluate 960 | 960 improves distant objects, costs throughput/VRAM |
| `batch` | 8–16 at 640; 4–8 at 960 | Use AMP; reduce on OOM |
| `epochs` | 100–200 | Early stopping `patience: 30` |
| `optimizer` | auto/SGD/AdamW | Follow framework defaults for the base model |
| `lr0` | 0.001–0.01 | Tune on validation; freeze/unfreeze backbone as needed |
| `workers` | 4–8 | 32 GB RAM and i7-14700K can feed the GPU |
| `cache` | off/`ram` only if dataset fits | 1 TB disk and 32 GB RAM are bounded; measure |
| AMP | on | Essential on 8 GB |
| Augmentation | HSV, scale, translate, mosaic (tone down for IR/night), motion blur, JPEG compression | Validate night performance |
| `close_mosaic` | last 10–15% epochs | Stabilizes final metrics |

Guardrails:
- Monitor `torch.cuda.max_memory_allocated()` and actual dedicated VRAM
  (NVML); log per epoch.
- On OOM: reduce batch → reduce `imgsz` → enable gradient accumulation (keep
  effective batch) → gradient checkpointing as last resort.
- Never run the live service concurrently.
- Save only the best/last weights and periodic checkpoints with a bounded
  retention policy.

## 6. Evaluation

Offline (`scripts/eval_model.py`):
- mAP@50, mAP@50-95, per-class precision/recall; small-object slice.
- False positives per camera-hour on negative/empty clips.
- Plate detector: mAP plus end-to-end plate read accuracy after OCR.
- Latency/throughput benchmark of the exported engine at target batch/resolution.

Acceptance (proposal; finalize with local data):
- Person/vehicle recall > 90%/92% at useful distance.
- False alarms < 1/camera/hour after zones, or a documented baseline to improve.
- Engine meets the per-camera FPS budget with VRAM under `vram_budget_mb`.
- No regression on day/night strata.

## 7. Export and deployment

1. Train → `best.pt`.
2. Export ONNX (static shape for the chosen `imgsz`; document opset).
3. Build TensorRT FP16 engine **on the target RTX 5050** with the exact
   TensorRT/driver version; engines are not portable across versions/GPUs.
   - Limit workspace to the VRAM budget.
   - Prefer static batch = configured `gpu.batch_size` or an explicit small set
     of profiles; dynamic shapes add memory/complexity.
4. Smoke-test the engine (warm-up, one batch, compare boxes to PyTorch/ONNX
   within tolerance).
5. Place under `data/vision/models/<name>/<version>/` with a `model_card.md`:
   base weights, dataset hash, split hash, hyperparameters, metrics, export
   command, TensorRT version, GPU, date, license notes.
6. Only then update `config/vision.yaml` engine paths. Keep the previous
   version for rollback; retention keeps at least one prior known-good engine.

INT8: only after an FP16 baseline; calibrate on clip-grouped calibration data
from the same distribution; validate recall/false alarms; never ship INT8
without side-by-side evaluation.

## 8. Run metadata

Write `run.json` next to weights:
```json
{
  "run_id": "2026-12-19T...",
  "base_model": "yolo11s.pt",
  "dataset_manifest_sha256": "...",
  "split_sha256": "...",
  "imgsz": 960,
  "batch": 8,
  "epochs": 150,
  "amp": true,
  "gpu": "RTX 5050 8GB",
  "torch": "...",
  "cuda": "...",
  "tensorrt": "...",
  "metrics": {"mAP50": 0.0, "mAP50_95": 0.0},
  "license_notes": "..."
}
```

## 9. Test plan for wrappers (Stage 4)

- Dataset/split preflight: refuse missing `data.yaml`/`split.json`, record
  hashes, validate class names match labels.
- GPU lock: training refuses when lock held; service refuses when training lock
  exists (tested with temp dirs, no GPU needed via injectable checker).
- Export preflight: refuse overwrite of a referenced engine without explicit
  flag; verify engine path/dimensions via a fake exporter in unit tests.
- Metadata: run.json contains required fields and hashes.
- No test requires actually training a model; heavy tests are opt-in manual
  scripts with clear commands.
