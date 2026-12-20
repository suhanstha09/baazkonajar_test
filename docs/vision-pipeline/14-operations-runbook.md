# 14 — Operations Runbook

**Status:** Stage 2 implemented. `scripts/run_vision.py` (`--dry-run`,
`--camera`, live run), the local loopback status endpoint, rotating file
logging, and telemetry sampling are valid now; OCR/retention sweeps/soak and
dataset/training commands remain future stages. Existing VMS behavior is
unchanged.

## 1. Service lifecycle (Stage 2 implemented)

```powershell
# One-time (runtime venv; packages still need operator pinning on the GPU host)
py -3.11 -m venv .venv-vision
.\.venv-vision\Scripts\Activate.ps1
pip install -r requirements/vision.txt

# Validate config/inventory/model/zones without starting workers (Stage 2)
python scripts/run_vision.py --config config/vision.yaml --dry-run

# Optionally restrict to selected cameras (repeatable)
python scripts/run_vision.py --config config/vision.yaml --camera <camera-id>

# Run in the foreground
python scripts/run_vision.py --config config/vision.yaml

# Check local status (loopback only, never exposed publicly)
Invoke-RestMethod http://127.0.0.1:3010/status
Invoke-RestMethod http://127.0.0.1:3010/health

# Graceful stop: Ctrl+C (SIGINT), Ctrl+Break, or SIGTERM; wait for workers/event flush
```

- The service is additive: do not stop the Node adapter, MediaMTX, or web.
- `VisionService` loads `config/vision.yaml` once at startup; edit + restart to
  apply changes. Adapter inventory and detector startup retry in-process.
- Status HTTP binds loopback only (`127.0.0.1`; non-loopback host is rejected
  unless the status server is disabled) and responses never include credentials
  or RTSP URLs. `/health` returns 503 unless state is `running` or `degraded`.
- On Windows, run it under a process supervisor (NSSM/Task Scheduler) or the
  optional compose service at Stage 5.
- Logs: `logs/vision/vision.log` (rotating, 10 MB × 5); telemetry:
  `logs/vision/telemetry.jsonl` (rotating writer); events:
  `data/vision/events/events.jsonl`.
- Config: copy `config/vision.example.yaml` to `config/vision.yaml`; keep it
  free of credentials.
- Exit codes: 0 ok, 1 fatal runtime/model/inventory error, 2 config/CLI error.
- `--dry-run` fails non-zero if inventory is unavailable and uncached, the
  model path is missing, MediaMTX URL resolution fails, or a camera with
  `zones_required` has no zones.

## 2. Daily checks

| Check | Command / source | Healthy |
|---|---|---|
| Service up | status endpoint / process supervisor | `status: ok` |
| Cameras | status JSON | all enabled cameras `online` |
| VRAM | telemetry `vram_used_mb`, `vram_peak_mb` | below `vram_budget_mb`; no upward trend |
| Queues | telemetry `queues` | depths ≤ caps; stale drops expected under load |
| Latency | telemetry `latency_ms` | detect/track p95 < 300 ms |
| OCR | `ocr.errors`, queue depth, circuit state | no sustained backlog/errors |
| Disk | `disk.free_gb`, category usage | above `min_free_gb`; no emergency mode |
| Logs | `logs/vision` | rotating; no disk-full/error spam |

## 3. Camera onboarding / removal

1. Add/remove the camera in `adapter/config/cameras.yaml` (existing workflow;
   restart `vms-adapter`).
2. Confirm it appears at `http://localhost:3002/api/cameras` with `streams`.
3. Add an override in `config/vision.yaml` if needed (enable, FPS, source,
   zones, plate branch).
4. Restart the vision service; verify status shows the camera and frames flow.
5. If the camera is an embed (`kind: embed`), it is always skipped.
6. Never add credentials to `config/vision.yaml`; the adapter owns them.

## 4. Model rollout and rollback (Stage 4+)

Rollout:
1. Train/export offline with the GPU lock (live service stopped or different
   machine).
2. Review `run.json`/model card: dataset/split hashes, metrics, VRAM/latency.
3. Place the engine under `data/vision/models/<name>/<version>/`.
4. Update `detector.engine_path` (and plate path) in `config/vision.yaml`.
5. Restart the service; watch telemetry and events for 15–30 minutes.
6. Keep the previous version for rollback (retention keeps current + prior).

Rollback:
1. Point config back to the prior known-good engine path.
2. Restart; confirm `describe()`/status reports the expected version.
3. Record the reason in `12-risks-and-decisions.md` if it changes a decision.

## 5. Dataset and training runbook (Stage 4+)

1. Confirm the clip recorder path/format (`clip_id`) — assumption A1.
2. Capture/sample frames with bounded per-camera/day caps.
3. Label person/vehicle (and plates separately); include hard negatives.
4. Run `scripts/split_by_clip.py`; inspect `split.json` and group overlap
   assertions; never use a frame-random split.
5. Stop the live service or acquire the GPU lock.
6. Train with `scripts/train_yolo.py`; monitor VRAM and OOM; keep run metadata.
7. Evaluate with `scripts/eval_model.py`; compare to the current engine.
8. Export with `scripts/export_tensorrt.py`; smoke-test; roll out per §4.

## 6. Troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| No events for a camera | RTSP path not ready, camera disabled, adapter inventory stale | Check status, `/api/cameras`, MediaMTX path readiness, reconnect counters |
| Camera reconnect loop | NVR session limit, network, HEVC decode issue | Check MediaMTX logs, reduce enabled cameras/FPS, verify path via `ffplay`/VLC |
| VRAM near/over budget | Batch/resolution too high, multiple GPU users | Lower `gpu.batch_size`, use 640, close other GPU apps; check NVML dedicated usage |
| Detection latency high | GPU saturated, too many cameras, OCR on GPU | Reduce FPS/batch, keep OCR on CPU, disable plate branch temporarily |
| OCR queue backlog | Plates too frequent, engine slow/hung | Tighten gate/cooldown, check circuit breaker, raise CPU workers only if RAM allows |
| Disk warning/emergency | Crops/logs/datasets grew, recorder using disk | Check retention logs, lower TTL/caps, prune datasets/runs, keep external clips untouched |
| TensorRT load failure | Engine built for another GPU/version | Rebuild on the RTX 5050 with the installed TensorRT; keep ONNX fallback |
| Plate text inaccurate | Small/blurry/angled plates, wrong crop source | Raise min size/sharpness, use main stream, improve camera angle/zoom |
| UI boxes misaligned (future) | HLS latency vs live detections | Use WebRTC + timestamp alignment or keep browser-side overlay |
| Adapter down | Node service/MediaMTX issue | Fix adapter first; vision uses cached inventory and reconnects |

## 7. Security and privacy

- Bind the status endpoint to `127.0.0.1`; never expose it to the internet.
- No credentials in vision config/logs/events; camera access stays through the
  adapter/MediaMTX.
- Restrict filesystem permissions on `data/vision` (person/plate images).
- Define retention and access policy for crops/events before enabling
  production alerts.
- Follow local privacy law for plate/person imagery; document approvals.
- Keep Docker/NVIDIA/TensorRT patched; pin and record versions.

## 8. Backup and recovery

- Back up: `config/vision.yaml`, `data/vision/models` (engines + model cards),
  `data/vision/datasets/*/split.json`/`data.yaml` (or their hashes), and
  `data/vision/events` if audit is required.
- Do not back up transient crops/logs by default.
- TensorRT engines can be rebuilt from ONNX/weights; keep those too.
- Recovery: restore config/models, rebuild engines if needed, restart service,
  verify status/telemetry, replay a short clip through the pipeline.

## 9. Change management

- Follow the stage gates in
  [11-roadmap-and-stages](11-roadmap-and-stages.md).
- Update docs/decisions before or with each change.
- Run unit tests + at least a 1-hour smoke soak before a stage is accepted.
- Never modify existing adapter/web/compose behavior outside an approved stage.
