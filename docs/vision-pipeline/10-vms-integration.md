# 10 — VMS Integration (`vms_adapter.py`)

**Status:** Stage 2 implemented (`vms_adapter.py`, `tests/test_vms_adapter.py`,
wired into `service.py` and `scripts/run_vision.py`). Existing Node adapter, web
UI, MediaMTX config, and compose file remain untouched.

## 1. What exists today

| Component | Location | Relevant facts |
|---|---|---|
| MediaMTX | `docker-compose.yml` | RTSP `:8554`, HLS `:8888` (host-bound to `127.0.0.1:8891` in compose), WebRTC `:8889`, API `:9997`; paths are on-demand with 30 s close-after |
| Node adapter | `adapter/` | Fastify; camera inventory from `adapter/config/cameras.yaml`; `/api/cameras` DTO includes `streams.sub/main.rtsp`, `transcoded`, `codecs`, `status`; `/health`; PTZ |
| Web UI | `web/` | Next.js; browser-side MediaPipe tracking on one camera; face-api watchlist; on-demand plate scan; no server-side track/event API |
| Clip recording | **not present** | Assumption A1; vision consumes clips read-only when a recorder is added |
| Python | **not present** | New package under `src/vms_vision/` |

## 2. `vms_adapter.py` responsibilities

1. **Discover cameras** from the Node adapter:
   - `GET {adapter_url}/api/cameras` (default `http://127.0.0.1:3002`);
   - include only `kind == "nvr"` with `streams != null`;
   - skip embed cameras (`fleet_01_vehicle_live` today);
   - retry with backoff; cache last known inventory when adapter is down;
   - optional fallback: parse `adapter/config/cameras.yaml` with env-resolved
     credentials and construct MediaMTX URLs directly (documented, not primary).
2. **Resolve RTSP sources through MediaMTX**, not the NVR:
   - sub: `rtsp://<mediamtx_host>:<rtsp_port>/<camera-id>`
   - main: `rtsp://<mediamtx_host>:<rtsp_port>/<camera-id>_main`
   - honor `PUBLIC_HOST`/port overrides only if explicitly configured; default
     to `127.0.0.1:8554` on the same node.
   - Because paths are `sourceOnDemand`, a vision reader keeps the path active
     while running; document increased NVR load and use per-camera enable lists.
3. **Merge config** from `config/vision.yaml` (runtime, not the example file):
   - global defaults + per-camera overrides + include/exclude lists;
   - camera-specific detection FPS, source (sub/main), plate source, zones,
     enable/disable;
   - validate unknown camera ids and reject/warn.
4. **Start/stop pipelines**:
   - one capture worker per enabled camera;
   - start/stop on config reload or camera list changes;
   - clean shutdown on signals.
5. **Publish events**:
   - Stage 2: JSONL sink (default) under `data/vision/events/`;
   - Stage 3: add `PlateOcrResult` events;
   - future: optional `adapter_webhook` POST to a Node endpoint or a
     WebSocket/SSE bridge for the UI. No existing route is modified without an
     approved integration stage.
6. **Expose status** for operators/soak tests:
   - local HTTP status (default `127.0.0.1:3010`) with camera states, queue
     depths, VRAM, disk, model versions;
   - never expose camera credentials.

### Stage 2 implementation notes

- `vms_adapter.py` implements the bridge: `fetch_cameras` parses the adapter
  `/api/cameras` JSON (keeps `kind == "nvr"` with streams, skips embed tiles),
  `CameraInventoryProvider` refreshes on cadence with an atomic cache under
  `<paths.data_root>/cache/cameras.json`, falls back to cache when the adapter
  is unreachable (status `degraded`), and never logs or writes credentials.
- Optional adapter auth is read from `VISION_ADAPTER_API_KEY` (fallback
  `ADAPTER_API_KEY` when `ADAPTER_API_KEY` is the adapter's key) at call time;
  no secret is persisted or printed.
- `resolve_mediamtx_url` builds `rtsp://<base>/<camera-id>` (sub) or
  `<camera-id>_main` (main) from `runtime.mediamtx_rtsp_base` (default
  `rtsp://127.0.0.1:8554`) instead of using adapter-provided stream URLs.
- `select_cameras` applies per-camera overrides, `cameras.include` /
  `cameras.exclude`, returns enabled/skipped ids and warnings for unknown ids.
- `events.py` implements the envelope/builders (with recursive redaction of
  secrets, data URLs, and image payloads) and rotating JSONL sink; Stage 2
  rejects `sqlite`/`webhook` sinks with `EventError` (unsupported in Stage 2).
- `scripts/run_vision.py` loads config, applies repeatable `--camera` filters,
  validates in `--dry-run`, and runs `VisionService` with rotating file logging.

## 3. Event schema (planned)

```json
{
  "schema_version": 1,
  "event_type": "tracked_detection",
  "camera_id": "hik_05_cam_192_168_1_64",
  "emitted_at_wall": 1790000000.0,
  "data": {
    "track_id": 42,
    "label": "person",
    "kind": "person",
    "x": 0.31, "y": 0.22, "w": 0.06, "h": 0.19,
    "confidence": 0.91,
    "hits": 6,
    "lost": false,
    "zone_hits": ["sidewalk"],
    "captured_at_wall": 1789999999.9,
    "clip_id": null
  }
}
```

Plate events use `event_type: "plate_ocr_result"` with the
`PlateOcrResult` fields. Status/alert events use
`camera_status`/`telemetry_alert`.

## 4. UI integration options (future stage, not now)

| Option | Pros | Cons | Recommendation |
|---|---|---|---|
| **A. JSONL/SQLite only** | Zero changes to existing stack; useful for debugging/eval | No live boxes in UI | Stage 2 default |
| **B. Adapter proxy + polling/SSE** | UI can show server tracks for all cameras; keeps one origin/API key handling | New adapter route/UI work; overlay latency alignment | Stage 5 preferred |
| **C. Direct WebSocket from Python service to browser** | Lowest latency; independent of adapter | New port/auth/CORS surface; UI changes | Only if B proves insufficient |
| **D. Server-rendered annotated video** | Perfect box alignment; works on any client | Extra encode/bandwidth/CPU; heavy | Not planned |

**Overlay alignment warning:** server tracks are computed on the live source,
while the browser may play a delayed stream (HLS can be seconds). For
pixel-accurate live boxes, use WebRTC and timestamp alignment/prediction, or
keep browser-side inference for the tracked camera and use server tracks for
events/alerts. Decide at Stage 5 with measurements.

## 5. Planned file-level touch map (future stages)

| Stage | Files | Change |
|---|---|---|
| 1 | `src/vms_vision/contracts.py`, `config.py`, `queues.py`, `telemetry.py`, `retention.py`, `tests/*`, `config/vision.example.yaml`, `pyproject.toml`, requirements | Pure Python foundations; no existing files changed |
| 2 | `src/vms_vision/frame_sources.py`, `detector.py`, `tracker.py`, `zones.py`, `events.py`, `pipeline.py`, `service.py`, `vms_adapter.py`, `scripts/run_vision.py` | Person/vehicle tracking sidecar; JSONL events; optional local status HTTP — **implemented 2026-12-19** |
| 3 | `src/vms_vision/plate_gate.py`, `ocr_worker.py`, `ocr_engine.py`, `scripts/soak_test.py` | Plate gating + async OCR + soak harness |
| 4 | `src/vms_vision/dataset.py`, `split_by_clip.py`, `training.py`, `export.py`, `scripts/*` | Dataset split, offline training/export |
| 5 (only if approved) | `adapter/src/*`, `web/lib/*`, `web/components/*`, `docker-compose.yml`, `web` proxy | Live server-track events in UI; compose service + GPU reservation |
| — | `adapter/config/cameras.yaml` | **Unchanged**; vision config stays in `config/vision.yaml` to avoid coupling |

Existing adapter/web behavior, ports, and MediaMTX paths must remain unchanged
unless a stage explicitly scopes them.

## 6. Docker/Compose integration (future, Stage 5)

Proposed optional service (not added yet):

```yaml
vision:
  build: ./vision            # or a Python image with CUDA runtime
  profiles: ["vision"]
  restart: unless-stopped
  env_file: ./vision/.env
  volumes:
    - ./config:/app/config:ro
    - ./data/vision:/app/data/vision
    - ./logs/vision:/app/logs/vision
  ports:
    - "127.0.0.1:3010:3010"
  deploy:
    resources:
      reservations:
        devices:
          - driver: nvidia
            count: 1
            capabilities: [gpu]
  depends_on: [mediamtx, adapter]
```

- GPU access on Windows requires Docker Desktop + WSL2 + NVIDIA Container
  Toolkit; document the exact setup at implementation time.
- The service reads MediaMTX RTSP (`rtsp://mediamtx:8554/<id>`) inside the
  compose network; host port `8554` is also available.
- Training is a separate, manually run environment, not a compose service.

## 7. Configuration split

- `config/vision.example.yaml` — committed, commented, safe defaults.
- `config/vision.yaml` — operator copy (gitignored when a repo exists), with
  real paths, camera include lists, thresholds, zones.
- Credentials: prefer the adapter API (no credentials in vision config). If
  fallback YAML parsing is used, read credentials from env as the adapter does;
  never write secrets to vision files or logs.

## 8. Failure modes and behavior

| Scenario | Behavior |
|---|---|
| Adapter unreachable at startup | Retry with backoff; optional YAML fallback; status `degraded` |
| Camera removed from adapter | Stop its pipeline; keep events; log |
| MediaMTX path not ready | Retry RTSP; count reconnect; status per camera |
| Config invalid | Fail startup with a clear error (no partial silent config) |
| Existing UI unchanged | No breakage; vision events are additive files/endpoints |
| Clip recorder added later | Configure its root as read-only dataset input; never delete its files |

## 9. Open questions

1. Exact clip recorder path/format and whether it exposes a manifest (A1).
2. Which cameras are in the first enabled set (A2).
3. Whether the UI should show server-side boxes and, if so, how to align
   timestamps with WebRTC/HLS playback (A5).
4. Whether to add a dedicated `/api/vision/*` proxy to the adapter or keep the
   vision service local-only (A5).
