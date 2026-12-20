# Sentinel VMS — Centralized Camera Monitoring

One web console for all NVRs. Today: Tiandy (192.168.1.3, 16 cameras),
Hikvision (192.168.1.250, 4 cameras), and the Cartracker vehicle live page
as an embedded tile. Monitoring only for now.

```
NVRs (RTSP/TCP) → MediaMTX (WebRTC/HLS) → adapter (control API) → web UI
```

## Quick start

```powershell
cd E:\baazkonajar
docker compose up -d --build
```

Open <http://localhost:3000>. Adapter health: <http://localhost:3002/health>.

Stop Frigate first if it runs here — it takes port 8554:

```powershell
docker stop frigate
```

## Ports

| Service  | Port | URL                       |
|----------|------|---------------------------|
| Web UI   | 3000 | http://localhost:3000     |
| Adapter  | 3002 | http://localhost:3002/api/cameras |
| RTSP     | 8554 | rtsp://localhost:8554/\<camera-id> |
| HLS      | 8888 | http://localhost:8888/\<camera-id>/index.m3u8 |
| WebRTC   | 8889 | http://localhost:8889/\<camera-id> |

## Configure

- `adapter/.env` — NVR credentials and `PUBLIC_HOST` (set to this machine's
  LAN IP when opening the UI from another device).
- `adapter/config/cameras.yaml` — NVRs and camera channels. A new brand is a
  new `nvrs:` entry plus its cameras; no code change. The file is mounted live
  into the container, so after editing just run `docker restart vms-adapter`.
- Details: [adapter README](adapter/README.md), [web README](web/README.md).

## Dev mode

```powershell
cd E:\baazkonajar
docker compose up -d          # MediaMTX + adapter
cd E:\baazkonajar\web
npm install
npm run dev                   # UI on http://localhost:3001
```

## Notes

- Hikvision sub-streams are H.264 and play directly. Tiandy streams are HEVC
  and are transcoded to H.264 on demand (only while watched), so every browser
  plays every camera. Setting the Tiandy sub-stream to H.264 in the NVR would
  remove the transcode CPU cost.
- PTZ works on cameras with a configured driver (currently the Hikvision
  192.168.1.64); server snapshots still return 501. The player has
  client-side PNG snapshots.
- The Tracking toggle runs on-device AI detection (people, vehicles,
  faces) on ONE feed only — the 192.168.1.64 camera — for maximum
  accuracy at minimum memory. Models ship with the app under
  `web/public/models/`.
- Suspect watchlist: enroll face photos in the header panel; matches raise
  sighting alerts from the tracked 192.168.1.64 feed.
- Plate scan: the player has an on-demand number-plate detect + OCR scan.
- LAN only. Do not expose these ports to the internet without a VPN or
  authenticated reverse proxy.

## Server-side vision pipeline (Stage 1 foundations implemented)

A Python sidecar for person/vehicle tracking, license-plate detection, async
OCR, clip-grouped dataset splitting, and offline YOLO fine-tuning is being built
in stages. **Stage 1 foundations** — contracts, config loading/validation,
bounded queues, telemetry primitives, and retention/storage guards — are
implemented with unit tests. Capture, detection, tracking, OCR, datasets,
training, and export are still stubs; nothing runs against live cameras yet.
It will operate alongside the existing adapter, MediaMTX, and web UI without
changing them.

- Start here: [docs/vision-pipeline/00-overview.md](docs/vision-pipeline/00-overview.md)
- Roadmap and stage gates: [docs/vision-pipeline/11-roadmap-and-stages.md](docs/vision-pipeline/11-roadmap-and-stages.md)
- Stage 1 report: [docs/vision-pipeline/15-stage-1-report.md](docs/vision-pipeline/15-stage-1-report.md)
- Agent rules: [AGENTS.md](AGENTS.md)
- Config template: [config/vision.example.yaml](config/vision.example.yaml) (validated by Stage 1)
- Run Stage 1 tests: `pip install pytest PyYAML`, then `python -m pytest` (63 passed, 1 skipped on Windows without symlink privilege)
