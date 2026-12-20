# VMS Adapter

Node.js control-plane adapter for the Tiandy and Hikvision NVRs. It reads the
camera inventory, builds direct RTSP/TCP URLs, syncs stream paths into MediaMTX,
and exposes a small HTTP API for the custom UI.

MediaMTX owns the media plane: it pulls each RTSP source on demand and republishes
it as WebRTC and HLS. The adapter does not proxy video bytes.

## Architecture

```
NVRs (RTSP/TCP)
  Tiandy    192.168.1.3:554
  Hikvision 192.168.1.250:554
        |
        v
  MediaMTX  :8554 RTSP, :8888 HLS, :8889 WebRTC, :9997 API
        |
        v
  vms-adapter :3000  -> camera list, stream URLs, health, sync
        |
        v
  Custom UI (WebRTC/WHEP or HLS)
```

## Setup

1. Edit `.env` with the NVR credentials and the host/IP browsers will use:

   ```dotenv
   TIANDY_USER=admin
   TIANDY_PASS=...
   HIK_USER=admin
   HIK_PASS=...
   PUBLIC_HOST=localhost
   ```

   `PUBLIC_HOST` must be reachable from the browser. Use the machine's LAN IP if
   the UI runs on another device.

2. Install dependencies and typecheck:

   ```powershell
   cd E:\baazkonajar\adapter
   npm install
   npm run typecheck
   ```

3. Frigate currently occupies ports 8554/8555/8971. Stop it before starting this
   stack:

   ```powershell
   docker stop frigate
   ```

4. Start MediaMTX + adapter:

   ```powershell
   docker compose up -d --build
   docker compose logs -f adapter
   ```

## API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Adapter and MediaMTX health |
| GET | `/api/cameras` | All cameras with stream URLs and online status |
| GET | `/api/cameras/:id` | One camera |
| GET | `/api/cameras/:id/streams` | Stream URLs and codec/browser support |
| GET | `/api/nvrs` | NVR summary |
| GET | `/api/mediamtx/paths` | Runtime MediaMTX paths |
| POST | `/api/sync` | Re-sync camera paths into MediaMTX |
| POST | `/api/cameras/:id/ptz` | PTZ move/stop via ONVIF (501 when unconfigured) |
| GET | `/api/cameras/:id/snapshot` | Snapshot placeholder (501 for now) |

Example:

```powershell
Invoke-RestMethod http://localhost:3000/health
Invoke-RestMethod http://localhost:3000/api/cameras |
  Select-Object -ExpandProperty cameras |
  Select-Object id, name, group, @{n='online';e={$_.status.online}}
```

## Stream paths

Each NVR camera gets two MediaMTX paths:

- `<camera-id>` — sub-stream (use for the grid)
- `<camera-id>_main` — main stream (use for fullscreen)

MediaMTX URLs:

- WebRTC player: `http://<PUBLIC_HOST>:8889/<path>`
- WHEP endpoint: `http://<PUBLIC_HOST>:8889/<path>/whep`
- HLS: `http://<PUBLIC_HOST>:8888/<path>/index.m3u8`
- RTSP: `rtsp://<PUBLIC_HOST>:8554/<path>`

## Embed cameras

A camera can point at an external live page instead of an NVR channel:

```yaml
- id: fleet_01_vehicle_live
  name: Vehicle Live Camera
  group: Fleet
  embedUrl: https://camera.sapkotakushal.com.np/live.html
```

Embed cameras skip MediaMTX entirely: no paths are synced, `streams` is
`null`, `kind` is `"embed"`, and the UI loads `embedUrl` in an iframe.
`nvr`, `mainPath`, and `subPath` must be omitted when `embedUrl` is set,
and `nvr` + `mainPath` are required when it is not.

## Codec notes

Verified by direct probe on 2026-12-07:

- Tiandy main and sub streams are **HEVC/H.265**.
- Hikvision channels 1–3 refuse their sub-streams over RTSP (`453 Not Enough
  Bandwidth`); the grid uses their HEVC main streams until sub-streams are
  enabled on the NVR. Channel 5 serves both: HEVC main (1440p) and HEVC sub
  (704x576).
- H.264 is the safe codec for browser WebRTC. HEVC support varies by browser.

Every HEVC stream also gets an on-demand `<id>_h264` transcode path: MediaMTX
runs FFmpeg (libx264, veryfast) only while someone watches, so every browser
plays every camera. This needs the `latest-ffmpeg` MediaMTX image. Setting the
Tiandy sub-streams to H.264 in the NVR remains the zero-CPU alternative.

## PTZ (ONVIF)

Cameras with a `ptz` driver block get working pan/tilt/zoom through
`POST /api/cameras/:id/ptz` with `{ action: 'move'|'stop', pan, tilt, zoom }`
(velocities -1..1). Moves auto-stop after 3 seconds even if the matching
stop is lost.

```yaml
- id: hik_05_cam_192_168_1_64
  ptz: { driver: onvif, channel: 5 }
```

By default the driver talks ONVIF to the NVR host on port 80 with the
NVR credentials, and picks the media profile matching `channel` (by name,
then by position). Override with `host`, `port`, `usernameEnv`,
`passwordEnv`, or an explicit `profile` token. `ptz: true` alone only
marks capability (`ptzReady: false`). If profile auto-select fails, the
502 response lists the available profiles — copy one into `profile:`.

Hikvision notes: the NVR must have ONVIF enabled (Network → Advanced →
Integration Protocol on most firmware), reachable on the HTTP port, with
an ONVIF user. The `HIK_USER`/`HIK_PASS` admin account usually works.

## MediaMTX sync

The adapter adds/updates paths through the MediaMTX API at startup and every 30
seconds. Paths are configured with:

- `sourceOnDemand: true`
- `rtspTransport: tcp`
- `sourceOnDemandStartTimeout: 10s`
- `sourceOnDemandCloseAfter: 30s`

Stale paths are not deleted automatically, so manual MediaMTX paths are safe.

## Security

- `.env` contains plaintext NVR credentials and the MediaMTX API password; it is
  gitignored.
- MediaMTX API access uses the dedicated `vms` user configured in
  `mediamtx.yml`. Change `MEDIAMTX_API_PASS` in both `.env` and `mediamtx.yml`
  together before deployment.
- RTSP, HLS, and WebRTC endpoints are open to the LAN for now. Set
  `ADAPTER_API_KEY` to require `Authorization: Bearer <key>` or `X-API-Key` on
  the adapter.
- Do not expose ports 8554/8888/8889/9997/3000 to the internet without a VPN or
  reverse proxy with auth/TLS.

## Next steps

1. Test HLS/WebRTC playback for one Hikvision and one Tiandy camera.
2. Add UI auth and a camera grid.
3. Implement snapshots (FFmpeg or NVR snapshot APIs).
4. Test PTZ on the LAN against the Hikvision NVR; add `ptz` driver
   blocks for the two Tiandy PTZ cameras once their ONVIF path is verified.
5. Add recording/playback if needed.
