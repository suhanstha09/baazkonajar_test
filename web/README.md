# Sentinel VMS — Web UI

Next.js frontend for the VMS control plane. It talks to the Node adapter through
a server-side proxy, then plays camera streams directly from MediaMTX.

## Run locally

The adapter stack must be running first:

```powershell
cd E:\baazkonajar
docker compose up -d
```

Then start the UI:

```powershell
cd E:\baazkonajar\web
npm install
npm run dev
```

Open <http://localhost:3001>.

`ADAPTER_URL` defaults to `http://127.0.0.1:3000` in `.env.local`. The browser
never talks to the adapter directly; `/backend/*` is proxied by Next.js so the
adapter does not need to expose CORS to every client.

## What it does

- Camera grid with search, NVR/group filters, PTZ filter, and 2/3/4-column
  density.
- Live player modal with sub/main stream switching.
- WebRTC (WHEP) playback for H.264 streams.
- HLS playback for streams the browser can decode (H.264, and HEVC where
  supported).
- Client-side PNG snapshot from the current video frame.
- Health, NVR inventory, and MediaMTX path table in the System tab.
- Auto-refresh every 15 seconds and on window focus.
- Live wall: visible tiles play muted live video and unload off-screen.
- Embed tiles: external live pages (e.g. the vehicle tracker) load in an
  iframe tile and fullscreen modal instead of MediaMTX video.
- Tracking toggle: real on-device person, face, and object boxes over
  live NVR video (see below).
- Suspect watchlist: upload a face photo, get alerted on sightings.
- Plate scan: on-demand number-plate detection + OCR in the player.

## Live wall

The grid plays muted live video in every visible tile and unloads tiles that
scroll out of view or when the tab hides, so the stream count follows what is
on screen. Tiles keep playing for 10 seconds after scrolling out of view so
quick scroll-backs resume instantly. The Live toggle pauses the wall back to
static cards and lowers CPU and network use. HEVC cameras play through their
on-demand H.264 transcodes.

## Tracking overlay (on-device AI)

Tracking runs on ONE feed only — the 192.168.1.64 camera
(`hik_05_cam_192_168_1_64`, see `lib/tracking-config.ts`). Its wall tile
carries an AI badge, and the fullscreen player shows detection boxes plus
the All/Faces/Off mode switch only for that camera. Every other camera
renders no boxes and runs no inference, so memory and GPU stay flat no
matter how large the wall grows.

Two MediaPipe models run fully in the browser while the Tracking toggle
is on (persisted as `sentinel:tracking`); no video leaves the machine:

- EfficientDet-Lite2 for people and vehicles (bicycle, car,
  motorcycle, bus, truck): float32 on GPU for maximum accuracy, int8
  first on CPU so tracking stays live on software rendering. Each
  cycle scans the full frame plus left/right half-tiles at full model
  resolution, so small and distant objects are ~2x bigger to the model;
  candidates merge with same-label NMS, cross-label dedup, split
  person/vehicle thresholds, and an extreme-shape veto against poles,
  wires, and sign edges.
- BlazeFace (full range, short range as fallback) for faces, plus a
  second pass that re-scans the top person crops at 2x zoom for small
  faces (up to 5; the count adapts down automatically when detection
  cycles run slow, so boxes keep following motion on weak devices).
  Crop frames reuse one shared canvas to avoid per-cycle allocations.

Model and WASM files are vendored under `public/models/`, so tracking
works offline on the LAN after first load. The whole GPU budget serves
the single feed: the scheduler (`lib/detection-scheduler.ts`) runs it
about 7 times per second on the wall tile and about 10 times per second
in the fullscreen player. GPU runs first with automatic CPU fallback.
Raw detections go through a multi-object tracker
(`lib/multi-tracker.ts`) tuned for minimum delay: confident detections
show on the first frame, weak ones need 2 hits, boxes snap tightly to
each new detection, tiny boxes match by center distance so distant
objects hold IDs, flicker bridges last ~0.4s, tracks leaving the
frame drop immediately, and any track unseen for 1.5s of wall time
expires — so boxes follow motion with no lag and no ghost after exit,
even on slow devices. The overlay additionally clears if no fresh
detection arrives within 2.5s. Boxes are mapped onto the letterboxed
video area, so they sit on the actual objects. Embed tiles are
skipped: the remote page owns its pixels.

## Suspect search

The header Suspects button opens the watchlist. Upload a clear face photo
with a name: the browser (face-api.js, models in `public/models/face-api/`)
extracts a 128-d face descriptor and stores it locally — nothing is
uploaded anywhere. You can also click any face box in the fullscreen
player to enroll that face on the spot. The tracked feed (192.168.1.64)
then re-identifies its face tracks every few seconds; a match draws a
red box
with the suspect's name and raises a sighting alert that opens the camera
on click. Matching is cosine-style Euclidean distance (threshold 0.55).
Distant, tiny, or profile faces will not match reliably — that is a
camera-angle limit, not a bug.

## Number plate scan

The fullscreen player has a car button that runs a one-shot plate scan of
the current frame: an ONNX plate detector (`public/models/plates/`,
ONNX Runtime Web, fully local) finds plate boxes, and Tesseract OCR
(English + Nepali data) reads each crop. Results draw violet boxes with
the read text plus footer chips. It is on-demand only — continuous OCR
would be too slow — and small/dirty plates may read partially.

## Stream behavior

| Codec | Playback path | Notes |
| --- | --- | --- |
| H.264 | WebRTC / WHEP | Best latency; works in Chrome, Edge, Firefox, Safari. |
| HEVC / H.265 | auto-transcoded to H.264 | Plays everywhere; see below. |

The Tiandy NVR exposes HEVC on both sub and main streams. The adapter creates
an on-demand `<camera-id>_h264` transcode path for each one, and the player
uses it automatically, so every camera plays in every browser. Transcoding runs
only while a camera is watched. The zero-CPU alternative is configuring the
Tiandy NVR to output H.264 on the sub-stream.

Hikvision sub-streams are already H.264 and play over WebRTC.

MediaMTX advertises `PUBLIC_HOST` from the adapter. The UI rewrites
`localhost`/`127.0.0.1` in stream URLs to the hostname used to open the UI, so
opening `http://<lan-ip>:3001` also works for WebRTC playback.

## Production build

```powershell
npm run build
npm start
```

Or run the whole stack in Docker:

```powershell
cd E:\baazkonajar
docker compose up -d --build
```

This adds the `vms-web` service on port 3001, with `ADAPTER_URL=http://adapter:3000`.

## Environment

| Variable | Default | Purpose |
| --- | --- | --- |
| `ADAPTER_URL` | `http://127.0.0.1:3000` | Server-side adapter URL. |
| `ADAPTER_API_KEY` | unset | Sent as `X-API-Key` when the adapter requires auth. |

## Notes

- The adapter API key is never exposed to the browser; only the Next.js proxy
  reads it.
- PTZ: cameras with `ptzReady` get a press-and-hold direction pad plus
  zoom in the player (Move button). Others show why PTZ is unavailable.
- The tracked feed (192.168.1.64) also has its own detection mode —
  All, Faces only, or Off — switched from the player footer and
  remembered. The server can set the default per camera (`detection:`
  in `cameras.yaml`).
- HLS sessions in MediaMTX v1.22 use cookies. Safari's native HLS path works on
  localhost; for LAN access over plain HTTP, use WebRTC where possible or put
  MediaMTX behind HTTPS.
