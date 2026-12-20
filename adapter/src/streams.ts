import type { Codec } from './types.js';

export interface PublicStreamUrls {
  webrtc: string;
  whep: string;
  hls: string;
  rtsp: string;
}

export interface PublicMediaConfig {
  host: string;
  rtspPort: number;
  hlsPort: number;
  webrtcPort: number;
  secure: boolean;
}

function port(value: string | undefined, fallback: number): number {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

export function getPublicMediaConfig(): PublicMediaConfig {
  return {
    host: process.env.PUBLIC_HOST ?? 'localhost',
    rtspPort: port(process.env.MEDIAMTX_RTSP_PORT, 8554),
    hlsPort: port(process.env.MEDIAMTX_HLS_PORT, 8888),
    webrtcPort: port(process.env.MEDIAMTX_WEBRTC_PORT, 8889),
    secure: process.env.PUBLIC_MEDIA_SECURE === 'true',
  };
}

export function buildStreamUrls(
  media: PublicMediaConfig,
  path: string,
): PublicStreamUrls {
  const http = media.secure ? 'https' : 'http';

  return {
    webrtc: `${http}://${media.host}:${media.webrtcPort}/${path}`,
    whep: `${http}://${media.host}:${media.webrtcPort}/${path}/whep`,
    hls: `${http}://${media.host}:${media.hlsPort}/${path}/index.m3u8`,
    rtsp: `rtsp://${media.host}:${media.rtspPort}/${path}`,
  };
}

export function isBrowserPlayable(codec: Codec): boolean {
  return codec === 'h264';
}
