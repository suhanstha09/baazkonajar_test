import type { DetectionMode } from './detection-modes';

export type Codec = 'h264' | 'hevc' | 'unknown';

export type CameraKind = 'nvr' | 'embed';

export interface StreamUrls {
  webrtc: string;
  whep: string;
  hls: string;
  rtsp: string;
}

export interface CameraStatus {
  online: boolean | null;
  readers: number | null;
  tracks: string[] | null;
}

export interface Camera {
  id: string;
  name: string;
  group?: string;
  kind: CameraKind;
  nvr: string;
  nvrName: string;
  ptz: boolean;
  ptzReady: boolean;
  defaultDetectionMode: DetectionMode;
  notes?: string;
  /** Set for embed cameras; rendered in an iframe. */
  embedUrl: string | null;
  codecs: {
    main: Codec;
    sub: Codec;
  };
  browserPlayable: {
    main: boolean;
    sub: boolean;
  };
  /** Null for embed cameras, which have no MediaMTX paths. */
  streams: {
    sub: StreamUrls;
    main: StreamUrls;
  } | null;
  transcoded: {
    sub: StreamUrls | null;
    main: StreamUrls | null;
  };
  status: CameraStatus;
}

export interface CamerasResponse {
  count: number;
  cameras: Camera[];
}

export interface HealthResponse {
  status: 'ok' | 'degraded' | string;
  uptimeSeconds: number;
  cameras: {
    total: number;
    online: number | null;
  };
  mediamtx: {
    api: string;
    reachable: boolean;
    lastSync: string | null;
    lastSyncError: string | null;
  };
}

export interface Nvr {
  id: string;
  name: string;
  host: string;
  port: number;
  transport: 'tcp' | 'udp';
  cameras: number;
}

export interface MediaMtxReader {
  type: string;
  id: string;
}

export interface MediaMtxPath {
  name: string;
  ready?: boolean;
  readers?: MediaMtxReader[];
  tracks?: string[];
  bytesReceived?: number;
  source?: string;
}

export interface SyncResponse {
  ok: boolean;
  lastSync: string | null;
  lastSyncError: string | null;
}

export interface PtzResponse {
  ok: boolean;
  id: string;
  action: 'move' | 'stop';
  profile: string;
}
