export type Codec = 'h264' | 'hevc' | 'unknown';
export type Transport = 'tcp' | 'udp';

export interface NvrConfig {
  name: string;
  host: string;
  port: number;
  usernameEnv: string;
  passwordEnv: string;
  transport: Transport;
}

export type DetectionDefault = 'all' | 'faces' | 'off';

export interface PtzConfig {
  driver: 'onvif';
  /** ONVIF host. Defaults to the NVR host (channel mode). */
  host?: string;
  /** ONVIF HTTP port. Defaults to 80. */
  port?: number;
  /** NVR channel number used to pick the ONVIF profile. */
  channel?: number;
  /** Explicit ONVIF media profile token (skips auto-select). */
  profile?: string;
  usernameEnv?: string;
  passwordEnv?: string;
}

export interface CameraConfig {
  id: string;
  name: string;
  /** NVR id. Required unless `embedUrl` is set. */
  nvr?: string;
  group?: string;
  /** RTSP path on the NVR. Required unless `embedUrl` is set. */
  mainPath?: string;
  subPath?: string;
  /**
   * External live page shown in an iframe. Embed cameras skip the NVR and
   * MediaMTX entirely; the browser loads this URL directly.
   */
  embedUrl?: string;
  codecs?: {
    main?: Codec;
    sub?: Codec;
  };
  /**
   * `true` marks a PTZ-capable camera; an object configures the driver and
   * enables control. Boolean-only entries report `ptzReady: false`.
   */
  ptz?: boolean | PtzConfig;
  /** Default AI detection mode (the browser can override per camera). */
  detection?: DetectionDefault;
  notes?: string;
}

interface ResolvedCameraBase extends CameraConfig {
  codecs: {
    main: Codec;
    sub: Codec;
  };
}

export interface ResolvedNvrCamera extends ResolvedCameraBase {
  kind: 'nvr';
  nvr: string;
  mainPath: string;
  nvrConfig: NvrConfig;
  /** Normalized PTZ driver config, or null when PTZ is not configured. */
  ptzConfig: PtzConfig | null;
  detection: DetectionDefault;
  paths: {
    sub: string;
    main: string;
    /** On-demand HEVC→H.264 transcode of the sub stream (HEVC cameras only). */
    subH264?: string;
    /** On-demand HEVC→H.264 transcode of the main stream (HEVC cameras only). */
    mainH264?: string;
  };
  rtsp: {
    sub: string;
    main: string;
  };
}

export interface ResolvedEmbedCamera extends ResolvedCameraBase {
  kind: 'embed';
  embedUrl: string;
}

export type ResolvedCamera = ResolvedNvrCamera | ResolvedEmbedCamera;

export interface AppConfig {
  nvrs: Record<string, NvrConfig>;
  cameras: CameraConfig[];
}

export interface MediaMtxPathConfig {
  source: string;
  sourceOnDemand?: boolean;
  rtspTransport?: Transport;
  sourceOnDemandStartTimeout?: string;
  sourceOnDemandCloseAfter?: string;
  runOnDemand?: string;
  runOnDemandStartTimeout?: string;
  runOnDemandCloseAfter?: string;
}

export interface MediaMtxPathInfo {
  name: string;
  source?: string;
  sourceOnDemand?: boolean;
  rtspTransport?: string;
  runOnDemand?: string;
  ready?: boolean;
  readers?: number;
  tracks?: string[];
  readyTime?: string;
}

export interface MediaMtxListResponse<T> {
  itemCount: number;
  pageCount: number;
  items: T[];
}
