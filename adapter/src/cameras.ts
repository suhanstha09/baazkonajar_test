import {
  buildStreamUrls,
  getPublicMediaConfig,
  isBrowserPlayable,
  type PublicMediaConfig,
  type PublicStreamUrls,
} from './streams.js';
import type { MediaMtxPathInfo, ResolvedCamera } from './types.js';

export interface CameraDto {
  id: string;
  name: string;
  group?: string;
  kind: 'nvr' | 'embed';
  nvr: string;
  nvrName: string;
  ptz: boolean;
  /** True when PTZ is configured and the control endpoint is live. */
  ptzReady: boolean;
  /** Server default AI detection mode (the browser can override). */
  defaultDetectionMode: 'all' | 'faces' | 'off';
  notes?: string;
  /** Set for embed cameras; the browser loads it in an iframe. */
  embedUrl: string | null;
  codecs: {
    main: string;
    sub: string;
  };
  browserPlayable: {
    main: boolean;
    sub: boolean;
  };
  /** Null for embed cameras, which have no MediaMTX paths. */
  streams: {
    sub: PublicStreamUrls;
    main: PublicStreamUrls;
  } | null;
  transcoded: {
    sub: PublicStreamUrls | null;
    main: PublicStreamUrls | null;
  };
  status: {
    online: boolean | null;
    readers: number | null;
    tracks: string[] | null;
  };
}

export function toCameraDto(
  camera: ResolvedCamera,
  runtimePaths: Map<string, MediaMtxPathInfo> | null,
  media: PublicMediaConfig = getPublicMediaConfig(),
): CameraDto {
  if (camera.kind === 'embed') {
    return {
      id: camera.id,
      name: camera.name,
      group: camera.group,
      kind: 'embed',
      nvr: 'external',
      nvrName: 'External',
      ptz: camera.ptz === true || typeof camera.ptz === 'object',
      ptzReady: false,
      defaultDetectionMode: 'all',
      notes: camera.notes,
      embedUrl: camera.embedUrl,
      codecs: {
        main: camera.codecs.main,
        sub: camera.codecs.sub,
      },
      browserPlayable: {
        main: false,
        sub: false,
      },
      streams: null,
      transcoded: {
        sub: null,
        main: null,
      },
      status: {
        online: null,
        readers: null,
        tracks: null,
      },
    };
  }

  const runtime = runtimePaths?.get(camera.paths.sub) ?? null;

  return {
    id: camera.id,
    name: camera.name,
    group: camera.group,
    kind: 'nvr',
    nvr: camera.nvr,
    nvrName: camera.nvrConfig.name,
    ptz: camera.ptz === true || typeof camera.ptz === 'object',
    ptzReady: camera.ptzConfig !== null,
    defaultDetectionMode: camera.detection,
    notes: camera.notes,
    embedUrl: null,
    codecs: {
      main: camera.codecs.main,
      sub: camera.codecs.sub,
    },
    browserPlayable: {
      main:
        isBrowserPlayable(camera.codecs.main) ||
        camera.paths.mainH264 !== undefined,
      sub:
        isBrowserPlayable(camera.codecs.sub) ||
        camera.paths.subH264 !== undefined,
    },
    streams: {
      sub: buildStreamUrls(media, camera.paths.sub),
      main: buildStreamUrls(media, camera.paths.main),
    },
    transcoded: {
      sub: camera.paths.subH264
        ? buildStreamUrls(media, camera.paths.subH264)
        : null,
      main: camera.paths.mainH264
        ? buildStreamUrls(media, camera.paths.mainH264)
        : null,
    },
    status: {
      online: runtimePaths ? Boolean(runtime?.ready) : null,
      readers: runtime?.readers ?? null,
      tracks: runtime?.tracks ?? null,
    },
  };
}
