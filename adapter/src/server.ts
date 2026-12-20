import Fastify from 'fastify';
import cors from '@fastify/cors';
import { registerApiKeyAuth } from './auth.js';
import { toCameraDto } from './cameras.js';
import { loadConfig, resolveCameras } from './config.js';
import { ptzMove, ptzStop, type PtzTarget } from './ptz.js';
import { MediaMtxClient, buildTranscodeCommand } from './mediamtx.js';
import { buildStreamUrls, getPublicMediaConfig } from './streams.js';
import type {
  MediaMtxPathConfig,
  MediaMtxPathInfo,
  Transport,
} from './types.js';

const API_KEY = process.env.ADAPTER_API_KEY;
const MEDIAMTX_API_URL = process.env.MEDIAMTX_API_URL ?? 'http://127.0.0.1:9997';
const MEDIAMTX_API_USER = process.env.MEDIAMTX_API_USER;
const MEDIAMTX_API_PASS = process.env.MEDIAMTX_API_PASS;
const SYNC_INTERVAL_MS = Number(process.env.SYNC_INTERVAL_MS ?? 30_000);
const REFRESH_INTERVAL_MS = Number(process.env.REFRESH_INTERVAL_MS ?? 10_000);

function redactCredentials(source: string | undefined): string | undefined {
  if (!source) {
    return source;
  }

  return source.replace(/^(rtsps?:\/\/)[^@/]+@/i, '$1<redacted>@');
}

function desiredPathConfig(
  source: string,
  transport: Transport,
): MediaMtxPathConfig {
  // MediaMTX on-demand source: try the full RTSP URL format first
  // Some MediaMTX versions expect the full rtsp:// URL as the source
  let path = source
    .replace(/^rtps?:\/\//i, '')        // remove protocol
    .replace(/^.*?@/, '')                // remove auth (user:pass@)
    .replace(/^\/+,/, '')                // remove leading slashes
    .replace(/\/+$/, '')                 // remove trailing slashes
  
  // Try plain path first, fall back to full URL if that fails
  // For now, use the full reconstructed RTSP URL format
  const fullSource = `rtsp://127.0.0.1:8554/${path}`;
  return {
    source: fullSource,
    sourceOnDemand: true,
    rtspTransport: transport,
    sourceOnDemandStartTimeout: '10s',
    sourceOnDemandCloseAfter: '30s',
  };
}

function desiredTranscodeConfig(
  sourcePath: string,
  destPath: string,
): MediaMtxPathConfig {
  return {
    source: 'publisher',
    runOnDemand: buildTranscodeCommand(sourcePath, destPath),
    runOnDemandStartTimeout: '15s',
    runOnDemandCloseAfter: '30s',
  };
}

async function ensurePath(
  client: MediaMtxClient,
  existing: Map<string, MediaMtxPathInfo>,
  name: string,
  desired: MediaMtxPathConfig,
): Promise<void> {
  const current = existing.get(name);

  if (!current) {
    await client.addPath(name, desired);
    existing.set(name, { name, ...desired });
    return;
  }

  if (
    redactCredentials(current.source) !== redactCredentials(desired.source) ||
    current.rtspTransport !== desired.rtspTransport ||
    current.sourceOnDemand !== desired.sourceOnDemand ||
    current.runOnDemand !== desired.runOnDemand
  ) {
    await client.editPath(name, desired);
    existing.set(name, { name, ...desired });
  }
}

export async function buildServer() {
  const config = loadConfig();
  const cameras = resolveCameras(config);
  const media = getPublicMediaConfig();
  const mediamtx = new MediaMtxClient(
    MEDIAMTX_API_URL,
    MEDIAMTX_API_USER,
    MEDIAMTX_API_PASS,
  );

  const app = Fastify({ logger: true });
  await app.register(cors, { origin: true });
  registerApiKeyAuth(app, API_KEY);

  let runtimePaths: Map<string, MediaMtxPathInfo> | null = null;
  let lastSync: string | null = null;
  let lastSyncError: string | null = null;

  async function refreshRuntime(): Promise<void> {
    try {
      const items = await mediamtx.listRuntimePaths();
      runtimePaths = new Map(items.map((item) => [item.name, item]));
    } catch {
      runtimePaths = null;
    }
  }

  async function syncPaths(): Promise<void> {
    try {
      const configPaths = await mediamtx.listConfigPaths();
      const existing = new Map(configPaths.map((item) => [item.name, item]));

      for (const camera of cameras) {
        // Embed cameras have no MediaMTX paths; the browser loads them directly.
        if (camera.kind !== 'nvr') {
          continue;
        }
        await ensurePath(
          mediamtx,
          existing,
          camera.paths.sub,
          desiredPathConfig(camera.paths.sub, camera.nvrConfig.transport),
        );
        await ensurePath(
          mediamtx,
          existing,
          camera.paths.main,
          desiredPathConfig(camera.paths.main, camera.nvrConfig.transport),
        );
        if (camera.paths.subH264) {
          await ensurePath(
            mediamtx,
            existing,
            camera.paths.subH264,
            desiredTranscodeConfig(camera.paths.sub, camera.paths.subH264),
          );
        }
        if (camera.paths.mainH264) {
          await ensurePath(
            mediamtx,
            existing,
            camera.paths.mainH264,
            desiredTranscodeConfig(camera.paths.main, camera.paths.mainH264),
          );
        }
      }

      lastSync = new Date().toISOString();
      lastSyncError = null;
    } catch (error) {
      lastSyncError = error instanceof Error ? error.message : String(error);
      app.log.warn({ err: error }, 'MediaMTX path sync failed');
    }
  }

  // Kick off the first refresh/sync without blocking listen: the control plane
  // must stay responsive (health, camera list) even when MediaMTX is down.
  void refreshRuntime();
  void syncPaths();

  setInterval(() => {
    void refreshRuntime();
  }, REFRESH_INTERVAL_MS).unref();

  setInterval(() => {
    void syncPaths();
  }, SYNC_INTERVAL_MS).unref();

  app.get('/', async () => ({
    name: 'vms-adapter',
    version: '0.1.0',
    cameras: cameras.length,
    endpoints: [
      '/health',
      '/api/cameras',
      '/api/cameras/:id',
      '/api/cameras/:id/streams',
      '/api/nvrs',
      '/api/mediamtx/paths',
      '/api/sync',
    ],
  }));

  app.get('/health', async () => {
    const online = runtimePaths
      ? cameras.filter(
          (camera) =>
            camera.kind === 'nvr' &&
            runtimePaths?.get(camera.paths.sub)?.ready,
        ).length
      : null;

    return {
      status: lastSyncError ? 'degraded' : 'ok',
      uptimeSeconds: Math.round(process.uptime()),
      cameras: {
        total: cameras.length,
        online,
      },
      mediamtx: {
        api: MEDIAMTX_API_URL,
        reachable: runtimePaths !== null,
        lastSync,
        lastSyncError,
      },
    };
  });

  app.get('/api/cameras', async () => {
    await refreshRuntime();
    return {
      count: cameras.length,
      cameras: cameras.map((camera) =>
        toCameraDto(camera, runtimePaths, media),
      ),
    };
  });

  app.get<{ Params: { id: string } }>(
    '/api/cameras/:id',
    async (request, reply) => {
      const camera = cameras.find((item) => item.id === request.params.id);
      if (!camera) {
        return reply.code(404).send({ error: 'Camera not found' });
      }

      await refreshRuntime();
      return toCameraDto(camera, runtimePaths, media);
    },
  );

  app.get<{ Params: { id: string } }>(
    '/api/cameras/:id/streams',
    async (request, reply) => {
      const camera = cameras.find((item) => item.id === request.params.id);
      if (!camera) {
        return reply.code(404).send({ error: 'Camera not found' });
      }

      if (camera.kind === 'embed') {
        return {
          id: camera.id,
          kind: camera.kind,
          embedUrl: camera.embedUrl,
          codecs: camera.codecs,
          browserPlayable: {
            main: false,
            sub: false,
          },
          streams: null,
        };
      }

      return {
        id: camera.id,
        kind: camera.kind,
        embedUrl: null,
        codecs: camera.codecs,
        browserPlayable: {
          main: camera.codecs.main === 'h264',
          sub: camera.codecs.sub === 'h264',
        },
        streams: {
          sub: buildStreamUrls(media, camera.paths.sub),
          main: buildStreamUrls(media, camera.paths.main),
        },
      };
    },
  );

  app.get('/api/nvrs', async () =>
    Object.entries(config.nvrs).map(([id, nvr]) => ({
      id,
      name: nvr.name,
      host: nvr.host,
      port: nvr.port,
      transport: nvr.transport,
      cameras: cameras.filter((camera) => camera.nvr === id).length,
    })),
  );

  app.post('/api/sync', async () => {
    await syncPaths();
    return {
      ok: lastSyncError === null,
      lastSync,
      lastSyncError,
    };
  });

  app.get('/api/mediamtx/paths', async () => mediamtx.listRuntimePaths());

  app.post<{
    Params: { id: string };
    Body: {
      action?: string;
      pan?: number;
      tilt?: number;
      zoom?: number;
    };
  }>('/api/cameras/:id/ptz', async (request, reply) => {
    const camera = cameras.find((item) => item.id === request.params.id);
    if (!camera) {
      return reply.code(404).send({ error: 'Camera not found' });
    }
    if (camera.kind !== 'nvr' || !camera.ptzConfig) {
      return reply.code(501).send({
        error: 'PTZ not configured for this camera',
        hint: 'Add a ptz driver block (onvif host/channel) to the camera entry.',
      });
    }

    const action = request.body?.action ?? 'stop';
    if (action !== 'move' && action !== 'stop') {
      return reply
        .code(400)
        .send({ error: 'Invalid PTZ action: expected "move" or "stop".' });
    }

    const axis = (value: number | undefined): number => {
      if (value === undefined) {
        return 0;
      }
      if (typeof value !== 'number' || !Number.isFinite(value)) {
        throw new Error('PTZ pan/tilt/zoom must be numbers.');
      }
      if (value < -1 || value > 1) {
        throw new Error('PTZ pan/tilt/zoom must be between -1 and 1.');
      }
      return value;
    };

    let pan = 0;
    let tilt = 0;
    let zoom = 0;
    try {
      pan = axis(request.body?.pan);
      tilt = axis(request.body?.tilt);
      zoom = axis(request.body?.zoom);
    } catch (error) {
      return reply
        .code(400)
        .send({ error: error instanceof Error ? error.message : String(error) });
    }

    const username = process.env[camera.ptzConfig.usernameEnv ?? camera.nvrConfig.usernameEnv];
    const password = process.env[camera.ptzConfig.passwordEnv ?? camera.nvrConfig.passwordEnv];
    if (!username || !password) {
      app.log.error(`PTZ credentials missing for camera ${camera.id}`);
      return reply.code(500).send({ error: 'PTZ credentials not configured.' });
    }

    const target: PtzTarget = {
      host: camera.ptzConfig.host ?? camera.nvrConfig.host,
      port: camera.ptzConfig.port ?? 80,
      username,
      password,
      channel: camera.ptzConfig.channel,
      profile: camera.ptzConfig.profile,
    };

    try {
      const result =
        action === 'move'
          ? await ptzMove(target, pan, tilt, zoom)
          : await ptzStop(target);
      return { ok: true, id: camera.id, action, profile: result.profile };
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      app.log.warn(`PTZ ${action} failed for ${camera.id}: ${detail}`);
      return reply.code(502).send({ error: 'PTZ command failed', detail });
    }
  });

  app.get<{ Params: { id: string } }>(
    '/api/cameras/:id/snapshot',
    async (_request, reply) =>
      reply.code(501).send({
        error: 'Snapshot not implemented yet',
        hint: 'Add FFmpeg frame capture or NVR snapshot API support.',
      }),
  );

  return app;
}
