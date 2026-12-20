import 'dotenv/config';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import YAML from 'yaml';
import { z } from 'zod';
import type {
  AppConfig,
  Codec,
  DetectionDefault,
  NvrConfig,
  ResolvedCamera,
} from './types.js';

const codecSchema = z.enum(['h264', 'hevc', 'unknown']);
const transportSchema = z.enum(['tcp', 'udp']);

const ptzSchema = z.object({
  driver: z.enum(['onvif']).default('onvif'),
  host: z.string().min(1).optional(),
  port: z.number().int().positive().optional(),
  channel: z.number().int().positive().optional(),
  profile: z.string().min(1).optional(),
  usernameEnv: z.string().min(1).optional(),
  passwordEnv: z.string().min(1).optional(),
});

const nvrSchema = z.object({
  name: z.string().min(1),
  host: z.string().min(1),
  port: z.number().int().positive().default(554),
  usernameEnv: z.string().min(1),
  passwordEnv: z.string().min(1),
  transport: transportSchema.default('tcp'),
});

const cameraSchema = z
  .object({
    id: z
      .string()
      .regex(
        /^[a-z0-9_]+$/,
        'camera id must contain only lowercase letters, numbers, and underscores',
      ),
    name: z.string().min(1),
    nvr: z.string().min(1).optional(),
    group: z.string().optional(),
    mainPath: z.string().min(1).optional(),
    subPath: z.string().min(1).optional(),
    embedUrl: z
      .string()
      .min(1)
      .refine((value) => {
        try {
          new URL(value);
          return true;
        } catch {
          return false;
        }
      }, 'embedUrl must be a valid URL')
      .optional(),
    codecs: z
      .object({
        main: codecSchema.optional(),
        sub: codecSchema.optional(),
      })
      .optional(),
    ptz: z.union([z.boolean(), ptzSchema]).optional(),
    detection: z.enum(['all', 'faces', 'off']).optional(),
    notes: z.string().optional(),
  })
  .superRefine((camera, ctx) => {
    if (camera.embedUrl) {
      if (camera.nvr) {
        ctx.addIssue({
          code: 'custom',
          message: 'nvr must be omitted when embedUrl is set',
          path: ['nvr'],
        });
      }
      if (camera.mainPath) {
        ctx.addIssue({
          code: 'custom',
          message: 'mainPath must be omitted when embedUrl is set',
          path: ['mainPath'],
        });
      }
      if (camera.subPath) {
        ctx.addIssue({
          code: 'custom',
          message: 'subPath must be omitted when embedUrl is set',
          path: ['subPath'],
        });
      }
      return;
    }

    if (!camera.nvr) {
      ctx.addIssue({
        code: 'custom',
        message: 'nvr is required unless embedUrl is set',
        path: ['nvr'],
      });
    }
    if (!camera.mainPath) {
      ctx.addIssue({
        code: 'custom',
        message: 'mainPath is required unless embedUrl is set',
        path: ['mainPath'],
      });
    }
  });

const appSchema = z.object({
  nvrs: z.record(z.string(), nvrSchema),
  cameras: z.array(cameraSchema).min(1),
});

function requireEnv(name: string): string {
  const value = process.env[name];
  if (!value) {
    throw new Error(`Missing required environment variable: ${name}`);
  }
  return value;
}

function buildRtspUrl(nvr: NvrConfig, path: string): string {
  const username = encodeURIComponent(requireEnv(nvr.usernameEnv));
  const password = encodeURIComponent(requireEnv(nvr.passwordEnv));
  const normalizedPath = path.startsWith('/') ? path : `/${path}`;
  return `rtsp://${username}:${password}@${nvr.host}:${nvr.port}${normalizedPath}`;
}

export function loadConfig(file = process.env.CONFIG_FILE ?? 'config/cameras.yaml'): AppConfig {
  const configPath = resolve(file);
  const raw = YAML.parse(readFileSync(configPath, 'utf8'));
  const parsed = appSchema.parse(raw) as AppConfig;

  const ids = new Set<string>();
  for (const camera of parsed.cameras) {
    if (ids.has(camera.id)) {
      throw new Error(`Duplicate camera id: ${camera.id}`);
    }
    ids.add(camera.id);

    if (camera.nvr && !parsed.nvrs[camera.nvr]) {
      throw new Error(`Camera ${camera.id} references unknown NVR: ${camera.nvr}`);
    }
  }

  return parsed;
}

export function resolveCameras(config: AppConfig): ResolvedCamera[] {
  return config.cameras.map((camera) => {
    if (camera.embedUrl) {
      return {
        ...camera,
        kind: 'embed' as const,
        embedUrl: camera.embedUrl,
        codecs: {
          main: 'unknown' as Codec,
          sub: 'unknown' as Codec,
        },
      };
    }

    const nvrId = camera.nvr;
    const mainPath = camera.mainPath;
    if (!nvrId || !mainPath) {
      throw new Error(
        `Camera ${camera.id} needs nvr + mainPath, or embedUrl.`,
      );
    }
    const nvrConfig = config.nvrs[nvrId];
    if (!nvrConfig) {
      throw new Error(`Camera ${camera.id} references unknown NVR: ${nvrId}`);
    }
    const subPath = camera.subPath ?? mainPath;
    const mainCodec = (camera.codecs?.main ?? 'unknown') as Codec;
    const subCodec = (camera.codecs?.sub ?? 'unknown') as Codec;

    const stripLeadingSlash = (p: string) => (p.startsWith('/') ? p.slice(1) : p);

    return {
      ...camera,
      kind: 'nvr' as const,
      nvr: nvrId,
      mainPath: mainPath, // keep original for buildRtspUrl which normalizes
      nvrConfig,
      ptzConfig:
        typeof camera.ptz === 'object' && camera.ptz !== null
          ? { ...camera.ptz }
          : null,
      detection: (camera.detection ?? 'all') as DetectionDefault,
      paths: {
        sub: stripLeadingSlash(subPath),
        main: stripLeadingSlash(mainPath),
        ...(subCodec === 'hevc' ? { subH264: `${camera.id}_h264` } : {}),
        ...(mainCodec === 'hevc'
          ? { mainH264: `${camera.id}_main_h264` }
          : {}),
      },
      rtsp: {
        sub: buildRtspUrl(nvrConfig, subPath),
        main: buildRtspUrl(nvrConfig, mainPath),
      },
      codecs: {
        main: mainCodec,
        sub: subCodec,
      },
    };
  });
}
