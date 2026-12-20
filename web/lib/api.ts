import type {
  CamerasResponse,
  HealthResponse,
  MediaMtxPath,
  Nvr,
  PtzResponse,
  SyncResponse,
} from './types';

const BASE = '/backend';

async function get<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`${BASE}${path}`, {
    cache: 'no-store',
    signal,
  });

  if (!response.ok) {
    const detail = await response.text().catch(() => '');
    throw new Error(detail || `${response.status} ${response.statusText}`);
  }

  return (await response.json()) as T;
}

export const api = {
  health: (signal?: AbortSignal) => get<HealthResponse>('/health', signal),
  cameras: (signal?: AbortSignal) =>
    get<CamerasResponse>('/api/cameras', signal),
  nvrs: (signal?: AbortSignal) => get<Nvr[]>('/api/nvrs', signal),
  paths: (signal?: AbortSignal) =>
    get<MediaMtxPath[]>('/api/mediamtx/paths', signal),
  sync: async (): Promise<SyncResponse> => {
    const response = await fetch(`${BASE}/api/sync`, {
      method: 'POST',
      cache: 'no-store',
    });

    if (!response.ok) {
      const detail = await response.text().catch(() => '');
      throw new Error(detail || `${response.status} ${response.statusText}`);
    }

    return (await response.json()) as SyncResponse;
  },
  ptz: async (
    id: string,
    command: { action: 'move' | 'stop'; pan?: number; tilt?: number; zoom?: number },
  ): Promise<PtzResponse> => {
    const response = await fetch(`${BASE}/api/cameras/${id}/ptz`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(command),
      cache: 'no-store',
    });

    if (!response.ok) {
      const detail = await response.text().catch(() => '');
      throw new Error(detail || `${response.status} ${response.statusText}`);
    }

    return (await response.json()) as PtzResponse;
  },
};
