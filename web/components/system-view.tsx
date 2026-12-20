'use client';

import {
  Activity,
  Database,
  HardDrive,
  RefreshCw,
  Router,
  Search,
  Server,
  ShieldCheck,
  Users,
  X,
} from 'lucide-react';
import { useMemo, useState } from 'react';
import type {
  Camera,
  HealthResponse,
  MediaMtxPath,
  Nvr,
} from '@/lib/types';
import { api } from '@/lib/api';
import { cn } from '@/lib/cn';
import { formatBytes, formatUptime, relativeTime } from '@/lib/format';
import { StatTile, StatusDot } from './ui';

export function SystemView({
  health,
  nvrs,
  paths,
  cameras,
  onRefresh,
}: {
  health: HealthResponse | null;
  nvrs: Nvr[];
  paths: MediaMtxPath[];
  cameras: Camera[];
  onRefresh: () => Promise<void>;
}) {
  const [filter, setFilter] = useState('');
  const [syncing, setSyncing] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);

  const filteredPaths = useMemo(() => {
    const needle = filter.trim().toLowerCase();
    if (!needle) return paths;

    return paths.filter((path) => path.name.toLowerCase().includes(needle));
  }, [filter, paths]);

  const expectedPaths = cameras.reduce(
    (total, camera) =>
      total +
      (camera.kind === 'embed'
        ? 0
        : 2 +
          (camera.transcoded?.sub ? 1 : 0) +
          (camera.transcoded?.main ? 1 : 0)),
    0,
  );
  const livePaths = paths.filter((path) => path.ready).length;
  const totalReaders = paths.reduce(
    (total, path) => total + (path.readers?.length ?? 0),
    0,
  );
  const activeCameras = cameras.filter(
    (camera) => camera.status.online === true,
  ).length;

  const runSync = async () => {
    setSyncing(true);
    setNotice(null);

    try {
      const result = await api.sync();
      setNotice(
        result.ok
          ? 'MediaMTX paths synced successfully.'
          : (result.lastSyncError ?? 'Sync failed.'),
      );
      await onRefresh();
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Sync failed.');
    } finally {
      setSyncing(false);
    }
  };

  return (
    <div className="animate-fade-up space-y-6">
      <section className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <StatTile
          icon={Server}
          label="NVRs"
          value={nvrs.length}
          hint="RTSP/TCP sources"
          tone="cyan"
        />
        <StatTile
          icon={Database}
          label="Configured paths"
          value={paths.length}
          hint={`${expectedPaths} expected (sub + main + H.264)`}
        />
        <StatTile
          icon={Activity}
          label="Live paths"
          value={livePaths}
          hint={`${activeCameras} cameras active`}
          tone={livePaths > 0 ? 'emerald' : 'default'}
        />
        <StatTile
          icon={Users}
          label="Viewers"
          value={totalReaders}
          hint="Active readers across paths"
          tone={totalReaders > 0 ? 'violet' : 'default'}
        />
      </section>

      <section className="grid gap-4 lg:grid-cols-2">
        {nvrs.map((nvr) => {
          const nvrCameras = cameras.filter((camera) => camera.nvr === nvr.id);
          const active = nvrCameras.filter(
            (camera) => camera.status.online === true,
          ).length;

          return (
            <div
              key={nvr.id}
              className="rounded-xl border border-line bg-panel/70 p-4"
            >
              <div className="flex items-start justify-between gap-3">
                <div className="flex items-center gap-3">
                  <div className="flex h-10 w-10 items-center justify-center rounded-lg border border-line bg-panel-raised">
                    <Router className="h-4 w-4 text-zinc-400" />
                  </div>
                  <div>
                    <h3 className="text-sm font-semibold text-white">
                      {nvr.name}
                    </h3>
                    <p className="font-mono text-[11px] text-zinc-500">
                      {nvr.host}:{nvr.port}
                    </p>
                  </div>
                </div>
                <span className="rounded border border-emerald-400/20 bg-emerald-400/10 px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-emerald-300">
                  {nvr.transport}
                </span>
              </div>

              <div className="mt-4 grid grid-cols-3 gap-2 border-t border-line/70 pt-3 text-xs">
                <div>
                  <p className="text-[10px] uppercase tracking-wider text-zinc-600">
                    Cameras
                  </p>
                  <p className="mt-1 font-semibold text-zinc-200">
                    {nvr.cameras}
                  </p>
                </div>
                <div>
                  <p className="text-[10px] uppercase tracking-wider text-zinc-600">
                    Active
                  </p>
                  <p className="mt-1 font-semibold text-zinc-200">{active}</p>
                </div>
                <div>
                  <p className="text-[10px] uppercase tracking-wider text-zinc-600">
                    Transport
                  </p>
                  <p className="mt-1 font-semibold uppercase text-zinc-200">
                    RTSP
                  </p>
                </div>
              </div>
            </div>
          );
        })}

        <div className="rounded-xl border border-line bg-panel/70 p-4 lg:col-span-2">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-lg border border-line bg-panel-raised">
                <ShieldCheck className="h-4 w-4 text-zinc-400" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-white">
                  MediaMTX control plane
                </h3>
                <p className="font-mono text-[11px] text-zinc-500">
                  {health?.mediamtx.api ?? '—'}
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <span
                className={cn(
                  'inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium',
                  health?.mediamtx.reachable
                    ? 'border-emerald-400/20 bg-emerald-400/10 text-emerald-300'
                    : 'border-rose-400/20 bg-rose-400/10 text-rose-300',
                )}
              >
                <StatusDot
                  state={health?.mediamtx.reachable ? 'live' : 'error'}
                />
                {health?.mediamtx.reachable ? 'Reachable' : 'Unreachable'}
              </span>
              <button
                type="button"
                onClick={() => void runSync()}
                disabled={syncing}
                className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-panel px-2.5 text-[11px] font-medium text-zinc-300 transition hover:border-zinc-700 hover:bg-panel-raised disabled:cursor-wait disabled:opacity-60"
              >
                <RefreshCw
                  className={cn('h-3.5 w-3.5', syncing && 'animate-spin')}
                />
                Sync paths
              </button>
            </div>
          </div>

          <div className="mt-4 grid gap-3 border-t border-line/70 pt-3 text-xs sm:grid-cols-3">
            <div>
              <p className="text-[10px] uppercase tracking-wider text-zinc-600">
                Last sync
              </p>
              <p className="mt-1 text-zinc-200">
                {relativeTime(health?.mediamtx.lastSync)}
              </p>
            </div>
            <div>
              <p className="text-[10px] uppercase tracking-wider text-zinc-600">
                Adapter uptime
              </p>
              <p className="mt-1 text-zinc-200">
                {health ? formatUptime(health.uptimeSeconds) : '—'}
              </p>
            </div>
            <div>
              <p className="text-[10px] uppercase tracking-wider text-zinc-600">
                Health
              </p>
              <p className="mt-1 capitalize text-zinc-200">
                {health?.status ?? 'unknown'}
              </p>
            </div>
          </div>

          {health?.mediamtx.lastSyncError ? (
            <p className="mt-3 rounded-lg border border-rose-400/20 bg-rose-400/5 px-3 py-2 text-[11px] text-rose-300">
              {health.mediamtx.lastSyncError}
            </p>
          ) : null}

          {notice ? (
            <p className="mt-3 rounded-lg border border-line bg-panel-raised px-3 py-2 text-[11px] text-zinc-300">
              {notice}
            </p>
          ) : null}
        </div>
      </section>

      <section className="overflow-hidden rounded-xl border border-line bg-panel/70">
        <div className="flex flex-col gap-3 border-b border-line px-4 py-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-center gap-2">
            <HardDrive className="h-4 w-4 text-zinc-500" />
            <h3 className="text-sm font-semibold text-white">
              MediaMTX paths
            </h3>
            <span className="rounded bg-white/5 px-1.5 py-0.5 font-mono text-[10px] text-zinc-500">
              {filteredPaths.length} / {paths.length}
            </span>
          </div>

          <div className="relative w-full sm:w-64">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-zinc-500" />
            <input
              value={filter}
              onChange={(event) => setFilter(event.target.value)}
              placeholder="Filter paths…"
              className="h-8 w-full rounded-lg border border-line bg-ink-900 pl-8 pr-8 font-mono text-[11px] text-zinc-200 placeholder:text-zinc-600 focus:border-accent/40 focus:outline-none focus:ring-2 focus:ring-accent/10"
            />
            {filter ? (
              <button
                type="button"
                onClick={() => setFilter('')}
                aria-label="Clear filter"
                className="absolute right-2 top-1/2 flex h-4 w-4 -translate-y-1/2 items-center justify-center text-zinc-500 hover:text-zinc-300"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            ) : null}
          </div>
        </div>

        <div className="max-h-[560px] overflow-auto">
          <table className="w-full min-w-[720px] border-collapse text-left text-xs">
            <thead className="sticky top-0 z-10 bg-panel-raised text-[10px] uppercase tracking-wider text-zinc-500">
              <tr>
                <th className="px-4 py-2.5 font-medium">Path</th>
                <th className="px-3 py-2.5 font-medium">State</th>
                <th className="px-3 py-2.5 font-medium">Tracks</th>
                <th className="px-3 py-2.5 text-right font-medium">Readers</th>
                <th className="px-4 py-2.5 text-right font-medium">
                  Received
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line/60">
              {filteredPaths.map((path) => {
                const isH264 = path.name.endsWith('_h264');
                const withoutVariant = isH264
                  ? path.name.slice(0, -'_h264'.length)
                  : path.name;
                const isMain = withoutVariant.endsWith('_main');
                const baseName = isMain
                  ? withoutVariant.slice(0, -'_main'.length)
                  : withoutVariant;

                return (
                  <tr
                    key={path.name}
                    className="transition hover:bg-white/[0.02]"
                  >
                    <td className="px-4 py-2">
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-[11px] text-zinc-300">
                          {baseName}
                        </span>
                        <span
                          className={cn(
                            'rounded px-1 py-0.5 font-mono text-[9px] uppercase tracking-wider',
                            isMain
                              ? 'bg-violet-400/10 text-violet-300'
                              : 'bg-accent/10 text-accent',
                          )}
                        >
                          {isMain ? 'main' : 'sub'}
                        </span>
                        {isH264 ? (
                          <span className="rounded bg-emerald-400/10 px-1 py-0.5 font-mono text-[9px] uppercase tracking-wider text-emerald-300">
                            h264
                          </span>
                        ) : null}
                      </div>
                    </td>
                    <td className="px-3 py-2">
                      <span
                        className={cn(
                          'inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[10px] font-medium',
                          path.ready
                            ? 'border-emerald-400/20 bg-emerald-400/10 text-emerald-300'
                            : 'border-line bg-white/[0.03] text-zinc-500',
                        )}
                      >
                        <StatusDot
                          state={path.ready ? 'live' : 'idle'}
                          pulse={false}
                        />
                        {path.ready ? 'Live' : 'Idle'}
                      </span>
                    </td>
                    <td className="px-3 py-2 font-mono text-[11px] text-zinc-400">
                      {path.tracks?.join(', ') || '—'}
                    </td>
                    <td className="px-3 py-2 text-right font-mono text-[11px] text-zinc-300">
                      {path.readers?.length ?? 0}
                    </td>
                    <td className="px-4 py-2 text-right font-mono text-[11px] text-zinc-400">
                      {formatBytes(path.bytesReceived)}
                    </td>
                  </tr>
                );
              })}

              {filteredPaths.length === 0 ? (
                <tr>
                  <td
                    colSpan={5}
                    className="px-4 py-12 text-center text-xs text-zinc-500"
                  >
                    No paths match this filter.
                  </td>
                </tr>
              ) : null}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
