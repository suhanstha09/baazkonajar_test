'use client';

import {
  Activity,
  Cctv,
  Grid2X2,
  Grid3X3,
  LayoutGrid,
  Move,
  Pause,
  Phone,
  Play,
  RadioTower,
  RefreshCw,
  ScanEye,
  ScanFace,
  Search,
  ShieldCheck,
  TriangleAlert,
  X,
} from 'lucide-react';
import { useCallback, useEffect, useMemo, useState } from 'react';
import type { Camera } from '@/lib/types';
import { api } from '@/lib/api';
import { cn } from '@/lib/cn';
import { TRACKING_CAMERA_IP } from '@/lib/tracking-config';
import { useSuspects } from '@/lib/face-search';
import { formatTime } from '@/lib/format';
import { CameraCard } from './camera-card';
import { CameraPlayer } from './camera-player';
import { LiveTile } from './live-tile';
import { Clock } from './clock';
import { MatchAlerts } from './match-alerts';
import { SuspectPanel } from './suspect-panel';
import { EmptyState, FilterChip, StatTile } from './ui';

type Density = 2 | 3 | 4;

export function VmsDashboard({
  initialCameras = [],
  preview = false,
}: {
  initialCameras?: Camera[];
  preview?: boolean;
} = {}) {
  const [cameras, setCameras] = useState<Camera[]>(initialCameras);
  const [loading, setLoading] = useState(!preview);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastUpdated, setLastUpdated] = useState<Date | null>(null);

  const [query, setQuery] = useState('');
  const [group, setGroup] = useState('all');
  const [onlyPtz, setOnlyPtz] = useState(false);
  const [density, setDensity] = useState<Density>(3);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [watchlistOpen, setWatchlistOpen] = useState(false);
  const suspects = useSuspects();
  const [wall, setWall] = useState(() => {
    try {
      return window.localStorage.getItem('sentinel:wall') !== '0';
    } catch {
      return true;
    }
  });
  const [tracking, setTracking] = useState(() => {
    try {
      return window.localStorage.getItem('sentinel:tracking') !== '0';
    } catch {
      return true;
    }
  });

  const load = useCallback(
    async (mode: 'initial' | 'manual' | 'auto' = 'auto') => {
      if (preview) {
        setLoading(false);
        setLastUpdated(new Date());
        return;
      }
      if (mode !== 'auto') setRefreshing(true);

      try {
        const result = await api.cameras();
        setCameras(result.cameras);
        setError(null);
        setLastUpdated(new Date());
      } catch (error) {
        setError(
          error instanceof Error ? error.message : String(error),
        );
      } finally {
        setLoading(false);
        setRefreshing(false);
      }
    },
    [preview],
  );

  useEffect(() => {
    void load('initial');
    if (preview) {
      return;
    }
    const interval = window.setInterval(() => void load('auto'), 15_000);
    const onFocus = () => void load('auto');

    window.addEventListener('focus', onFocus);
    return () => {
      window.clearInterval(interval);
      window.removeEventListener('focus', onFocus);
    };
  }, [load, preview]);

  const groups = useMemo(() => {
    const counts = new Map<string, number>();
    for (const camera of cameras) {
      const key = camera.group ?? camera.nvrName;
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }

    return Array.from(counts, ([name, count]) => ({ name, count })).sort(
      (left, right) => left.name.localeCompare(right.name),
    );
  }, [cameras]);

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase();

    return cameras.filter((camera) => {
      if (group !== 'all' && (camera.group ?? camera.nvrName) !== group) {
        return false;
      }
      if (onlyPtz && !camera.ptz) {
        return false;
      }
      if (!needle) {
        return true;
      }

      return [camera.name, camera.id, camera.group, camera.nvrName]
        .filter(Boolean)
        .some((value) => value!.toLowerCase().includes(needle));
    });
  }, [cameras, group, onlyPtz, query]);

  const selected = useMemo(
    () => cameras.find((camera) => camera.id === selectedId) ?? null,
    [cameras, selectedId],
  );

  const navList = useMemo(() => {
    if (filtered.some((camera) => camera.id === selectedId)) {
      return filtered;
    }
    return cameras;
  }, [cameras, filtered, selectedId]);

  const selectedIndex = navList.findIndex(
    (camera) => camera.id === selectedId,
  );
  const previousCamera =
    selectedIndex > 0 ? navList[selectedIndex - 1] : undefined;
  const nextCamera =
    selectedIndex >= 0 && selectedIndex < navList.length - 1
      ? navList[selectedIndex + 1]
      : undefined;

  const onlineCount = cameras.filter(
    (camera) => camera.status.online === true,
  ).length;
  const ptzCount = cameras.filter((camera) => camera.ptz).length;

  const gridClass = cn(
    'grid grid-cols-1 gap-4',
    density === 2 && 'sm:grid-cols-2',
    density === 3 && 'sm:grid-cols-2 xl:grid-cols-3',
    density === 4 && 'sm:grid-cols-2 lg:grid-cols-3 2xl:grid-cols-4',
  );

  return (
    <div className="relative min-h-screen">
      <div
        aria-hidden
        className="pointer-events-none fixed inset-0 -z-10 bg-[radial-gradient(circle_at_15%_0%,rgba(11,92,173,0.05),transparent_42%),radial-gradient(circle_at_85%_8%,rgba(220,20,60,0.03),transparent_40%)]"
      />

      <header className="sticky top-0 z-30 shadow-lg">
        <div className="bg-navy-950 text-white">
          <div className="mx-auto flex max-w-[1600px] items-center justify-between gap-3 px-4 py-1.5 text-[11px] sm:px-6">
            <p className="truncate font-medium tracking-wide text-blue-100/90">
              Government of Nepal · Ministry of Home Affairs
            </p>
            <p className="flex shrink-0 items-center gap-1.5 font-semibold">
              <Phone className="h-3 w-3 text-red-400" />
              <span className="hidden text-blue-100/80 sm:inline">
                Emergency Hotline
              </span>
              <span className="rounded bg-flag-red px-1.5 py-px font-mono text-[11px] font-bold text-white">
                100
              </span>
            </p>
          </div>
        </div>

        <div className="border-b border-navy-800 bg-gradient-to-r from-navy-800 via-flag-blue to-navy-800">
          <div className="mx-auto flex max-w-[1600px] flex-wrap items-center gap-3 px-4 py-3 sm:px-6">
            <div className="flex items-center gap-3">
              <div className="relative flex h-12 w-12 items-center justify-center rounded-xl border border-white/30 bg-white shadow-sm">
                <ShieldCheck className="h-6 w-6 text-flag-blue" />
                <span className="absolute -right-1 -top-1 h-2.5 w-2.5 rounded-full border-2 border-white bg-emerald-500" />
              </div>
              <div>
                <div className="flex flex-wrap items-baseline gap-x-2.5">
                  <h1 className="text-xl font-extrabold tracking-tight text-white sm:text-2xl">
                    नेपाल प्रहरी
                  </h1>
                  <span className="text-xs font-bold uppercase tracking-[0.24em] text-blue-200">
                    Nepal Police
                  </span>
                </div>
                <p className="mt-0.5 hidden text-[11px] font-medium uppercase tracking-[0.2em] text-blue-100/75 sm:block">
                  Centralized CCTV Monitoring System
                </p>
              </div>
            </div>

            <div className="ml-auto flex items-center gap-2">
              <button
                type="button"
                onClick={() => setWatchlistOpen(true)}
                aria-label="Open suspect watchlist"
                title="Suspect watchlist"
                className="relative flex h-8 items-center gap-1.5 rounded-lg border border-white/25 bg-white/10 px-2.5 text-[11px] font-semibold text-white transition hover:bg-white/20"
              >
                <ScanFace className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">Suspects</span>
                {suspects.length > 0 ? (
                  <span className="flex h-4 min-w-4 items-center justify-center rounded-full bg-flag-red px-1 font-mono text-[10px] font-bold text-white">
                    {suspects.length}
                  </span>
                ) : null}
              </button>
              <span
                className={cn(
                  'hidden items-center gap-1.5 rounded-full border px-2.5 py-1.5 text-[10px] font-bold uppercase tracking-widest lg:inline-flex',
                  error
                    ? 'border-amber-300/40 bg-amber-400/15 text-amber-200'
                    : loading
                      ? 'border-white/20 bg-white/10 text-blue-100'
                      : 'border-emerald-300/40 bg-emerald-400/15 text-emerald-200',
                )}
              >
                <span className="relative flex h-2 w-2">
                  {!error && !loading ? (
                    <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-60" />
                  ) : null}
                  <span
                    className={cn(
                      'relative inline-flex h-2 w-2 rounded-full',
                      error
                        ? 'bg-amber-300'
                        : loading
                          ? 'bg-blue-200'
                          : 'bg-emerald-400',
                    )}
                  />
                </span>
                {error
                  ? 'Sync Issue'
                  : loading
                    ? 'Connecting'
                    : 'System Online'}
              </span>
              <Clock />

              <button
                type="button"
                onClick={() => void load('manual')}
                disabled={refreshing}
                aria-label="Refresh data"
                title="Refresh data"
                className="flex h-8 w-8 items-center justify-center rounded-lg border border-white/25 bg-white/10 text-white transition hover:bg-white/20 disabled:cursor-wait disabled:opacity-60"
              >
                <RefreshCw
                  className={cn('h-3.5 w-3.5', refreshing && 'animate-spin')}
                />
              </button>
            </div>
          </div>
        </div>
        <div aria-hidden className="h-[3px] bg-gradient-to-r from-gold/70 via-gold to-gold/70" />
      </header>

      <main className="mx-auto max-w-[1600px] px-4 pb-16 pt-6 sm:px-6">
        {error ? (
          <div className="mb-5 flex items-start gap-3 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3">
            <TriangleAlert className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
            <div className="min-w-0 flex-1">
              <p className="text-xs font-medium text-rose-800">
                Connection problem
              </p>
              <p className="mt-0.5 truncate text-[11px] text-rose-700/80">
                {error}
              </p>
            </div>
            <button
              type="button"
              onClick={() => void load('manual')}
              className="shrink-0 rounded-lg border border-rose-200 bg-rose-100 px-2.5 py-1 text-[11px] font-medium text-rose-800 transition hover:bg-rose-200/60"
            >
              Retry
            </button>
          </div>
        ) : null}

          <div className="animate-fade-up">
            <section className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
              <StatTile
                icon={Cctv}
                label="Total Cameras"
                value={loading ? '—' : cameras.length}
                hint="Registered feeds"
                tone="cyan"
              />
              <StatTile
                icon={Activity}
                label="Live Now"
                value={loading ? '—' : onlineCount}
                hint={`of ${cameras.length} total`}
                tone={onlineCount > 0 ? 'red' : 'default'}
              />
              <StatTile
                icon={ScanEye}
                label="AI Tracking"
                value={tracking ? 'On' : 'Off'}
                hint={
                  tracking
                    ? `People + vehicles · ${TRACKING_CAMERA_IP} only`
                    : 'People, vehicles + faces'
                }
                tone={tracking ? 'emerald' : 'default'}
              />
              <StatTile
                icon={RadioTower}
                label="Coverage Sites"
                value={loading ? '—' : groups.length}
                hint={groups.map((group) => group.name).join(' · ') || '—'}
                tone="violet"
              />
            </section>

            <section className="mt-5 flex flex-col gap-3 rounded-xl border border-line bg-panel p-3 shadow-sm lg:flex-row lg:items-center">
              <div className="relative min-w-0 flex-1">
                <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
                <input
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                  placeholder="Search cameras, groups, NVRs…"
                  className="h-9 w-full rounded-lg border border-line bg-ink-900 pl-9 pr-9 text-sm text-slate-800 placeholder:text-slate-400 focus:border-accent/50 focus:outline-none focus:ring-2 focus:ring-accent/15"
                />
                {query ? (
                  <button
                    type="button"
                    onClick={() => setQuery('')}
                    aria-label="Clear search"
                    className="absolute right-2 top-1/2 flex h-5 w-5 -translate-y-1/2 items-center justify-center rounded text-slate-400 hover:text-slate-600"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                ) : null}
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <FilterChip
                  active={group === 'all' && !onlyPtz}
                  count={cameras.length}
                  onClick={() => {
                    setGroup('all');
                    setOnlyPtz(false);
                  }}
                >
                  All
                </FilterChip>
                {groups.map((item) => (
                  <FilterChip
                    key={item.name}
                    active={group === item.name && !onlyPtz}
                    count={item.count}
                    onClick={() => {
                      setGroup(item.name);
                      setOnlyPtz(false);
                    }}
                  >
                    {item.name}
                  </FilterChip>
                ))}
                <FilterChip
                  active={onlyPtz}
                  count={ptzCount}
                  onClick={() => setOnlyPtz((value) => !value)}
                >
                  <Move className="h-3 w-3" />
                  PTZ
                </FilterChip>
              </div>

              <div className="hidden items-center gap-1 rounded-lg border border-line bg-slate-100 p-1 lg:flex">
                {(
                  [
                    { value: 2, icon: Grid2X2, label: 'Two columns' },
                    { value: 3, icon: Grid3X3, label: 'Three columns' },
                    { value: 4, icon: LayoutGrid, label: 'Four columns' },
                  ] as const
                ).map((option) => (
                  <button
                    key={option.value}
                    type="button"
                    onClick={() => setDensity(option.value)}
                    aria-label={option.label}
                    title={option.label}
                    className={cn(
                      'flex h-7 w-7 items-center justify-center rounded-md transition',
                      density === option.value
                        ? 'bg-accent text-white shadow-sm'
                        : 'text-slate-400 hover:text-slate-600',
                    )}
                  >
                    <option.icon className="h-3.5 w-3.5" />
                  </button>
                ))}
              </div>

              <button
                type="button"
                onClick={() => {
                  const next = !wall;
                  setWall(next);
                  try {
                    window.localStorage.setItem(
                      'sentinel:wall',
                      next ? '1' : '0',
                    );
                  } catch {
                    // Private mode: just don't persist.
                  }
                }}
                aria-pressed={wall}
                title={wall ? 'Pause live wall' : 'Play live wall'}
                className={cn(
                  'inline-flex h-8 items-center gap-1.5 rounded-lg border px-2.5 text-[11px] font-medium transition',
                  wall
                    ? 'border-emerald-300 bg-emerald-50 text-emerald-700'
                    : 'border-line bg-ink-900 text-slate-500 hover:text-slate-700',
                )}
              >
                {wall ? (
                  <Pause className="h-3.5 w-3.5" />
                ) : (
                  <Play className="h-3.5 w-3.5" />
                )}
                Live
              </button>

              <button
                type="button"
                onClick={() => {
                  const next = !tracking;
                  setTracking(next);
                  try {
                    window.localStorage.setItem(
                      'sentinel:tracking',
                      next ? '1' : '0',
                    );
                  } catch {
                    // Private mode: just don't persist.
                  }
                }}
                aria-pressed={tracking}
                title={
                  tracking
                    ? `Hide tracking boxes (${TRACKING_CAMERA_IP} only)`
                    : `Show tracking boxes (${TRACKING_CAMERA_IP} only)`
                }
                className={cn(
                  'inline-flex h-8 items-center gap-1.5 rounded-lg border px-2.5 text-[11px] font-medium transition',
                  tracking
                    ? 'border-accent/30 bg-accent/10 text-accent'
                    : 'border-line bg-ink-900 text-slate-500 hover:text-slate-700',
                )}
              >
                <ScanEye className="h-3.5 w-3.5" />
                Tracking
              </button>
            </section>

            <div className="mb-3 mt-6 flex flex-wrap items-end justify-between gap-3 px-1">
              <div>
                <div className="flex items-center gap-2">
                  <span className="relative flex h-2.5 w-2.5">
                    <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-flag-red opacity-60" />
                    <span className="relative inline-flex h-2.5 w-2.5 rounded-full bg-flag-red" />
                  </span>
                  <h2 className="text-lg font-bold tracking-tight text-slate-900">
                    Live Camera Wall
                  </h2>
                </div>
                <p className="mt-1 text-xs text-slate-500">
                  Showing{' '}
                  <span className="font-semibold text-slate-700">
                    {filtered.length}
                  </span>{' '}
                  of {cameras.length} cameras
                  {wall
                    ? ' · playing visible tiles'
                    : ' · streams start on demand'}
                </p>
              </div>
              <p className="hidden items-center gap-1.5 rounded-full border border-line bg-panel px-3 py-1.5 text-[11px] font-medium text-slate-500 shadow-sm sm:flex">
                <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
                {onlineCount} live · {cameras.length - onlineCount} idle
              </p>
            </div>

            <section className="mt-2">
              {loading ? (
                <div className={gridClass}>
                  {Array.from({ length: 6 }).map((_, index) => (
                    <div
                      key={index}
                      className="overflow-hidden rounded-xl border border-line bg-panel"
                    >
                      <div className="aspect-video animate-pulse bg-slate-200" />
                      <div className="border-t border-line px-3 py-2.5">
                        <div className="h-3 w-1/3 animate-pulse rounded bg-slate-200" />
                      </div>
                    </div>
                  ))}
                </div>
              ) : filtered.length > 0 ? (
                <div className={gridClass}>
                  {filtered.map((camera, index) =>
                    wall ? (
                      <LiveTile
                        key={camera.id}
                        camera={camera}
                        index={index}
                        playing={selectedId === null}
                        startDelayMs={Math.min(index, 14) * 150}
                        tracking={tracking}
                        onOpen={() => setSelectedId(camera.id)}
                      />
                    ) : (
                      <CameraCard
                        key={camera.id}
                        camera={camera}
                        index={index}
                        onOpen={() => setSelectedId(camera.id)}
                      />
                    ),
                  )}
                </div>
              ) : (
                <EmptyState
                  icon={Search}
                  title="No cameras match"
                  description="Try a different search term or clear the group and PTZ filters."
                  action={
                    <button
                      type="button"
                      onClick={() => {
                        setQuery('');
                        setGroup('all');
                        setOnlyPtz(false);
                      }}
                      className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-panel px-3 text-[11px] font-medium text-slate-700 transition hover:border-slate-400 hover:bg-slate-50"
                    >
                      <X className="h-3.5 w-3.5" />
                      Clear filters
                    </button>
                  }
                />
              )}
            </section>
          </div>
      </main>

      <footer className="bg-navy-950 text-white">
        <div className="mx-auto grid max-w-[1600px] gap-6 px-4 py-8 sm:grid-cols-3 sm:px-6">
          <div>
            <div className="flex items-center gap-2.5">
              <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-white">
                <ShieldCheck className="h-5 w-5 text-flag-blue" />
              </div>
              <div>
                <p className="text-sm font-bold leading-tight">नेपाल प्रहरी</p>
                <p className="text-[10px] font-semibold uppercase tracking-[0.2em] text-blue-200">
                  Nepal Police
                </p>
              </div>
            </div>
            <p className="mt-3 max-w-xs text-[11px] leading-relaxed text-blue-100/70">
              Centralized CCTV Monitoring System for live city surveillance,
              incident response, and public safety.
            </p>
          </div>
          <div>
            <p className="text-[10px] font-bold uppercase tracking-[0.2em] text-blue-200/80">
              Headquarters
            </p>
            <p className="mt-2 text-[12px] leading-relaxed text-blue-100/85">
              Police Headquarters, Naxal
              <br />
              Kathmandu, Nepal
            </p>
            <p className="mt-2 flex items-center gap-1.5 text-[12px] font-semibold">
              <Phone className="h-3.5 w-3.5 text-red-400" />
              Emergency Hotline
              <span className="rounded bg-flag-red px-1.5 py-px font-mono text-[11px] font-bold text-white">
                100
              </span>
            </p>
          </div>
          <div>
            <p className="text-[10px] font-bold uppercase tracking-[0.2em] text-blue-200/80">
              System Status
            </p>
            <p className="mt-2 flex items-center gap-1.5 text-[12px] text-blue-100/85">
              <span
                className={cn(
                  'h-2 w-2 rounded-full',
                  error ? 'bg-amber-400' : 'bg-emerald-400',
                )}
              />
              {error ? 'Sync issue — retrying' : 'All systems normal'}
            </p>
            <p className="mt-1.5 font-mono text-[11px] text-blue-100/60">
              {cameras.length} cameras · Updated {formatTime(lastUpdated)}
            </p>
          </div>
        </div>
        <div className="border-t border-white/10">
          <div className="mx-auto flex max-w-[1600px] flex-col gap-1 px-4 py-3 text-[11px] text-blue-100/60 sm:flex-row sm:items-center sm:justify-between sm:px-6">
            <p>© {new Date().getFullYear()} Nepal Police. All rights reserved.</p>
            <p>For authorized use only</p>
          </div>
        </div>
      </footer>

      <MatchAlerts onOpen={(cameraId) => setSelectedId(cameraId)} />

      {watchlistOpen ? (
        <SuspectPanel onClose={() => setWatchlistOpen(false)} />
      ) : null}

      {selected ? (
        <CameraPlayer
          camera={selected}
          tracking={tracking}
          position={{
            index: Math.max(selectedIndex, 0),
            total: navList.length,
          }}
          onClose={() => setSelectedId(null)}
          onPrev={
            previousCamera
              ? () => setSelectedId(previousCamera.id)
              : undefined
          }
          onNext={
            nextCamera ? () => setSelectedId(nextCamera.id) : undefined
          }
        />
      ) : null}
    </div>
  );
}
