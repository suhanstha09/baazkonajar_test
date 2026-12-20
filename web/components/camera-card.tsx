'use client';

import { Cctv, Maximize2, Move, Play, Radio } from 'lucide-react';
import type { Camera } from '@/lib/types';
import { cn } from '@/lib/cn';
import { CodecBadge, EmbedBadge, StatusDot } from './ui';

export function CameraCard({
  camera,
  index,
  onOpen,
}: {
  camera: Camera;
  index: number;
  onOpen: () => void;
}) {
  const live = camera.status.online === true;
  const idle = camera.status.online === false;
  const readers = camera.status.readers ?? 0;

  return (
    <button
      type="button"
      onClick={onOpen}
      className="group relative overflow-hidden rounded-xl border border-line bg-panel text-left shadow-sm transition duration-200 hover:-translate-y-0.5 hover:border-accent/50 hover:shadow-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/60"
    >
      <div className="relative aspect-video overflow-hidden bg-slate-900">
        <div className="absolute inset-0 bg-[radial-gradient(circle_at_30%_20%,rgba(59,130,246,0.09),transparent_55%),radial-gradient(circle_at_80%_90%,rgba(59,130,246,0.05),transparent_50%)]" />
        <div className="bg-grid absolute inset-0 opacity-50" />
        <div className="absolute inset-0 flex items-center justify-center">
          <Cctv
            className="h-14 w-14 text-white/[0.06] transition duration-300 group-hover:scale-110 group-hover:text-accent/15"
            strokeWidth={1}
          />
        </div>

        <div className="absolute inset-x-0 top-0 flex items-start justify-between gap-2 p-3">
          <span
            className={cn(
              'inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-[10px] font-bold uppercase tracking-widest backdrop-blur',
              live
                ? 'border-flag-red bg-flag-red text-white shadow-sm'
                : 'border-white/10 bg-black/40 text-zinc-400',
            )}
          >
            {live ? (
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-white" />
            ) : (
              <StatusDot state={idle ? 'idle' : 'unknown'} pulse={false} />
            )}
            {live ? 'Live' : idle ? 'Idle' : 'Unknown'}
          </span>

          <div className="flex items-center gap-1.5">
            {camera.ptz ? (
              <span className="inline-flex items-center gap-1 rounded border border-violet-400/25 bg-violet-400/10 px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-wider text-violet-300 backdrop-blur">
                <Move className="h-2.5 w-2.5" />
                PTZ
              </span>
            ) : null}
            {camera.kind === 'embed' ? (
              <EmbedBadge />
            ) : (
              <CodecBadge
                codec={camera.transcoded?.sub ? 'h264' : camera.codecs.sub}
              />
            )}
          </div>
        </div>

        <div className="absolute inset-0 flex items-center justify-center opacity-0 transition duration-200 group-hover:opacity-100">
          <span className="flex h-12 w-12 items-center justify-center rounded-full border border-white/15 bg-black/55 shadow-xl backdrop-blur-md transition group-hover:scale-105">
            <Play className="h-5 w-5 translate-x-0.5 fill-white text-white" />
          </span>
        </div>

        <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/90 via-black/45 to-transparent p-3 pt-12">
          <div className="flex items-end justify-between gap-3">
            <div className="min-w-0">
              <h3 className="truncate text-sm font-semibold text-white">
                {camera.name}
              </h3>
              <p className="mt-0.5 truncate text-[11px] text-zinc-400">
                {camera.group ?? camera.nvrName}
                {readers > 0 ? ` · ${readers} viewer${readers === 1 ? '' : 's'}` : ''}
              </p>
            </div>
            <span className="shrink-0 font-mono text-[10px] text-zinc-500">
              {String(index + 1).padStart(2, '0')}
            </span>
          </div>
        </div>
      </div>

      <div className="flex items-center justify-between gap-2 border-t border-line/70 bg-slate-50 px-3 py-2 text-[11px] text-slate-500">
        <span className="inline-flex min-w-0 items-center gap-1.5">
          <Radio className="h-3 w-3 shrink-0" />
          <span className="truncate">{camera.nvrName}</span>
        </span>
        <span className="inline-flex shrink-0 items-center gap-1.5 text-slate-400 opacity-0 transition group-hover:opacity-100">
          <Maximize2 className="h-3 w-3" />
          Open
        </span>
      </div>
    </button>
  );
}
