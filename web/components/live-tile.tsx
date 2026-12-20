'use client';

import type Hls from 'hls.js';
import {
  Cctv,
  Loader2,
  Play,
  RefreshCw,
  TriangleAlert,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { Camera } from '@/lib/types';
import { cn } from '@/lib/cn';
import { useDetectionMode } from '@/lib/detection-modes';
import { isTrackingCamera } from '@/lib/tracking-config';
import { canPlayHevc, canPlayNativeHls, resolveMediaUrl } from '@/lib/stream';
import { TrackingOverlay } from './tracking-overlay';
import { CodecBadge, EmbedBadge, StatusDot } from './ui';

type TilePhase = 'idle' | 'loading' | 'live' | 'unsupported' | 'error';

function describePlayError(error: unknown): string {
  if (error instanceof DOMException && error.name === 'NotAllowedError') {
    return 'Autoplay was blocked. Press retry to start playback.';
  }
  if (error instanceof Error && error.message) {
    return `Playback failed: ${error.message}`;
  }
  return 'Playback failed for an unknown reason.';
}

export function LiveTile({
  camera,
  index,
  playing,
  startDelayMs,
  tracking,
  onOpen,
}: {
  camera: Camera;
  index: number;
  playing: boolean;
  startDelayMs: number;
  tracking: boolean;
  onOpen: () => void;
}) {
  const [visible, setVisible] = useState(false);
  const [tabVisible, setTabVisible] = useState(true);
  const [active, setActive] = useState(false);
  const [phase, setPhase] = useState<TilePhase>('idle');
  const [errorDetail, setErrorDetail] = useState('');
  const [attempt, setAttempt] = useState(0);

  const wrapRef = useRef<HTMLDivElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const [detectionMode] = useDetectionMode(
    camera.id,
    camera.defaultDetectionMode,
  );
  const activeTimer = useRef<number | undefined>(undefined);

  const isEmbed = camera.kind === 'embed';
  const variant = camera.transcoded?.sub ?? null;
  const nvrStreams = camera.streams;
  const url = nvrStreams
    ? (variant ? variant.hls : nvrStreams.sub.hls)
    : '';
  const playbackCodec = variant ? 'h264' : camera.codecs.sub;
  const effectiveCodec = variant ? 'h264' : camera.codecs.sub;

  const shouldPlay = playing && active && tabVisible;

  useEffect(() => {
    const node = wrapRef.current;
    if (!node) return;
    if (typeof IntersectionObserver === 'undefined') {
      setVisible(true);
      return;
    }
    const observer = new IntersectionObserver(
      (entries) => setVisible(entries.some((entry) => entry.isIntersecting)),
      { threshold: 0.15, rootMargin: '120px' },
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  // Grace period: keep playing briefly after scrolling out of view so quick
  // scroll-backs resume instantly instead of remounting the player.
  useEffect(() => {
    if (visible) {
      window.clearTimeout(activeTimer.current);
      setActive(true);
      return;
    }
    window.clearTimeout(activeTimer.current);
    activeTimer.current = window.setTimeout(() => {
      setActive(false);
    }, 10_000);
    return () => window.clearTimeout(activeTimer.current);
  }, [visible]);

  useEffect(() => () => window.clearTimeout(activeTimer.current), []);

  useEffect(() => {
    const onChange = () =>
      setTabVisible(document.visibilityState === 'visible');
    document.addEventListener('visibilitychange', onChange);
    return () => document.removeEventListener('visibilitychange', onChange);
  }, []);

  // Embed tiles have no <video>; drop back to idle when unloaded so the
  // pill never reports a stale state over the placeholder.
  useEffect(() => {
    if (isEmbed && !shouldPlay) {
      setPhase('idle');
    }
  }, [isEmbed, shouldPlay]);

  useEffect(() => {
    const video = videoRef.current;
    if (isEmbed || !video || !shouldPlay) {
      return;
    }

    let disposed = false;
    let hls: Hls | null = null;
    let timer: number | undefined;
    let hlsFailed = false;

    setPhase('loading');
    setErrorDetail('');
    video.muted = true;

    const onPlaying = () => {
      if (!disposed) setPhase('live');
    };
    const onError = () => {
      if (!disposed) {
        setPhase('error');
        setErrorDetail('The stream stopped.');
      }
    };
    video.addEventListener('playing', onPlaying);
    video.addEventListener('error', onError);

    const fail = (detail: string) => {
      if (disposed || hlsFailed) return;
      hlsFailed = true;
      setPhase('error');
      setErrorDetail(detail);
      hls?.destroy();
      hls = null;
    };

    const playWithRetry = (retried: boolean) => {
      void video.play().catch((playError: unknown) => {
        if (disposed || hlsFailed) return;
        if (
          playError instanceof DOMException &&
          playError.name === 'AbortError' &&
          !retried
        ) {
          window.setTimeout(() => {
            if (!disposed && !hlsFailed) playWithRetry(true);
          }, 600);
          return;
        }
        fail(describePlayError(playError));
      });
    };

    const start = async () => {
      if (disposed) return;

      if (
        playbackCodec === 'hevc' &&
        !canPlayNativeHls(video) &&
        !canPlayHevc()
      ) {
        setPhase('unsupported');
        setErrorDetail(
          'This browser cannot decode H.265/HEVC. Safari supports it natively; Chrome and Edge need OS-level HEVC support.',
        );
        return;
      }

      const mediaUrl = resolveMediaUrl(url);
      video.srcObject = null;

      if (canPlayNativeHls(video)) {
        video.src = mediaUrl;
        video.load();
        playWithRetry(false);
        return;
      }

      const HlsModule = (await import('hls.js')).default;
      if (disposed) return;

      if (!HlsModule.isSupported()) {
        setPhase('unsupported');
        setErrorDetail('HLS playback is not supported in this browser.');
        return;
      }

      hls = new HlsModule({
        lowLatencyMode: true,
        backBufferLength: 30,
        maxBufferLength: 12,
        manifestLoadingMaxRetry: 6,
        manifestLoadingRetryDelay: 1000,
        levelLoadingMaxRetry: 6,
        levelLoadingRetryDelay: 1000,
        fragLoadingMaxRetry: 6,
        fragLoadingRetryDelay: 1000,
      });
      hls.loadSource(mediaUrl);
      hls.attachMedia(video);
      hls.on(HlsModule.Events.MANIFEST_PARSED, () => {
        playWithRetry(false);
      });
      hls.on(HlsModule.Events.ERROR, (_event, data) => {
        if (!data.fatal || disposed) return;
        fail(`HLS error: ${data.details}`);
      });
    };

    timer = window.setTimeout(() => void start(), startDelayMs);

    return () => {
      disposed = true;
      window.clearTimeout(timer);
      video.removeEventListener('playing', onPlaying);
      video.removeEventListener('error', onError);
      hls?.destroy();
      hls = null;
      video.srcObject = null;
      video.removeAttribute('src');
      video.load();
      setPhase('idle');
    };
  }, [shouldPlay, attempt, camera.id, playbackCodec, url, startDelayMs]);

  const live = phase === 'live';
  const readers = camera.status.readers ?? 0;
  const embedLoading =
    isEmbed && shouldPlay && phase !== 'live' && phase !== 'error';

  return (
    <div
      ref={wrapRef}
      className="group relative overflow-hidden rounded-xl border border-line bg-panel text-left shadow-sm transition duration-200 hover:-translate-y-0.5 hover:border-accent/50 hover:shadow-md"
    >
      <div className="relative aspect-video overflow-hidden bg-black">
        <div className="absolute inset-0 bg-[radial-gradient(circle_at_30%_20%,rgba(59,130,246,0.09),transparent_55%),radial-gradient(circle_at_80%_90%,rgba(59,130,246,0.05),transparent_50%)]" />
        <div className="bg-grid absolute inset-0 opacity-50" />
        {!live ? (
          <div className="absolute inset-0 flex items-center justify-center">
            <Cctv
              className="h-14 w-14 text-white/[0.06] transition duration-300 group-hover:scale-110 group-hover:text-accent/15"
              strokeWidth={1}
            />
          </div>
        ) : null}
        {!isEmbed && phase !== 'error' && phase !== 'unsupported' ? (
          <video
            ref={videoRef}
            className="absolute inset-0 h-full w-full object-contain"
            playsInline
            autoPlay
            muted
          />
        ) : null}
        {isEmbed && shouldPlay && camera.embedUrl && phase !== 'error' ? (
          <iframe
            key={attempt}
            src={camera.embedUrl}
            title={`${camera.name} live page`}
            className="absolute inset-0 h-full w-full border-0 bg-black"
            loading="lazy"
            allow="autoplay; fullscreen; camera; microphone"
            onLoad={() => setPhase('live')}
            onError={() => {
              setPhase('error');
              setErrorDetail('The embedded page failed to load.');
            }}
          />
        ) : null}
        {tracking &&
        !isEmbed &&
        live &&
        detectionMode !== 'off' &&
        isTrackingCamera(camera.id) ? (
          <TrackingOverlay
            cameraId={camera.id}
            cameraName={camera.name}
            cameraDefault={camera.defaultDetectionMode}
            videoRef={videoRef}
          />
        ) : null}

        <div className="pointer-events-none absolute inset-x-0 top-0 flex items-start justify-between gap-2 p-3">
          <span
            className={cn(
              'inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-[10px] font-bold uppercase tracking-widest backdrop-blur',
              live
                ? 'border-flag-red bg-flag-red text-white shadow-sm'
                : phase === 'error'
                  ? 'border-rose-400/20 bg-rose-400/10 text-rose-300'
                  : 'border-white/10 bg-black/40 text-zinc-400',
            )}
          >
            {live ? (
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-white" />
            ) : (
              <StatusDot
                state={phase === 'error' ? 'error' : 'unknown'}
                pulse={false}
              />
            )}
            {live
              ? 'Live'
              : phase === 'loading' || embedLoading
                ? 'Loading'
                : phase === 'error'
                  ? 'Error'
                  : phase === 'unsupported'
                    ? 'HEVC'
                    : 'Idle'}
          </span>

          <span className="flex items-center gap-1.5">
            {tracking && isTrackingCamera(camera.id) ? (
              <span className="inline-flex items-center gap-1 rounded-md border border-emerald-300/50 bg-emerald-400/90 px-1.5 py-1 text-[10px] font-bold uppercase tracking-widest text-emerald-950 backdrop-blur">
                AI
              </span>
            ) : null}
            {isEmbed ? (
              <EmbedBadge />
            ) : (
              <CodecBadge codec={effectiveCodec} />
            )}
          </span>
        </div>

        {phase === 'loading' || embedLoading ? (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
            <Loader2 className="h-6 w-6 animate-spin text-blue-400" />
          </div>
        ) : null}

        {phase === 'error' ? (
          <div className="absolute inset-0 z-20 flex flex-col items-center justify-center gap-2 bg-black/55 p-3 text-center">
            <TriangleAlert className="h-5 w-5 text-rose-300" />
            <p className="max-w-full truncate text-[11px] text-zinc-300">
              {errorDetail || 'Stream unavailable.'}
            </p>
            <button
              type="button"
              onClick={(event) => {
                event.stopPropagation();
                if (isEmbed) {
                  setPhase('idle');
                }
                setAttempt((value) => value + 1);
              }}
              aria-label={`Retry ${camera.name}`}
              className="inline-flex h-7 items-center gap-1.5 rounded-lg border border-white/15 bg-white/10 px-2.5 text-[11px] font-medium text-white transition hover:bg-white/20"
            >
              <RefreshCw className="h-3 w-3" />
              Retry
            </button>
          </div>
        ) : null}

        {phase === 'unsupported' ? (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-1.5 bg-black/55 p-3 text-center">
            <TriangleAlert className="h-5 w-5 text-amber-300" />
            <p className="text-[11px] text-zinc-300">
              HEVC not decodable here
            </p>
          </div>
        ) : null}

        <div className="pointer-events-none absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/90 via-black/45 to-transparent p-3 pt-12">
          <div className="flex items-end justify-between gap-3">
            <div className="min-w-0">
              <h3 className="truncate text-sm font-semibold text-white">
                {camera.name}
              </h3>
              <p className="mt-0.5 truncate text-[11px] text-zinc-400">
                {camera.group ?? camera.nvrName}
                {readers > 0
                  ? ` · ${readers} viewer${readers === 1 ? '' : 's'}`
                  : ''}
              </p>
            </div>
            <span className="shrink-0 font-mono text-[10px] text-zinc-500">
              {String(index + 1).padStart(2, '0')}
            </span>
          </div>
        </div>

        <button
          type="button"
          onClick={onOpen}
          aria-label={`Open ${camera.name}`}
          className="absolute inset-0 z-10 flex items-center justify-center opacity-0 transition duration-200 group-hover:opacity-100 focus-visible:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-accent/60"
        >
          <span className="flex h-12 w-12 items-center justify-center rounded-full border border-white/15 bg-black/55 shadow-xl backdrop-blur-md transition group-hover:scale-105">
            <Play className="h-5 w-5 translate-x-0.5 fill-white text-white" />
          </span>
        </button>
      </div>

      <div className="flex items-center justify-between gap-2 border-t border-line/70 bg-slate-50 px-3 py-2 text-[11px] text-slate-500">
        <span className="inline-flex min-w-0 items-center gap-1.5">
          <span
            className={cn(
              'h-1.5 w-1.5 shrink-0 rounded-full',
              live ? 'bg-emerald-500' : 'bg-slate-300',
            )}
          />
          <span className="truncate">{camera.nvrName}</span>
        </span>
        <span className="shrink-0 font-mono text-[10px] text-slate-400">
          {isEmbed
            ? 'EMBED'
            : `SUB · MUTED${
                tracking && isTrackingCamera(camera.id)
                  ? detectionMode === 'faces'
                    ? ' · FACES'
                    : detectionMode === 'off'
                      ? ' · AI OFF'
                      : ' · AI'
                  : ''
              }`}
        </span>
      </div>
    </div>
  );
}