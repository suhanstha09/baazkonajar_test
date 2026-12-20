'use client';

import { useEffect, useMemo, useRef, useState, type RefObject } from 'react';
import type { DetectorStatus } from '@/lib/detection';
import { useDetectionMode, type DetectionMode } from '@/lib/detection-modes';
import {
  cropFaceCanvas,
  describeFaceCanvas,
  matchDescriptor,
  reportMatch,
  useSuspects,
  type SuspectMatch,
} from '@/lib/face-search';
import { detectionScheduler } from '@/lib/detection-scheduler';
import { cn } from '@/lib/cn';
import { MultiTracker, type TrackedObject } from '@/lib/multi-tracker';
import { isTrackingCamera } from '@/lib/tracking-config';
import type { TrackKind } from '@/lib/tracking';

const STYLES: Record<TrackKind, { box: string; chip: string }> = {
  person: {
    box: 'border-emerald-400/80',
    chip: 'bg-emerald-400/90 text-emerald-950',
  },
  face: {
    box: 'border-cyan-300/80',
    chip: 'bg-cyan-300/90 text-cyan-950',
  },
  vehicle: {
    box: 'border-amber-300/80',
    chip: 'bg-amber-300/90 text-amber-950',
  },
  other: {
    box: 'border-zinc-300/70',
    chip: 'bg-zinc-300/90 text-zinc-950',
  },
};

/**
 * Boxes clear when no fresh detection arrives within this long. On a
 * healthy device updates land many times per second; on a stalled or
 * very slow one this stops boxes from freezing over a scene they no
 * longer describe.
 */
const STALE_AFTER_MS = 2500;

export function TrackingOverlay({
  cameraId,
  cameraName,
  cameraDefault,
  videoRef,
  fast = false,
  onEnrollFace,
}: {
  cameraId: string;
  cameraName: string;
  cameraDefault: DetectionMode;
  videoRef: RefObject<HTMLVideoElement | null>;
  /** Fast lane: fullscreen updates several times per second. */
  fast?: boolean;
  /** When set, face boxes become clickable to enroll that face. */
  onEnrollFace?: (track: TrackedObject) => void;
}) {
  const [tracks, setTracks] = useState<TrackedObject[]>([]);
  const [stale, setStale] = useState(false);
  const lastUpdate = useRef(0);
  const [status, setStatus] = useState<DetectorStatus>('loading');
  const [frame, setFrame] = useState({ w: 0, h: 0 });
  const [videoSize, setVideoSize] = useState({ w: 0, h: 0 });
  const [matches, setMatches] = useState<Map<number, SuspectMatch>>(new Map());
  const rootRef = useRef<HTMLDivElement>(null);
  const lastCheck = useRef(new Map<number, number>());
  const tracker = useMemo(() => new MultiTracker(), [cameraId]);
  const [mode] = useDetectionMode(cameraId, cameraDefault);
  const suspects = useSuspects();
  const enabled = isTrackingCamera(cameraId);

  useEffect(() => {
    if (!enabled) {
      return;
    }
    tracker.reset();
    setTracks([]);
    detectionScheduler.register({
      id: cameraId,
      priority: fast,
      getVideo: () => videoRef.current,
      onTracks: (next) => {
        const filtered =
          mode === 'faces'
            ? next.filter((track) => track.kind === 'face')
            : next;
        lastUpdate.current = performance.now();
        setStale(false);
        setTracks(tracker.update(filtered));
        const video = videoRef.current;
        if (video) {
          setVideoSize({ w: video.videoWidth, h: video.videoHeight });
        }
      },
      onStatus: setStatus,
    });

    return () => detectionScheduler.unregister(cameraId);
  }, [cameraId, videoRef, tracker, mode, fast, enabled]);

  // Staleness watchdog: if detection stalls, clear the boxes instead
  // of leaving them frozen over a scene they no longer describe.
  useEffect(() => {
    if (!enabled) {
      return;
    }
    lastUpdate.current = performance.now();
    const timer = window.setInterval(() => {
      if (performance.now() - lastUpdate.current > STALE_AFTER_MS) {
        setStale(true);
        setTracks((prev) => (prev.length > 0 ? [] : prev));
      }
    }, 500);
    return () => window.clearInterval(timer);
  }, [enabled]);

  useEffect(() => {
    const node = rootRef.current;
    if (!node) {
      return;
    }
    const update = () =>
      setFrame({ w: node.clientWidth, h: node.clientHeight });
    update();

    const observer = new ResizeObserver(update);
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  // Suspect matching: re-identify face tracks every few seconds.
  useEffect(() => {
    setMatches((prev) => {
      if (suspects.length === 0 && prev.size === 0) {
        return prev;
      }
      const next = new Map(prev);
      let changed = suspects.length === 0 && prev.size > 0;
      if (suspects.length === 0) {
        next.clear();
      } else {
        for (const id of next.keys()) {
          if (!tracks.some((track) => track.trackId === id)) {
            next.delete(id);
            changed = true;
          }
        }
      }
      return changed ? next : prev;
    });

    const video = videoRef.current;
    if (suspects.length === 0 || !video) {
      return;
    }

    let cancelled = false;
    const now = performance.now();
    const due = tracks.filter(
      (track) =>
        track.kind === 'face' &&
        !track.lost &&
        now - (lastCheck.current.get(track.trackId) ?? 0) > 6000,
    );
    if (due.length === 0) {
      return;
    }

    void (async () => {
      for (const track of due) {
        if (cancelled) {
          return;
        }
        lastCheck.current.set(track.trackId, performance.now());
        try {
          const crop = cropFaceCanvas(video, track);
          if (!crop) {
            continue;
          }
          const descriptor = await describeFaceCanvas(crop);
          if (!descriptor || cancelled) {
            continue;
          }
          const match = matchDescriptor(descriptor, suspects);
          if (cancelled) {
            return;
          }
          if (match) {
            setMatches((prev) => new Map(prev).set(track.trackId, match));
            reportMatch(cameraId, cameraName, match);
          } else {
            setMatches((prev) => {
              if (!prev.has(track.trackId)) {
                return prev;
              }
              const next = new Map(prev);
              next.delete(track.trackId);
              return next;
            });
          }
        } catch {
          // Models loading or frame unreadable: retry next cycle.
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [tracks, suspects, cameraId, cameraName, videoRef]);

  // The video is object-contain, so map frame-normalized boxes onto the
  // letterboxed area instead of the full container.
  const scale =
    videoSize.w > 0 && frame.w > 0
      ? Math.min(frame.w / videoSize.w, frame.h / videoSize.h)
      : 0;
  const drawnWidth = videoSize.w * scale;
  const drawnHeight = videoSize.h * scale;
  const offsetX = (frame.w - drawnWidth) / 2;
  const offsetY = (frame.h - drawnHeight) / 2;

  // Single-feed tracking: only 192.168.1.64 draws boxes or runs the
  // detector. Other cameras render nothing and register nothing.
  if (!enabled) {
    return null;
  }

  return (
    <div
      ref={rootRef}
      aria-hidden
      className="pointer-events-none absolute inset-0 overflow-hidden"
    >
      {scale > 0 &&
        tracks.map((track) => {
          const style = STYLES[track.kind];
          const match = matches.get(track.trackId);
          const enrollable =
            onEnrollFace && track.kind === 'face' && !track.lost;
          const left = offsetX + track.x * drawnWidth;
          const top = offsetY + track.y * drawnHeight;
          return (
            <div
              key={track.trackId}
              onClick={
                enrollable
                  ? (event) => {
                      event.stopPropagation();
                      onEnrollFace(track);
                    }
                  : undefined
              }
              title={enrollable ? 'Click to enroll this face' : undefined}
              className={`absolute rounded-[2px] ${
                match
                  ? 'border-2 border-flag-red shadow-[0_0_12px_rgba(220,20,60,0.8)]'
                  : `border ${style.box}`
              } ${track.lost ? 'opacity-50' : ''} ${
                enrollable ? 'pointer-events-auto cursor-pointer' : ''
              }`}
              style={{
                left,
                top,
                width: track.w * drawnWidth,
                height: track.h * drawnHeight,
              }}
            >
              <span
                className={`absolute left-0 whitespace-nowrap rounded px-1 font-mono text-[9px] font-bold leading-[14px] ${
                  match
                    ? 'bg-flag-red text-white'
                    : `${style.chip} font-medium`
                } ${top < 18 ? 'top-0' : '-top-[15px]'}`}
              >
                {match
                  ? `${match.name} ${match.confidence}%`
                  : `${track.label} #${track.trackId} ${Math.round(track.confidence * 100)}%`}
              </span>
            </div>
          );
        })}
      <span
        className={cn(
          'absolute bottom-1 right-1 rounded px-1 font-mono text-[9px] uppercase tracking-wider backdrop-blur',
          matches.size > 0
            ? 'bg-flag-red font-bold text-white'
            : 'bg-black/60 text-zinc-400',
          status === 'error' && matches.size === 0 && 'text-rose-300',
        )}
      >
        {matches.size > 0
          ? `${matches.size} match${matches.size === 1 ? '' : 'es'}`
          : status === 'ready'
            ? tracks.length > 0
              ? `AI · ${tracks.length}`
              : stale
                ? 'AI…'
                : 'AI'
            : status === 'loading'
              ? 'loading AI…'
              : 'AI unavailable'}
      </span>
    </div>
  );
}
