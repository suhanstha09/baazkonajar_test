'use client';

import type Hls from 'hls.js';
import {
  ArrowDown,
  ArrowDownLeft,
  ArrowDownRight,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  ArrowUpLeft,
  ArrowUpRight,
  Camera as CameraIcon,
  Car,
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  Info,
  Loader2,
  Maximize2,
  Minimize2,
  Minus,
  Move,
  Plus,
  RefreshCw,
  ScanFace,
  Square,
  TriangleAlert,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import type { Camera } from '@/lib/types';
import { api } from '@/lib/api';
import { cn } from '@/lib/cn';
import {
  cropFaceCanvas,
  enrollFaceBox,
} from '@/lib/face-search';
import type { TrackedObject } from '@/lib/multi-tracker';
import { scanVideoPlates, type PlateReading } from '@/lib/plate-scan';
import { useDetectionMode, type DetectionMode } from '@/lib/detection-modes';
import { codecLabel } from '@/lib/format';
import { canPlayHevc, canPlayNativeHls, resolveMediaUrl } from '@/lib/stream';
import { TRACKING_CAMERA_IP, isTrackingCamera } from '@/lib/tracking-config';
import { PlateOverlay } from './plate-overlay';
import { TrackingOverlay } from './tracking-overlay';

type Quality = 'sub' | 'main';
type Protocol = 'auto' | 'webrtc' | 'hls';
type Phase = 'connecting' | 'playing' | 'error' | 'unsupported';

interface WhepSession {
  pc: RTCPeerConnection;
  close: () => void;
}

function waitForIceGathering(
  pc: RTCPeerConnection,
  timeoutMs = 1500,
): Promise<void> {
  if (pc.iceGatheringState === 'complete') {
    return Promise.resolve();
  }

  return new Promise((resolve) => {
    let settled = false;

    const finish = () => {
      if (settled) return;
      settled = true;
      pc.removeEventListener('icegatheringstatechange', check);
      window.clearTimeout(timer);
      resolve();
    };

    const check = () => {
      if (pc.iceGatheringState === 'complete') finish();
    };

    const timer = window.setTimeout(finish, timeoutMs);
    pc.addEventListener('icegatheringstatechange', check);
  });
}

function waitForTrack(
  pc: RTCPeerConnection,
  timeoutMs = 5000,
): Promise<void> {
  return new Promise((resolve) => {
    let settled = false;

    const finish = () => {
      if (settled) return;
      settled = true;
      pc.removeEventListener('track', finish);
      window.clearTimeout(timer);
      resolve();
    };

    const timer = window.setTimeout(finish, timeoutMs);
    pc.addEventListener('track', finish);
  });
}

async function connectWhep(
  video: HTMLVideoElement,
  url: string,
): Promise<WhepSession> {
  const pc = new RTCPeerConnection({ iceServers: [] });
  const media = new MediaStream();
  let location: string | null = null;
  video.srcObject = media;

  const close = () => {
    pc.close();
    if (location) {
      try {
        const sessionUrl = new URL(location, url).toString();
        void fetch(sessionUrl, { method: 'DELETE' }).catch(() => {});
      } catch {
        // Ignore malformed session URLs.
      }
    }
  };

  try {
    pc.addEventListener('track', (event) => {
      const tracks =
        event.streams.length > 0 ? event.streams[0].getTracks() : [event.track];

      for (const track of tracks) {
        if (!media.getTracks().some((item) => item.id === track.id)) {
          media.addTrack(track);
        }
      }
    });

    pc.addTransceiver('video', { direction: 'recvonly' });
    pc.addTransceiver('audio', { direction: 'recvonly' });

    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);
    await waitForIceGathering(pc);

    const controller = new AbortController();
    const requestTimeout = window.setTimeout(() => controller.abort(), 4000);
    let response: Response;
    try {
      response = await fetch(url, {
        method: 'POST',
        headers: { 'content-type': 'application/sdp' },
        body: pc.localDescription?.sdp ?? offer.sdp,
        signal: controller.signal,
      });
    } catch (error) {
      if (controller.signal.aborted) {
        throw new Error('WebRTC signaling timed out.');
      }
      throw error;
    } finally {
      window.clearTimeout(requestTimeout);
    }

    if (!response.ok) {
      throw new Error(`WebRTC negotiation failed (${response.status})`);
    }

    location = response.headers.get('location');
    const answer = await response.text();
    await pc.setRemoteDescription({ type: 'answer', sdp: answer });
    await waitForTrack(pc);
    if (media.getTracks().length === 0) {
      throw new Error('WebRTC connected but no media arrived.');
    }

    let playbackTimeout: number | undefined;
    try {
      await Promise.race([
        video.play(),
        new Promise<never>((_, reject) => {
          playbackTimeout = window.setTimeout(
            () => reject(new Error('WebRTC media timed out.')),
            5000,
          );
        }),
      ]);
    } finally {
      window.clearTimeout(playbackTimeout);
    }

    return { pc, close };
  } catch (error) {
    close();
    video.srcObject = null;
    throw error;
  }
}

function describePlayError(error: unknown): string {
  if (error instanceof DOMException && error.name === 'NotAllowedError') {
    return 'Autoplay was blocked. Press retry to start playback.';
  }
  if (error instanceof Error && error.message) {
    return `Playback failed: ${error.message}`;
  }
  return 'Playback failed for an unknown reason.';
}

function ControlButton({
  label,
  onClick,
  active,
  disabled,
  children,
}: {
  label: string;
  onClick?: () => void;
  active?: boolean;
  disabled?: boolean;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      title={label}
      aria-label={label}
      onClick={onClick}
      disabled={disabled}
      className={cn(
        'flex h-8 w-8 items-center justify-center rounded-lg border transition',
        active
          ? 'border-accent/30 bg-accent/10 text-accent'
          : 'border-transparent text-slate-500 hover:border-line hover:bg-slate-100 hover:text-slate-800',
        disabled &&
          'cursor-not-allowed opacity-35 hover:border-transparent hover:bg-transparent hover:text-slate-500',
      )}
    >
      {children}
    </button>
  );
}

const PTZ_SPEED = 0.6;

function PtzPadButton({
  label,
  onPress,
  onRelease,
  children,
}: {
  label: string;
  onPress: () => void;
  onRelease: () => void;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      title={label}
      aria-label={label}
      onPointerDown={(event) => {
        event.preventDefault();
        onPress();
      }}
      onPointerUp={onRelease}
      onPointerLeave={onRelease}
      onPointerCancel={onRelease}
      onLostPointerCapture={onRelease}
      onContextMenu={(event) => event.preventDefault()}
      className="flex h-9 w-9 items-center justify-center rounded-lg border border-line bg-white text-slate-600 shadow-sm transition select-none hover:border-accent/50 hover:text-accent active:bg-accent active:text-white touch-none"
    >
      {children}
    </button>
  );
}

function PtzPad({
  onMove,
  onStop,
}: {
  onMove: (pan: number, tilt: number, zoom: number) => void;
  onStop: () => void;
}) {
  const speed = PTZ_SPEED;
  const moves = [
    { label: 'Up left', pan: -speed, tilt: speed, icon: <ArrowUpLeft className="h-4 w-4" /> },
    { label: 'Up', pan: 0, tilt: speed, icon: <ArrowUp className="h-4 w-4" /> },
    { label: 'Up right', pan: speed, tilt: speed, icon: <ArrowUpRight className="h-4 w-4" /> },
    { label: 'Left', pan: -speed, tilt: 0, icon: <ArrowLeft className="h-4 w-4" /> },
    { label: 'Stop', pan: 0, tilt: 0, icon: <Square className="h-3.5 w-3.5 fill-current" />, stop: true },
    { label: 'Right', pan: speed, tilt: 0, icon: <ArrowRight className="h-4 w-4" /> },
    { label: 'Down left', pan: -speed, tilt: -speed, icon: <ArrowDownLeft className="h-4 w-4" /> },
    { label: 'Down', pan: 0, tilt: -speed, icon: <ArrowDown className="h-4 w-4" /> },
    { label: 'Down right', pan: speed, tilt: -speed, icon: <ArrowDownRight className="h-4 w-4" /> },
  ];

  return (
    <div className="flex flex-col items-center gap-1.5">
      <div className="grid grid-cols-3 gap-1.5">
        {moves.map((move) => (
          <PtzPadButton
            key={move.label}
            label={move.stop ? 'Stop movement' : `Move ${move.label.toLowerCase()}`}
            onPress={() =>
              move.stop ? onStop() : onMove(move.pan, move.tilt, 0)
            }
            onRelease={onStop}
          >
            {move.icon}
          </PtzPadButton>
        ))}
      </div>
      <div className="flex items-center gap-1.5">
        <PtzPadButton
          label="Zoom out"
          onPress={() => onMove(0, 0, -speed)}
          onRelease={onStop}
        >
          <Minus className="h-4 w-4" />
        </PtzPadButton>
        <span className="font-mono text-[9px] font-bold uppercase tracking-widest text-slate-400">
          Zoom
        </span>
        <PtzPadButton
          label="Zoom in"
          onPress={() => onMove(0, 0, speed)}
          onRelease={onStop}
        >
          <Plus className="h-4 w-4" />
        </PtzPadButton>
      </div>
    </div>
  );
}

function InfoRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="min-w-0">
      <span className="text-[10px] uppercase tracking-wider text-slate-500">
        {label}
      </span>
      <p className="truncate font-mono text-[11px] text-slate-800" title={value}>
        {value}
      </p>
    </div>
  );
}

function EmbedFrame({ url, name }: { url: string; name: string }) {
  const [loaded, setLoaded] = useState(false);
  const [failed, setFailed] = useState(false);
  const [frameAttempt, setFrameAttempt] = useState(0);

  if (!url) {
    return (
      <div className="absolute inset-0 flex items-center justify-center p-5">
        <p className="text-sm text-zinc-400">
          No embed URL is configured for this camera.
        </p>
      </div>
    );
  }

  return (
    <div className="absolute inset-0">
      {!failed ? (
        <iframe
          key={frameAttempt}
          src={url}
          title={`${name} live page`}
          className="h-full w-full border-0 bg-black"
          allow="autoplay; fullscreen; camera; microphone"
          onLoad={() => setLoaded(true)}
          onError={() => setFailed(true)}
        />
      ) : null}

      {!loaded && !failed ? (
        <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-black/60">
          <Loader2 className="h-7 w-7 animate-spin text-accent" />
          <p className="text-sm text-zinc-300">Loading embedded page…</p>
        </div>
      ) : null}

      {failed ? (
        <div className="absolute inset-0 flex items-center justify-center bg-[#07090d]/95 p-5 sm:p-8">
          <div className="max-w-md text-center">
            <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full border border-rose-400/20 bg-rose-400/10">
              <TriangleAlert className="h-6 w-6 text-rose-300" />
            </div>
            <h3 className="mt-4 text-base font-semibold text-white">
              Embedded page failed to load
            </h3>
            <p className="mt-2 text-sm leading-relaxed text-zinc-400">
              The remote site may be offline. If it is behind a tunnel, the
              tunnel may be down.
            </p>
            <div className="mt-5 flex flex-wrap justify-center gap-2">
              <button
                type="button"
                onClick={() => {
                  setFailed(false);
                  setLoaded(false);
                  setFrameAttempt((value) => value + 1);
                }}
                className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-accent bg-accent px-3 text-[11px] font-medium text-white transition hover:brightness-110"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                Retry
              </button>
              <a
                href={url}
                target="_blank"
                rel="noreferrer"
                className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-white/15 bg-white/10 px-3 text-[11px] font-medium text-white transition hover:bg-white/20"
              >
                <ExternalLink className="h-3.5 w-3.5" />
                Open original page
              </a>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}

export function CameraPlayer({
  camera,
  tracking,
  onClose,
  onPrev,
  onNext,
  position,
}: {
  camera: Camera;
  tracking: boolean;
  onClose: () => void;
  onPrev?: () => void;
  onNext?: () => void;
  position: { index: number; total: number };
}) {
  const [quality, setQuality] = useState<Quality>('sub');
  const [protocol, setProtocol] = useState<Protocol>('auto');
  const [phase, setPhase] = useState<Phase>('connecting');
  const [errorDetail, setErrorDetail] = useState('');
  const [notice, setNotice] = useState<string | null>(null);
  const [muted, setMuted] = useState(true);
  const [resolution, setResolution] = useState('');
  const [showInfo, setShowInfo] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [showPtz, setShowPtz] = useState(false);
  const [detectionMode, setDetectionMode] = useDetectionMode(
    camera.id,
    camera.defaultDetectionMode,
  );
  const [plates, setPlates] = useState<PlateReading[]>([]);
  const [plateScanning, setPlateScanning] = useState(false);
  const [plateStatus, setPlateStatus] = useState<string | null>(null);
  const [enrollTarget, setEnrollTarget] = useState<{
    track: TrackedObject;
    thumb: string;
  } | null>(null);
  const [enrollName, setEnrollName] = useState('');
  const [enrollBusy, setEnrollBusy] = useState(false);

  const videoRef = useRef<HTMLVideoElement>(null);
  const shellRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const noticeTimer = useRef<number | undefined>(undefined);

  const isEmbed = camera.kind === 'embed' && camera.embedUrl !== null;
  const transcoded = camera.transcoded?.[quality] ?? null;
  const stream = isEmbed
    ? null
    : (transcoded ?? camera.streams?.[quality] ?? null);
  const codec = camera.codecs[quality];
  // The transcode variant is always H.264, whatever the camera sends.
  const playbackCodec: 'h264' | 'hevc' | 'unknown' = transcoded
    ? 'h264'
    : codec;
  const playingPath = (() => {
    if (!stream) {
      return camera.id;
    }
    try {
      return new URL(stream.webrtc).pathname.replace(/^\//, '');
    } catch {
      return quality === 'sub' ? camera.id : `${camera.id}_main`;
    }
  })();

  const flash = useCallback((text: string) => {
    setNotice(text);
    window.clearTimeout(noticeTimer.current);
    noticeTimer.current = window.setTimeout(() => setNotice(null), 3000);
  }, []);

  useEffect(() => {
    return () => window.clearTimeout(noticeTimer.current);
  }, []);

  useEffect(() => {
    setShowPtz(false);
    setEnrollTarget(null);
  }, [camera.id]);

  useEffect(() => {
    setPlates([]);
    setPlateStatus(null);
  }, [camera.id, quality, attempt]);

  const runPlateScan = useCallback(async () => {
    const video = videoRef.current;
    if (!video || plateScanning) {
      return;
    }
    setPlateScanning(true);
    setPlateStatus('Starting scan…');
    try {
      const readings = await scanVideoPlates(video, setPlateStatus);
      setPlates(readings);
      setPlateStatus(null);
      flash(
        readings.length === 0
          ? 'No plates found in this frame.'
          : `Found ${readings.length} plate${readings.length === 1 ? '' : 's'}.`,
      );
    } catch (error) {
      setPlateStatus(null);
      flash(error instanceof Error ? error.message : 'Plate scan failed.');
    } finally {
      setPlateScanning(false);
    }
  }, [flash, plateScanning]);

  const sendPtzMove = useCallback(
    (pan: number, tilt: number, zoom: number) => {
      void api
        .ptz(camera.id, { action: 'move', pan, tilt, zoom })
        .catch(() => flash('PTZ command failed.'));
    },
    [camera.id, flash],
  );

  const sendPtzStop = useCallback(() => {
    void api.ptz(camera.id, { action: 'stop' }).catch(() => {});
  }, [camera.id]);

  const handleEnrollFace = useCallback(
    (track: TrackedObject) => {
      const video = videoRef.current;
      if (!video) {
        flash('Video frame not available.');
        return;
      }
      const crop = cropFaceCanvas(video, track, 192);
      if (!crop) {
        flash('Face too small to enroll.');
        return;
      }
      setEnrollName('');
      setEnrollTarget({
        track,
        thumb: crop.toDataURL('image/jpeg', 0.85),
      });
    },
    [flash],
  );

  const confirmEnrollFace = useCallback(async () => {
    const video = videoRef.current;
    if (!video || !enrollTarget || enrollBusy) {
      return;
    }
    setEnrollBusy(true);
    try {
      const suspect = await enrollFaceBox(
        video,
        enrollTarget.track,
        enrollName,
      );
      setEnrollTarget(null);
      flash(`Enrolled ${suspect.name}. Watching ${TRACKING_CAMERA_IP}.`);
    } catch (error) {
      flash(error instanceof Error ? error.message : 'Enrollment failed.');
    } finally {
      setEnrollBusy(false);
    }
  }, [enrollTarget, enrollName, enrollBusy, flash]);

  useEffect(() => {
    const video = videoRef.current;
    if (isEmbed || !video || !stream) return;

    let disposed = false;
    let cleanup: (() => void) | undefined;
    let hls: Hls | null = null;
    let hlsFailed = false;

    setPhase('connecting');
    setErrorDetail('');
    setResolution('');
    video.muted = true;

    const onPlaying = () => setPhase('playing');
    const onMetadata = () => {
      if (video.videoWidth > 0) {
        setResolution(`${video.videoWidth} × ${video.videoHeight}`);
      }
    };
    const onError = () => {
      if (!disposed) {
        setPhase('error');
        setErrorDetail('The stream stopped unexpectedly.');
      }
    };

    video.addEventListener('playing', onPlaying);
    video.addEventListener('loadedmetadata', onMetadata);
    video.addEventListener('error', onError);

    const startHls = async () => {
      video.srcObject = null;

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

      const url = resolveMediaUrl(stream.hls);

      if (canPlayNativeHls(video)) {
        video.src = url;
        video.load();
        void video.play().catch((playError: unknown) => {
          if (disposed || hlsFailed) return;
          setPhase('error');
          setErrorDetail(describePlayError(playError));
        });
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
      hls.loadSource(url);
      hls.attachMedia(video);
      hls.on(HlsModule.Events.MANIFEST_PARSED, () => {
        void video.play().catch((playError: unknown) => {
          if (disposed || hlsFailed) return;
          setPhase('error');
          setErrorDetail(describePlayError(playError));
        });
      });
      hls.on(HlsModule.Events.ERROR, (_event, data) => {
        if (!data.fatal || disposed) return;
        hlsFailed = true;
        setPhase('error');
        setErrorDetail(`HLS error: ${data.details}`);
        hls?.destroy();
        hls = null;
      });

      cleanup = () => {
        hls?.destroy();
        hls = null;
      };
    };

    const start = async () => {
      const localPage = ['localhost', '127.0.0.1', '::1'].includes(
        window.location.hostname,
      );
      const preferWebrtc =
        protocol === 'webrtc' ||
        (protocol === 'auto' && playbackCodec === 'h264' && localPage);

      if (preferWebrtc) {
        try {
          const session = await connectWhep(
            video,
            resolveMediaUrl(stream.whep),
          );

          if (disposed) {
            session.close();
            return;
          }

          cleanup = () => session.close();
          return;
        } catch (error) {
          if (disposed) return;

          if (protocol === 'webrtc') {
            setPhase('error');
            setErrorDetail(
              error instanceof Error
                ? error.message
                : 'WebRTC negotiation failed.',
            );
            return;
          }
          // In auto mode, fall back to HLS.
        }
      }

      await startHls();
    };

    void start();

    return () => {
      disposed = true;
      video.removeEventListener('playing', onPlaying);
      video.removeEventListener('loadedmetadata', onMetadata);
      video.removeEventListener('error', onError);
      cleanup?.();
      video.srcObject = null;
      video.removeAttribute('src');
      video.load();
    };
  }, [
    attempt,
    camera.id,
    isEmbed,
    playbackCodec,
    protocol,
    quality,
    stream?.hls,
    stream?.whep,
  ]);

  useEffect(() => {
    if (videoRef.current) {
      videoRef.current.muted = muted;
    }
  }, [muted]);

  useEffect(() => {
    const onChange = () =>
      setIsFullscreen(document.fullscreenElement === shellRef.current);
    document.addEventListener('fullscreenchange', onChange);
    return () => document.removeEventListener('fullscreenchange', onChange);
  }, []);

  useEffect(() => {
    const previous = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    closeRef.current?.focus();
    return () => {
      document.body.style.overflow = previous;
    };
  }, []);

  const toggleFullscreen = useCallback(async () => {
    const shell = shellRef.current;
    if (!shell) return;

    try {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
      } else {
        await shell.requestFullscreen();
      }
    } catch {
      // Fullscreen can be rejected by the browser.
    }
  }, []);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        if (document.fullscreenElement) return;
        onClose();
      } else if (event.key === 'ArrowLeft' && onPrev) {
        event.preventDefault();
        onPrev();
      } else if (event.key === 'ArrowRight' && onNext) {
        event.preventDefault();
        onNext();
      } else if (event.key.toLowerCase() === 'm') {
        setMuted((value) => !value);
      } else if (event.key.toLowerCase() === 'f') {
        void toggleFullscreen();
      }
    };

    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose, onNext, onPrev, toggleFullscreen]);

  const takeSnapshot = useCallback(() => {
    const video = videoRef.current;
    if (!video || video.videoWidth === 0) {
      flash('No frame available yet.');
      return;
    }

    try {
      const canvas = document.createElement('canvas');
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const context = canvas.getContext('2d');
      if (!context) return;

      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      canvas.toBlob((blob) => {
        if (!blob) return;

        const link = document.createElement('a');
        link.href = URL.createObjectURL(blob);
        link.download = `${camera.id}-${quality}-${new Date()
          .toISOString()
          .replace(/[:.]/g, '-')}.png`;
        link.click();
        URL.revokeObjectURL(link.href);
      }, 'image/png');
    } catch {
      flash('Snapshot is blocked by the browser for this stream.');
    }
  }, [camera.id, flash, quality]);

  const copyTarget = stream ? stream.rtsp : (camera.embedUrl ?? '');
  const copyRtsp = useCallback(async () => {
    try {
      await navigator.clipboard.writeText(copyTarget);
      flash('URL copied to clipboard.');
    } catch {
      flash('Could not copy the URL.');
    }
  }, [flash, copyTarget]);

  const openStreamPage = stream
    ? resolveMediaUrl(stream.webrtc)
    : (camera.embedUrl ?? '');

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-2 backdrop-blur-sm sm:p-6"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div
        ref={shellRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="player-title"
        className="player-shell animate-fade-up flex h-[95dvh] w-full max-w-6xl flex-col overflow-hidden rounded-2xl border border-line bg-ink-900 shadow-[0_40px_120px_-30px_rgba(0,0,0,1)] sm:h-[92vh]"
      >
        <header className="flex items-center justify-between gap-4 border-b border-line px-3 py-3 sm:px-5">
          <div className="flex min-w-0 items-center gap-3">
            <div className="relative flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-accent/25 bg-accent/10">
              <CameraIcon className="h-4 w-4 text-accent" />
              {phase === 'playing' ? (
                <span className="absolute -right-0.5 -top-0.5 h-2 w-2 rounded-full border-2 border-white bg-emerald-500" />
              ) : null}
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <h2
                  id="player-title"
                  className="truncate text-sm font-semibold text-slate-900 sm:text-base"
                >
                  {camera.name}
                </h2>
                <span className="hidden rounded border border-line bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] text-slate-500 lg:inline">
                  {camera.id}
                </span>
                {!isEmbed && phase === 'playing' ? (
                  <span className="inline-flex items-center gap-1 rounded bg-flag-red px-1.5 py-0.5 text-[10px] font-bold uppercase tracking-widest text-white">
                    <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-white" />
                    Live
                  </span>
                ) : null}
                {isEmbed ? (
                  <span className="rounded border border-cyan-300 bg-cyan-50 px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-cyan-800">
                    Embed
                  </span>
                ) : null}
              </div>
              <p className="truncate text-[11px] text-slate-500">
                {camera.group ?? camera.nvrName} · {camera.nvrName}
              </p>
            </div>
          </div>

          <div className="flex shrink-0 items-center gap-1">
            <span className="mr-2 hidden font-mono text-[11px] tabular-nums text-slate-400 sm:inline">
              {position.index + 1} / {position.total}
            </span>
            <ControlButton
              label="Previous camera"
              onClick={onPrev}
              disabled={!onPrev}
            >
              <ChevronLeft className="h-4 w-4" />
            </ControlButton>
            <ControlButton
              label="Next camera"
              onClick={onNext}
              disabled={!onNext}
            >
              <ChevronRight className="h-4 w-4" />
            </ControlButton>
            <button
              ref={closeRef}
              type="button"
              onClick={onClose}
              aria-label="Close player"
              className="ml-1 flex h-8 w-8 items-center justify-center rounded-lg border border-transparent text-slate-500 transition hover:border-line hover:bg-slate-100 hover:text-slate-800"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </header>

        <div className="relative min-h-0 flex-1 overflow-hidden bg-black">
          {isEmbed ? (
            <EmbedFrame url={camera.embedUrl ?? ''} name={camera.name} />
          ) : (
            <>
          <video
            ref={videoRef}
            className="h-full w-full object-contain"
            playsInline
            autoPlay
            muted={muted}
          />
          {tracking &&
          !isEmbed &&
          phase === 'playing' &&
          detectionMode !== 'off' &&
          isTrackingCamera(camera.id) ? (
            <TrackingOverlay
              cameraId={camera.id}
              cameraName={camera.name}
              cameraDefault={camera.defaultDetectionMode}
              videoRef={videoRef}
              fast
              onEnrollFace={handleEnrollFace}
            />
          ) : null}
          {plates.length > 0 && !isEmbed ? (
            <PlateOverlay readings={plates} videoRef={videoRef} />
          ) : null}

          {phase === 'playing' ? (
            <div className="pointer-events-none absolute left-3 top-3 flex flex-wrap items-center gap-1.5">
              <span className="inline-flex items-center gap-1.5 rounded-md border border-flag-red bg-flag-red px-2 py-1 text-[10px] font-bold uppercase tracking-widest text-white shadow-sm backdrop-blur">
                <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-white" />
                Live
              </span>
              {resolution ? (
                <span className="rounded-full border border-white/10 bg-black/60 px-2 py-1 font-mono text-[10px] text-zinc-300 backdrop-blur">
                  {resolution}
                </span>
              ) : null}
              <span className="rounded-full border border-white/10 bg-black/60 px-2 py-1 font-mono text-[10px] uppercase text-zinc-300 backdrop-blur">
                {codecLabel(codec)} · {quality === 'sub' ? 'Sub' : 'Main'}
              </span>
            </div>
          ) : null}

          {phase === 'connecting' ? (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-black/60">
              <Loader2 className="h-7 w-7 animate-spin text-blue-400" />
              <p className="text-sm text-zinc-300">Connecting to stream…</p>
              <p className="font-mono text-[10px] uppercase tracking-wider text-zinc-500">
                {quality} · {codecLabel(codec)}
                {transcoded ? ' → H.264' : ''} ·{' '}
                {protocol === 'auto' ? 'Auto' : protocol}
              </p>
            </div>
          ) : null}

          {phase === 'unsupported' ? (
            <div className="absolute inset-0 flex items-center justify-center bg-[#07090d]/95 p-5 sm:p-8">
              <div className="max-w-md text-center">
                <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full border border-amber-400/20 bg-amber-400/10">
                  <TriangleAlert className="h-6 w-6 text-amber-300" />
                </div>
                <h3 className="mt-4 text-base font-semibold text-white">
                  HEVC stream can’t be decoded here
                </h3>
                <p className="mt-2 text-sm leading-relaxed text-zinc-400">
                  {errorDetail}
                </p>
                <p className="mt-2 text-xs leading-relaxed text-zinc-500">
                  For universal browser playback, configure the NVR to output
                  H.264 on the sub-stream, or add an FFmpeg transcode path in
                  MediaMTX.
                </p>
                <div className="mt-5 flex flex-wrap justify-center gap-2">
                  <a
                    href={openStreamPage}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-white/15 bg-white/10 px-3 text-[11px] font-medium text-white transition hover:bg-white/20"
                  >
                    <ExternalLink className="h-3.5 w-3.5" />
                    Open stream page
                  </a>
                  <button
                    type="button"
                    onClick={() => setAttempt((value) => value + 1)}
                    className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-white/15 bg-white/10 px-3 text-[11px] font-medium text-white transition hover:bg-white/20"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                    Retry
                  </button>
                  <button
                    type="button"
                    onClick={() => void copyRtsp()}
                    className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-white/15 bg-white/10 px-3 text-[11px] font-medium text-white transition hover:bg-white/20"
                  >
                    Copy RTSP
                  </button>
                </div>
              </div>
            </div>
          ) : null}

          {phase === 'error' ? (
            <div className="absolute inset-0 flex items-center justify-center bg-[#07090d]/95 p-5 sm:p-8">
              <div className="max-w-md text-center">
                <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full border border-rose-400/20 bg-rose-400/10">
                  <TriangleAlert className="h-6 w-6 text-rose-300" />
                </div>
                <h3 className="mt-4 text-base font-semibold text-white">
                  Stream unavailable
                </h3>
                <p className="mt-2 text-sm leading-relaxed text-zinc-400">
                  {errorDetail || 'The stream could not be started.'}
                </p>
                <div className="mt-5 flex flex-wrap justify-center gap-2">
                  <button
                    type="button"
                    onClick={() => setAttempt((value) => value + 1)}
                    className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-accent bg-accent px-3 text-[11px] font-medium text-white transition hover:brightness-110"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                    Retry
                  </button>
                  <button
                    type="button"
                    onClick={() => setProtocol('hls')}
                    className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-white/15 bg-white/10 px-3 text-[11px] font-medium text-white transition hover:bg-white/20"
                  >
                    Try HLS
                  </button>
                  <a
                    href={openStreamPage}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-white/15 bg-white/10 px-3 text-[11px] font-medium text-white transition hover:bg-white/20"
                  >
                    <ExternalLink className="h-3.5 w-3.5" />
                    Open stream page
                  </a>
                </div>
              </div>
            </div>
          ) : null}

          {showPtz && camera.ptzReady && !isEmbed ? (
            <div className="absolute bottom-3 right-3 z-20 rounded-xl border border-line bg-white/95 p-2 shadow-xl backdrop-blur">
              <PtzPad onMove={sendPtzMove} onStop={sendPtzStop} />
            </div>
          ) : null}

          {enrollTarget ? (
            <div className="absolute right-3 top-3 z-20 w-64 rounded-xl border border-line bg-white p-3 shadow-2xl">
              <div className="flex items-center gap-2.5">
                <img
                  src={enrollTarget.thumb}
                  alt="Face to enroll"
                  className="h-12 w-12 shrink-0 rounded-lg border border-line object-cover"
                />
                <div className="min-w-0">
                  <p className="flex items-center gap-1 text-xs font-bold text-slate-900">
                    <ScanFace className="h-3.5 w-3.5 text-flag-blue" />
                    Enroll this face?
                  </p>
                  <p className="mt-0.5 text-[10px] leading-snug text-slate-500">
                    Added to the suspect watchlist
                  </p>
                </div>
              </div>
              <input
                value={enrollName}
                onChange={(event) => setEnrollName(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === 'Enter') {
                    void confirmEnrollFace();
                  }
                }}
                placeholder="Name / label"
                autoFocus
                className="mt-2 h-8 w-full rounded-lg border border-line bg-white px-2.5 text-xs text-slate-800 outline-none placeholder:text-slate-400 focus:border-accent/50 focus:ring-2 focus:ring-accent/15"
              />
              <div className="mt-2 flex gap-1.5">
                <button
                  type="button"
                  onClick={() => void confirmEnrollFace()}
                  disabled={enrollBusy}
                  className="h-8 flex-1 rounded-lg bg-accent text-[11px] font-semibold text-white shadow-sm transition hover:brightness-110 disabled:cursor-wait disabled:opacity-60"
                >
                  {enrollBusy ? 'Enrolling…' : 'Enroll'}
                </button>
                <button
                  type="button"
                  onClick={() => setEnrollTarget(null)}
                  disabled={enrollBusy}
                  className="h-8 rounded-lg border border-line bg-white px-3 text-[11px] font-medium text-slate-600 transition hover:bg-slate-50 disabled:opacity-60"
                >
                  Cancel
                </button>
              </div>
            </div>
          ) : null}

          {notice ? (
            <div className="absolute bottom-3 left-1/2 -translate-x-1/2 rounded-lg border border-white/15 bg-black/85 px-3 py-2 text-xs text-zinc-200 shadow-xl backdrop-blur">
              {notice}
            </div>
          ) : null}
            </>
          )}
        </div>

        <div className="border-t border-line bg-slate-100 px-3 py-2.5 sm:px-4">
          <div className="flex flex-wrap items-center gap-2">
            {isEmbed ? (
              <>
                <div className="flex items-center gap-1.5 rounded-lg border border-cyan-200 bg-cyan-50 px-2 py-1.5 text-[11px] text-cyan-800">
                  <ExternalLink className="h-3.5 w-3.5" />
                  Embedded live page
                </div>
                <a
                  href={camera.embedUrl ?? ''}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-white px-2.5 text-[11px] font-medium text-slate-700 transition hover:border-slate-400 hover:bg-slate-50"
                >
                  <ExternalLink className="h-3.5 w-3.5" />
                  Open original
                </a>
              </>
            ) : (
              <>
            <div className="flex items-center rounded-lg border border-line bg-white p-0.5">
              {(['sub', 'main'] as const).map((value) => (
                <button
                  key={value}
                  type="button"
                  onClick={() => setQuality(value)}
                  className={cn(
                    'rounded-md px-2.5 py-1 text-[11px] font-medium transition',
                    quality === value
                      ? 'bg-accent text-white shadow-sm'
                      : 'text-slate-500 hover:text-slate-800',
                  )}
                >
                  {value === 'sub' ? 'Sub' : 'Main'}
                </button>
              ))}
            </div>

            <div className="hidden items-center gap-1.5 rounded-lg border border-line bg-white px-2 py-1.5 text-[11px] text-slate-600 sm:flex">
              <span className="font-mono">
                {codecLabel(codec)}
                {transcoded ? ' → H.264' : ''}
              </span>
              {!camera.browserPlayable[quality] ? (
                <span className="text-amber-700">· no native support</span>
              ) : (
                <span className="text-emerald-700">· browser ready</span>
              )}
            </div>

            <select
              value={protocol}
              onChange={(event) =>
                setProtocol(event.target.value as Protocol)
              }
              aria-label="Playback protocol"
              className="h-8 rounded-lg border border-line bg-white px-2 text-[11px] text-slate-700 outline-none transition focus:border-accent/50"
            >
              <option value="auto">Auto</option>
              <option value="webrtc">WebRTC</option>
              <option value="hls">HLS</option>
            </select>

            {tracking && isTrackingCamera(camera.id) ? (
              <div
                className="flex items-center rounded-lg border border-line bg-white p-0.5"
                role="group"
                aria-label="Detection mode"
                title="Detection mode for this camera"
              >
                {(
                  [
                    { value: 'all', label: 'All' },
                    { value: 'faces', label: 'Faces' },
                    { value: 'off', label: 'Off' },
                  ] as const
                ).map((option: { value: DetectionMode; label: string }) => (
                  <button
                    key={option.value}
                    type="button"
                    onClick={() => setDetectionMode(option.value)}
                    aria-pressed={detectionMode === option.value}
                    title={
                      option.value === 'all'
                        ? 'Track people and faces'
                        : option.value === 'faces'
                          ? 'Track faces only'
                          : 'No tracking on this camera'
                    }
                    className={cn(
                      'rounded-md px-2.5 py-1 text-[11px] font-medium transition',
                      detectionMode === option.value
                        ? 'bg-accent text-white shadow-sm'
                        : 'text-slate-500 hover:text-slate-800',
                    )}
                  >
                    {option.label}
                  </button>
                ))}
              </div>
            ) : tracking ? (
              <span
                className="hidden items-center rounded-lg border border-line bg-white px-2.5 py-1.5 text-[11px] text-slate-400 sm:flex"
                title={`AI tracking runs on ${TRACKING_CAMERA_IP} only`}
              >
                AI tracking on {TRACKING_CAMERA_IP} only
              </span>
            ) : null}
              </>
            )}

            <div className="ml-auto flex items-center gap-1">
              {!isEmbed ? (
                <>
              <ControlButton
                label={muted ? 'Unmute' : 'Mute'}
                onClick={() => setMuted((value) => !value)}
              >
                {muted ? (
                  <VolumeX className="h-4 w-4" />
                ) : (
                  <Volume2 className="h-4 w-4" />
                )}
              </ControlButton>
              <ControlButton label="Snapshot" onClick={takeSnapshot}>
                <CameraIcon className="h-4 w-4" />
              </ControlButton>
              <ControlButton
                label={
                  plateScanning
                    ? 'Scanning plates…'
                    : phase !== 'playing'
                      ? 'Scan plates (needs live video)'
                      : 'Scan number plates in this frame'
                }
                disabled={phase !== 'playing' || plateScanning}
                onClick={() => void runPlateScan()}
              >
                {plateScanning ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Car className="h-4 w-4" />
                )}
              </ControlButton>
              <ControlButton
                label={
                  camera.ptzReady
                    ? 'PTZ controls'
                    : camera.ptz
                      ? 'PTZ not configured for this camera'
                      : 'Not a PTZ camera'
                }
                active={showPtz}
                disabled={!camera.ptzReady}
                onClick={() => setShowPtz((value) => !value)}
              >
                <Move className="h-4 w-4" />
              </ControlButton>
                </>
              ) : null}
              <ControlButton
                label={isEmbed ? 'Page info' : 'Stream info'}
                active={showInfo}
                onClick={() => setShowInfo((value) => !value)}
              >
                <Info className="h-4 w-4" />
              </ControlButton>
              <ControlButton
                label={isFullscreen ? 'Exit fullscreen' : 'Fullscreen'}
                onClick={() => void toggleFullscreen()}
              >
                {isFullscreen ? (
                  <Minimize2 className="h-4 w-4" />
                ) : (
                  <Maximize2 className="h-4 w-4" />
                )}
              </ControlButton>
            </div>
          </div>

          {plateStatus || plates.length > 0 ? (
            <div className="mt-2 flex flex-wrap items-center gap-1.5">
              {plateStatus ? (
                <span className="inline-flex h-7 items-center gap-1.5 rounded-lg border border-violet-200 bg-violet-50 px-2.5 text-[11px] font-medium text-violet-700">
                  <Loader2 className="h-3 w-3 animate-spin" />
                  {plateStatus}
                </span>
              ) : null}
              {plates.map((plate, index) => (
                <span
                  key={`${plate.x.toFixed(3)}-${index}`}
                  className="inline-flex h-7 items-center gap-1.5 rounded-lg border border-violet-200 bg-violet-50 px-2.5 font-mono text-[11px] font-bold text-violet-900"
                >
                  {plate.text || '(unread)'}
                  <span className="font-medium text-violet-500">
                    {plate.textConfidence}%
                  </span>
                </span>
              ))}
              {plates.length > 0 && !plateStatus ? (
                <button
                  type="button"
                  onClick={() => setPlates([])}
                  aria-label="Clear plate results"
                  className="inline-flex h-7 items-center rounded-lg border border-transparent px-2 text-[11px] font-medium text-slate-400 transition hover:bg-slate-100 hover:text-slate-600"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              ) : null}
            </div>
          ) : null}

          {showInfo ? (
            isEmbed ? (
              <div className="mt-3 grid gap-3 rounded-lg border border-line bg-white p-3 sm:grid-cols-2">
                <InfoRow label="Page" value={camera.embedUrl ?? '—'} />
                <InfoRow
                  label="Notes"
                  value={camera.notes ?? 'No notes for this camera.'}
                />
              </div>
            ) : (
              <div className="mt-3 grid gap-3 rounded-lg border border-line bg-white p-3 sm:grid-cols-2">
                <InfoRow label="Path" value={playingPath} />
                <InfoRow
                  label="Tracks"
                  value={camera.status.tracks?.join(', ') || '—'}
                />
                <InfoRow label="RTSP" value={stream?.rtsp ?? '—'} />
                <InfoRow label="HLS" value={stream?.hls ?? '—'} />
                <InfoRow label="WHEP" value={stream?.whep ?? '—'} />
                <InfoRow
                  label="Notes"
                  value={camera.notes ?? 'No notes for this camera.'}
                />
              </div>
            )
          ) : null}

          <p className="mt-2 hidden text-[10px] text-slate-400 sm:block">
            ← → switch camera · M mute · F fullscreen · Esc close
          </p>
        </div>
      </div>
    </div>
  );
}
