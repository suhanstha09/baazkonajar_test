import {
  getVideoDetector,
  type DetectorStatus,
  type VideoDetector,
} from './detection';
import type { Track } from './tracking';

export interface DetectionSource {
  id: string;
  getVideo: () => HTMLVideoElement | null;
  onTracks: (tracks: Track[]) => void;
  onStatus: (status: DetectorStatus) => void;
  /** Priority sources (fullscreen player) update several times faster. */
  priority?: boolean;
}

/**
 * Single-feed pacing: tracking runs on 192.168.1.64 only, so the whole
 * GPU budget serves one video. The wall tile updates ~7x/second and the
 * fullscreen player ~10x/second — fast enough for smooth, stable tracks.
 */
const TICK_MS = 100;
const SOURCE_INTERVAL_MS = 150;
const PRIORITY_INTERVAL_MS = 100;
const RETRY_MS = 30_000;

export class DetectionScheduler {
  private sources = new Map<
    string,
    { source: DetectionSource; lastRun: number }
  >();
  private timer: ReturnType<typeof setTimeout> | null = null;
  private cursor = 0;
  private status: DetectorStatus = 'loading';
  private detector: VideoDetector | null = null;
  private busy = false;
  private lastAttempt = 0;

  constructor(
    private loadDetector: () => Promise<VideoDetector> = getVideoDetector,
  ) {}

  register(source: DetectionSource): void {
    this.sources.set(source.id, { source, lastRun: 0 });
    source.onStatus(this.status);
    this.ensureRunning();
  }

  unregister(id: string): void {
    this.sources.delete(id);
    if (this.sources.size === 0) {
      this.stop();
    }
  }

  /** Visible for testing. */
  get size(): number {
    return this.sources.size;
  }

  private setStatus(status: DetectorStatus): void {
    if (this.status === status) {
      return;
    }
    this.status = status;
    for (const { source } of this.sources.values()) {
      source.onStatus(status);
    }
  }

  private ensureRunning(): void {
    if (this.timer !== null || this.sources.size === 0) {
      return;
    }
    const tick = () => {
      this.timer = null;
      void this.step();
      if (this.sources.size > 0) {
        this.timer = setTimeout(tick, TICK_MS);
      }
    };
    this.timer = setTimeout(tick, 0);
  }

  private stop(): void {
    if (this.timer !== null) {
      clearTimeout(this.timer);
      this.timer = null;
    }
  }

  private async step(): Promise<void> {
    if (this.busy) {
      return;
    }

    if (!this.detector) {
      if (
        this.status === 'error' &&
        Date.now() - this.lastAttempt < RETRY_MS
      ) {
        return;
      }
      this.setStatus('loading');
      this.busy = true;
      try {
        this.lastAttempt = Date.now();
        this.detector = await this.loadDetector();
        this.setStatus('ready');
      } catch (error) {
        console.warn('Detection unavailable:', error);
        this.setStatus('error');
      } finally {
        this.busy = false;
      }
      return;
    }

    const entries = [...this.sources.values()];
    if (entries.length === 0) {
      return;
    }

    const now = performance.now();
    const ordered = [...entries].sort(
      (a, b) => Number(b.source.priority ?? false) - Number(a.source.priority ?? false),
    );
    for (let index = 0; index < ordered.length; index++) {
      this.cursor = (this.cursor + 1) % ordered.length;
      const entry = ordered[this.cursor];
      const interval = entry.source.priority
        ? PRIORITY_INTERVAL_MS
        : SOURCE_INTERVAL_MS;
      if (now - entry.lastRun < interval) {
        continue;
      }
      const video = entry.source.getVideo();
      if (!video || video.readyState < 2 || video.videoWidth === 0) {
        continue;
      }
      entry.lastRun = now;
      try {
        entry.source.onTracks(this.detector.detect(video));
      } catch (error) {
        console.warn(`Detection failed for ${entry.source.id}:`, error);
      }
      return;
    }
  }
}

export const detectionScheduler = new DetectionScheduler();
