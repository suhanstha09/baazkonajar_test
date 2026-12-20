import type { Track, TrackKind } from './tracking';

export interface TrackedObject {
  trackId: number;
  label: string;
  kind: TrackKind;
  /** Normalized 0..1 box relative to the video frame. */
  x: number;
  y: number;
  w: number;
  h: number;
  confidence: number;
  /** True while coasting through a detection gap. */
  lost: boolean;
}

interface InternalTrack {
  trackId: number;
  label: string;
  kind: TrackKind;
  x: number;
  y: number;
  w: number;
  h: number;
  vx: number;
  vy: number;
  vw: number;
  vh: number;
  confidence: number;
  hits: number;
  misses: number;
  confirmed: boolean;
  /** Wall-clock ms of the last matching detection. */
  lastSeen: number;
}

const IOU_THRESHOLD = 0.2;
/**
 * Small-box matching: tiny boxes shift more than their own size between
 * frames, so IoU alone orphans them. When both boxes are small, match by
 * center distance instead so distant people and bikes confirm and hold
 * stable IDs like large objects do.
 */
const SMALL_DET_AREA = 0.006;
const SMALL_TRACK_AREA = 0.012;
const SMALL_MATCH_DIST = 0.05;
/** Consecutive hits before a track is shown (kills single-frame noise). */
const CONFIRM_HITS = 2;
/**
 * Detections at/above this confidence show on the very first frame —
 * clear people and vehicles appear with zero delay instead of waiting
 * for confirmation. Weaker detections still need 2 consecutive hits.
 */
const INSTANT_CONFIRM = 0.55;
/**
 * Missed updates a confirmed track survives. Short on purpose: at the
 * single-feed detection rate this bridges a flicker miss or two (~0.4s)
 * but never leaves a ghost drifting after the object is gone.
 */
const MAX_MISSES = 3;
/** Weight of the new detection vs. the predicted box. */
const SMOOTHING = 0.75;
/**
 * Wall-clock backstop: a confirmed track unseen for longer than this is
 * dropped even if its miss count is low. Miss counts stretch on slow
 * devices (3 misses can be a minute on software GL); time does not, so
 * boxes can never haunt the frame long after the object is gone.
 */
const TRACK_TTL_MS = 1500;

function clamp01(value: number): number {
  return Math.min(1, Math.max(0, value));
}

function iou(
  a: { x: number; y: number; w: number; h: number },
  b: { x: number; y: number; w: number; h: number },
): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w);
  const y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = a.w * a.h + b.w * b.h - inter;
  return union <= 0 ? 0 : inter / union;
}

/**
 * Lightweight multi-object tracker (SORT/ByteTrack style) tuned for
 * minimum latency on the ~7-10Hz single-feed scheduler:
 * constant-velocity prediction, greedy IoU matching within each kind,
 * tight box smoothing (0.75 on the newest detection), instant display
 * for confident detections, 2-hit confirmation for weak ones, a short
 * ~0.4s flicker bridge, and immediate drop of tracks that leave the
 * frame — so boxes follow motion without lag or ghosts.
 */
export class MultiTracker {
  private tracks: InternalTrack[] = [];
  private nextId = 1;

  update(detections: Track[]): TrackedObject[] {
    const now = performance.now();
    // Predict every track forward by its velocity.
    const predicted = new Map<InternalTrack, { x: number; y: number }>();
    for (const track of this.tracks) {
      predicted.set(track, {
        x: track.x + track.vx,
        y: track.y + track.vy,
      });
    }

    // Greedy match, best confidence first, same kind only.
    const unmatched = new Set(this.tracks);
    const matchedDetections = new Set<Track>();
    const sorted = [...detections].sort(
      (a, b) => b.confidence - a.confidence,
    );

    for (const detection of sorted) {
      let best: InternalTrack | null = null;
      let bestScore = IOU_THRESHOLD;
      const detArea = detection.w * detection.h;
      const detCx = detection.x + detection.w / 2;
      const detCy = detection.y + detection.h / 2;
      for (const track of unmatched) {
        if (track.kind !== detection.kind) {
          continue;
        }
        const prediction = predicted.get(track)!;
        const pw = track.w + track.vw;
        const ph = track.h + track.vh;
        let score = iou(
          { x: prediction.x, y: prediction.y, w: pw, h: ph },
          detection,
        );
        if (
          detArea < SMALL_DET_AREA &&
          track.w * track.h < SMALL_TRACK_AREA
        ) {
          const trackCx = prediction.x + pw / 2;
          const trackCy = prediction.y + ph / 2;
          const dist = Math.hypot(detCx - trackCx, detCy - trackCy);
          if (dist < SMALL_MATCH_DIST) {
            score = Math.max(score, IOU_THRESHOLD + 0.05);
          }
        }
        if (score > bestScore) {
          bestScore = score;
          best = track;
        }
      }

      if (!best) {
        continue;
      }
      unmatched.delete(best);
      matchedDetections.add(detection);

      const prediction = predicted.get(best)!;
      const nx = SMOOTHING * detection.x + (1 - SMOOTHING) * prediction.x;
      const ny = SMOOTHING * detection.y + (1 - SMOOTHING) * prediction.y;
      const nw =
        SMOOTHING * detection.w + (1 - SMOOTHING) * (best.w + best.vw);
      const nh =
        SMOOTHING * detection.h + (1 - SMOOTHING) * (best.h + best.vh);
      best.vx = 0.5 * best.vx + 0.5 * (nx - best.x);
      best.vy = 0.5 * best.vy + 0.5 * (ny - best.y);
      best.vw = 0.5 * best.vw + 0.5 * (nw - best.w);
      best.vh = 0.5 * best.vh + 0.5 * (nh - best.h);
      best.x = nx;
      best.y = ny;
      best.w = nw;
      best.h = nh;
      best.label = detection.label;
      best.confidence = detection.confidence;
      best.hits += 1;
      best.misses = 0;
      best.lastSeen = now;
      if (
        best.hits >= CONFIRM_HITS ||
        detection.confidence >= INSTANT_CONFIRM
      ) {
        best.confirmed = true;
      }
    }

    for (const detection of detections) {
      if (matchedDetections.has(detection)) {
        continue;
      }
      this.tracks.push({
        trackId: this.nextId++,
        label: detection.label,
        kind: detection.kind,
        x: detection.x,
        y: detection.y,
        w: detection.w,
        h: detection.h,
        vx: 0,
        vy: 0,
        vw: 0,
        vh: 0,
        confidence: detection.confidence,
        hits: 1,
        misses: 0,
        confirmed: detection.confidence >= INSTANT_CONFIRM,
        lastSeen: now,
      });
    }

    for (const track of unmatched) {
      const prediction = predicted.get(track)!;
      track.x = prediction.x;
      track.y = prediction.y;
      track.w += track.vw;
      track.h += track.vh;
      track.misses += 1;
      track.hits = 0;
      // A track whose center has left the frame is gone: drop it now
      // instead of coasting a ghost box across or past the edge.
      const cx = track.x + track.w / 2;
      const cy = track.y + track.h / 2;
      if (cx < 0 || cx > 1 || cy < 0 || cy > 1) {
        track.misses = MAX_MISSES + 1;
      }
      // Same for a track unseen for longer than the TTL: on slow
      // devices a few misses can span many seconds of wall time.
      if (now - track.lastSeen > TRACK_TTL_MS) {
        track.misses = MAX_MISSES + 1;
      }
    }

    this.tracks = this.tracks.filter((track) =>
      track.confirmed ? track.misses <= MAX_MISSES : track.misses === 0,
    );

    return this.tracks
      .filter((track) => track.confirmed)
      .map((track) => ({
        trackId: track.trackId,
        label: track.label,
        kind: track.kind,
        x: clamp01(track.x),
        y: clamp01(track.y),
        w: clamp01(track.w),
        h: clamp01(track.h),
        confidence: track.confidence,
        lost: track.misses > 0,
      }));
  }

  reset(): void {
    this.tracks = [];
  }

  /** Visible for testing. */
  get size(): number {
    return this.tracks.length;
  }
}
