import type {
  Detection,
  FaceDetector,
  FilesetResolver,
  ObjectDetector,
} from '@mediapipe/tasks-vision';
import { classifyDetection, type Track } from './tracking';

export type DetectorStatus = 'loading' | 'ready' | 'error';

type VisionModule = typeof import('@mediapipe/tasks-vision');
type VisionFileset = Awaited<
  ReturnType<typeof FilesetResolver.forVisionTasks>
>;

const WASM_PATH = '/models/wasm';
const OBJECT_MODEL_F32 = '/models/efficientdet_lite2_float32.tflite';
const OBJECT_MODEL_INT8 = '/models/efficientdet_lite2_int8.tflite';
/**
 * GPU runs the float32 model for maximum accuracy; CPU runs the int8
 * model first (several times faster, slightly less accurate) so tracking
 * stays live instead of lagging seconds behind on software rendering.
 */
function objectModelsFor(delegate: 'GPU' | 'CPU'): string[] {
  return delegate === 'GPU'
    ? [OBJECT_MODEL_F32, OBJECT_MODEL_INT8]
    : [OBJECT_MODEL_INT8, OBJECT_MODEL_F32];
}
const FACE_MODEL_FULL = '/models/blaze_face_full_range.tflite';
const FACE_MODEL_SHORT = '/models/blaze_face_short_range.tflite';
/**
 * Person-crop face passes per cycle (small-face recall). Starts at the max
 * and adapts down when cycles run slow — see the EMA budget below.
 */
const FACE_CROP_PASSES_MAX = 5;
/** Below this cycle cost the crop budget grows back toward the max. */
const CYCLE_FAST_MS = 250;
/** Above this cycle cost the crop budget shrinks to protect latency. */
const CYCLE_SLOW_MS = 500;
/**
 * Model-level threshold: deliberately low so weak small-object
 * candidates reach the merge stage. Class post-thresholds below decide
 * what survives; the tracker then confirms across frames.
 */
const MODEL_SCORE_THRESHOLD = 0.25;
/** People need decent confidence: most night phantoms read as person. */
const PERSON_MIN_CONFIDENCE = 0.32;
/** Vehicles are bigger and cleaner: keep recall high. */
const VEHICLE_MIN_CONFIDENCE = 0.28;
/** Cap on person + vehicle boxes per frame on the single tracked feed. */
const PERSON_MAX_RESULTS = 24;
/**
 * Extreme shape veto (width/height): poles, wires, and sign edges that
 * the model hallucinates as objects are far thinner or flatter than any
 * real person or vehicle.
 */
const MIN_ASPECT = 0.12;
const MAX_ASPECT = 8;
/** Same-label NMS across the full frame + tile views. */
const MERGE_NMS_IOU = 0.5;
/**
 * Cross-kind dedup: one rider often reads as both person and motorcycle.
 * Above this overlap the weaker label is dropped so objects get one box.
 */
const CROSS_KIND_IOU = 0.6;
/**
 * Tile views: left/right halves with 12% overlap, each fed to the model
 * at full input resolution. Small/distant objects are ~2x bigger inside
 * a tile than in the full frame, which is what makes them detectable.
 */
const TILE_REGIONS = [
  { x0: 0, x1: 0.56 },
  { x0: 0.44, x1: 1 },
];
/**
 * People plus the traffic on a street camera. Riders and drivers read as
 * vehicles as often as people while moving, so both classes are needed
 * for complete moving-object coverage.
 */
const TRACKED_CATEGORIES = [
  'person',
  'bicycle',
  'car',
  'motorcycle',
  'bus',
  'truck',
];
/** Face detector recall on the single tracked feed. */
const FACE_MIN_CONFIDENCE = 0.35;

export interface VideoDetector {
  detect(video: HTMLVideoElement): Track[];
  readonly delegate: 'GPU' | 'CPU';
  readonly faceModel: 'full' | 'short';
  readonly objectModel: 'float32' | 'int8';
}

let visionPromise: Promise<VisionModule> | null = null;
let filesetPromise: Promise<VisionFileset> | null = null;
let detectorPromise: Promise<VideoDetector> | null = null;
let lastTimestamp = 0;
/**
 * Adaptive quality budget. Each face-crop pass costs a full extra face
 * inference; on a fast GPU all 5 run every cycle, while on a slow device
 * the budget shrinks (never below 1 full-frame pass + 1 crop) so boxes
 * keep following motion instead of lagging seconds behind.
 */
let cropPassBudget = FACE_CROP_PASSES_MAX;
/** Tile views per cycle: full TILE_REGIONS on fast devices, none when slow. */
let tileBudget = TILE_REGIONS.length;
let cycleEmaMs = 0;
let cycleCount = 0;

function loadVisionModule(): Promise<VisionModule> {
  if (!visionPromise) {
    visionPromise = import('@mediapipe/tasks-vision');
  }
  return visionPromise;
}

function loadFileset(vision: VisionModule): Promise<VisionFileset> {
  if (!filesetPromise) {
    filesetPromise = vision.FilesetResolver.forVisionTasks(WASM_PATH);
  }
  return filesetPromise;
}

function nextTimestamp(): number {
  lastTimestamp = Math.max(Math.floor(performance.now()), lastTimestamp + 1);
  return lastTimestamp;
}

function clamp01(value: number): number {
  return Math.min(1, Math.max(0, value));
}

function warmup(
  task: ObjectDetector | FaceDetector,
  canvas: HTMLCanvasElement,
): void {
  // Runs one tiny inference so delegate/model failures surface now,
  // while we can still fall back, instead of mid-stream.
  task.detectForVideo(canvas, nextTimestamp());
}

async function createFaceDetector(
  vision: VisionModule,
  fileset: VisionFileset,
  delegate: 'GPU' | 'CPU',
  model: 'full' | 'short',
): Promise<FaceDetector> {
  return vision.FaceDetector.createFromOptions(fileset, {
    baseOptions: {
      modelAssetPath: model === 'full' ? FACE_MODEL_FULL : FACE_MODEL_SHORT,
      delegate,
    },
    runningMode: 'VIDEO',
    minDetectionConfidence: FACE_MIN_CONFIDENCE,
  });
}

export interface NormFaceBox {
  x: number;
  y: number;
  w: number;
  h: number;
  confidence: number;
}

function faceIou(a: NormFaceBox, b: NormFaceBox): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w);
  const y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = a.w * a.h + b.w * b.h - inter;
  return union <= 0 ? 0 : inter / union;
}

/**
 * One shared crop canvas, resized per crop. The crop pass runs every
 * detection cycle, so reusing it avoids churning canvas + GPU texture
 * allocations several times a second.
 */
let cropCanvas: HTMLCanvasElement | null = null;

function getCropCanvas(width: number, height: number): HTMLCanvasElement | null {
  if (typeof document === 'undefined') {
    return null;
  }
  if (!cropCanvas) {
    cropCanvas = document.createElement('canvas');
  }
  // Resetting width/height clears the canvas even when unchanged.
  cropCanvas.width = Math.max(1, Math.round(width));
  cropCanvas.height = Math.max(1, Math.round(height));
  return cropCanvas;
}

/**
 * Re-scan the largest person boxes for faces at 2x zoom. Full-frame face
 * detection misses small/distant faces; crops recover them.
 */
function detectCropFaces(
  faceDetector: FaceDetector,
  video: HTMLVideoElement,
  persons: NormFaceBox[],
  passes: number,
): NormFaceBox[] {
  const frameWidth = video.videoWidth;
  const frameHeight = video.videoHeight;
  const sorted = [...persons]
    .sort((a, b) => b.w * b.h - a.w * a.h)
    .slice(0, Math.max(1, passes));
  const found: NormFaceBox[] = [];

  for (const person of sorted) {
    const pad = 0.1;
    const x0 = Math.max(0, person.x - person.w * pad) * frameWidth;
    const y0 = Math.max(0, person.y - person.h * pad) * frameHeight;
    const x1 =
      Math.min(1, person.x + person.w * (1 + pad)) * frameWidth;
    const y1 =
      Math.min(1, person.y + person.h * (1 + pad)) * frameHeight;
    const cropWidth = x1 - x0;
    const cropHeight = y1 - y0;
    if (cropWidth < 16 || cropHeight < 16) {
      continue;
    }

    const scale = Math.min(2, 512 / Math.max(cropWidth, cropHeight));
    const canvas = getCropCanvas(cropWidth * scale, cropHeight * scale);
    const context = canvas?.getContext('2d');
    if (!canvas || !context) {
      continue;
    }
    context.drawImage(
      video,
      x0,
      y0,
      cropWidth,
      cropHeight,
      0,
      0,
      canvas.width,
      canvas.height,
    );

    let result;
    try {
      result = faceDetector.detectForVideo(canvas, nextTimestamp());
    } catch {
      continue;
    }

    for (const detection of result.detections) {
      const box = detection.boundingBox;
      if (!box) {
        continue;
      }
      const top = detection.categories.reduce(
        (best, current) => (current.score > best.score ? current : best),
        { score: 0 },
      );
      found.push({
        x: clamp01((box.originX / canvas.width) * (cropWidth / frameWidth) + x0 / frameWidth),
        y: clamp01((box.originY / canvas.height) * (cropHeight / frameHeight) + y0 / frameHeight),
        w: clamp01((box.width / canvas.width) * (cropWidth / frameWidth)),
        h: clamp01((box.height / canvas.height) * (cropHeight / frameHeight)),
        confidence: top.score,
      });
    }
  }

  return found;
}

/** Merge full-frame and crop-pass faces, dropping near-duplicates. */
export function mergeFaceBoxes(
  full: NormFaceBox[],
  crops: NormFaceBox[],
): NormFaceBox[] {
  const sorted = [...full, ...crops].sort(
    (a, b) => b.confidence - a.confidence,
  );
  const kept: NormFaceBox[] = [];
  for (const box of sorted) {
    if (kept.every((other) => faceIou(box, other) < 0.4)) {
      kept.push(box);
    }
  }
  return kept;
}

export interface RawObjectBox extends NormFaceBox {
  label: string;
}

/**
 * Merge raw person/vehicle candidates from the full frame + tile views:
 * class post-thresholds, extreme shape veto, same-label NMS, then
 * cross-kind dedup (a rider seen as both person and motorcycle keeps one
 * box — the stronger label).
 */
export function mergeDetections(candidates: RawObjectBox[]): RawObjectBox[] {
  const filtered = candidates.filter((box) => {
    if (box.w <= 0 || box.h <= 0) {
      return false;
    }
    const aspect = box.w / box.h;
    if (aspect < MIN_ASPECT || aspect > MAX_ASPECT) {
      return false;
    }
    const kind = classifyDetection(box.label);
    if (kind === 'person') {
      return box.confidence >= PERSON_MIN_CONFIDENCE;
    }
    if (kind === 'vehicle') {
      return box.confidence >= VEHICLE_MIN_CONFIDENCE;
    }
    return box.confidence >= PERSON_MIN_CONFIDENCE;
  });

  const sorted = [...filtered].sort((a, b) => b.confidence - a.confidence);
  const kept: RawObjectBox[] = [];
  for (const box of sorted) {
    let duplicate = false;
    for (const other of kept) {
      const overlap = faceIou(box, other);
      const limit = box.label === other.label ? MERGE_NMS_IOU : CROSS_KIND_IOU;
      if (overlap >= limit) {
        duplicate = true;
        break;
      }
    }
    if (!duplicate) {
      kept.push(box);
    }
  }
  return kept;
}

function collectRawCandidates(
  detection: Detection,
  frameWidth: number,
  frameHeight: number,
  out: RawObjectBox[],
): void {
  const box = detection.boundingBox;
  if (!box || detection.categories.length === 0) {
    return;
  }
  const top = detection.categories.reduce((best, current) =>
    current.score > best.score ? current : best,
  );
  out.push({
    label: top.categoryName || 'object',
    x: clamp01(box.originX / frameWidth),
    y: clamp01(box.originY / frameHeight),
    w: clamp01(box.width / frameWidth),
    h: clamp01(box.height / frameHeight),
    confidence: top.score,
  });
}

/** Reused tile canvases (one per TILE_REGIONS entry). */
const tileCanvases: (HTMLCanvasElement | null)[] = TILE_REGIONS.map(() => null);

/**
 * Run the object model on each tile region and map hits back to frame
 * coordinates. Tiles give small objects ~2x the model input resolution
 * of the full frame — the difference between detected and invisible.
 */
function collectTileCandidates(
  objects: ObjectDetector,
  video: HTMLVideoElement,
  frameWidth: number,
  frameHeight: number,
  out: RawObjectBox[],
): void {
  if (typeof document === 'undefined') {
    return;
  }
  const regions = TILE_REGIONS.slice(0, Math.max(0, tileBudget));
  regions.forEach((region, index) => {
    const sx = Math.round(region.x0 * frameWidth);
    const sw = Math.round((region.x1 - region.x0) * frameWidth);
    if (sw < 32 || frameHeight < 32) {
      return;
    }
    let canvas = tileCanvases[index];
    if (!canvas) {
      canvas = document.createElement('canvas');
      tileCanvases[index] = canvas;
    }
    canvas.width = sw;
    canvas.height = frameHeight;
    const context = canvas.getContext('2d');
    if (!context) {
      return;
    }
    context.drawImage(video, sx, 0, sw, frameHeight, 0, 0, sw, frameHeight);

    let found;
    try {
      found = objects.detectForVideo(canvas, nextTimestamp());
    } catch {
      return;
    }
    for (const detection of found.detections) {
      const box = detection.boundingBox;
      if (!box || detection.categories.length === 0) {
        continue;
      }
      const top = detection.categories.reduce((best, current) =>
        current.score > best.score ? current : best,
      );
      out.push({
        label: top.categoryName || 'object',
        x: clamp01(region.x0 + (box.originX / sw) * (region.x1 - region.x0)),
        y: clamp01(box.originY / frameHeight),
        w: clamp01((box.width / sw) * (region.x1 - region.x0)),
        h: clamp01(box.height / frameHeight),
        confidence: top.score,
      });
    }
  });
}

async function buildDetector(
  delegate: 'GPU' | 'CPU',
): Promise<VideoDetector> {
  const vision = await loadVisionModule();
  const fileset = await loadFileset(vision);
  const canvas = document.createElement('canvas');
  canvas.width = 64;
  canvas.height = 64;

  let objects: ObjectDetector | null = null;
  let objectError: unknown = null;
  let objectAsset = '';
  for (const modelAssetPath of objectModelsFor(delegate)) {
    try {
      const candidate = await vision.ObjectDetector.createFromOptions(fileset, {
        baseOptions: { modelAssetPath, delegate },
        runningMode: 'VIDEO',
        scoreThreshold: MODEL_SCORE_THRESHOLD,
        maxResults: PERSON_MAX_RESULTS,
        categoryAllowlist: TRACKED_CATEGORIES,
      });
      warmup(candidate, canvas);
      objects = candidate;
      objectAsset = modelAssetPath;
      break;
    } catch (error) {
      objectError = error;
    }
  }
  if (!objects) {
    throw objectError instanceof Error
      ? objectError
      : new Error('Object detector failed to load.');
  }
  const objectModel: 'float32' | 'int8' = objectAsset.includes('int8')
    ? 'int8'
    : 'float32';

  let faces: FaceDetector;
  let faceModel: 'full' | 'short' = 'full';
  try {
    faces = await createFaceDetector(vision, fileset, delegate, 'full');
    warmup(faces, canvas);
  } catch {
    faces = await createFaceDetector(vision, fileset, delegate, 'short');
    warmup(faces, canvas);
    faceModel = 'short';
  }

  return {
    delegate,
    faceModel,
    objectModel,
    detect(video: HTMLVideoElement): Track[] {
      const frameWidth = video.videoWidth;
      const frameHeight = video.videoHeight;
      if (frameWidth === 0 || frameHeight === 0) {
        return [];
      }

      const cycleStart = performance.now();
      const tracks: Track[] = [];
      const timestamp = nextTimestamp();
      const persons: NormFaceBox[] = [];

      const candidates: RawObjectBox[] = [];
      const found = objects.detectForVideo(video, timestamp);
      for (const detection of found.detections) {
        collectRawCandidates(detection, frameWidth, frameHeight, candidates);
      }
      if (tileBudget > 0) {
        collectTileCandidates(objects, video, frameWidth, frameHeight, candidates);
      }
      mergeDetections(candidates).forEach((item, index) => {
        tracks.push({
          id: `object-${index}`,
          label: item.label,
          kind: classifyDetection(item.label),
          x: item.x,
          y: item.y,
          w: item.w,
          h: item.h,
          confidence: item.confidence,
        });
        if (item.label === 'person') {
          persons.push(item);
        }
      });

      const fullFaces: NormFaceBox[] = [];
      const facesFound = faces.detectForVideo(video, timestamp);
      for (const detection of facesFound.detections) {
        const box = detection.boundingBox;
        if (!box) {
          continue;
        }
        const top = detection.categories.reduce(
          (best, current) => (current.score > best.score ? current : best),
          { score: 0 },
        );
        fullFaces.push({
          x: clamp01(box.originX / frameWidth),
          y: clamp01(box.originY / frameHeight),
          w: clamp01(box.width / frameWidth),
          h: clamp01(box.height / frameHeight),
          confidence: top.score,
        });
      }

      const cropFaces = detectCropFaces(faces, video, persons, cropPassBudget);
      const merged = mergeFaceBoxes(fullFaces, cropFaces);
      merged.forEach((face, index) => {
        tracks.push({
          id: `face-${index}`,
          label: 'face',
          kind: 'face',
          x: face.x,
          y: face.y,
          w: face.w,
          h: face.h,
          confidence: face.confidence,
        });
      });

      // Adaptive budget: keep cycles fast enough to follow motion.
      // People/vehicles come first — face crops shed before tile views.
      const cycleMs = performance.now() - cycleStart;
      cycleEmaMs =
        cycleEmaMs === 0 ? cycleMs : 0.2 * cycleMs + 0.8 * cycleEmaMs;
      cycleCount += 1;
      if (cycleCount % 10 === 0) {
        if (cycleEmaMs > CYCLE_SLOW_MS) {
          if (cropPassBudget > 1) {
            cropPassBudget -= 1;
          } else if (tileBudget > 0) {
            tileBudget = 0;
          }
        } else if (cycleEmaMs < CYCLE_FAST_MS) {
          if (tileBudget < TILE_REGIONS.length) {
            tileBudget = TILE_REGIONS.length;
          } else if (cropPassBudget < FACE_CROP_PASSES_MAX) {
            cropPassBudget += 1;
          }
        }
      }

      return tracks;
    },
  };
}

export function getVideoDetector(): Promise<VideoDetector> {
  if (!detectorPromise) {
    detectorPromise = (async () => {
      try {
        const detector = await buildDetector('GPU');
        console.info(
          `[tracking] detector ready (${detector.delegate}, efficientdet ${detector.objectModel}, blaze ${detector.faceModel})`,
        );
        return detector;
      } catch (error) {
        console.warn('GPU detection failed, falling back to CPU.', error);
        const detector = await buildDetector('CPU');
        console.info(
          `[tracking] detector ready (${detector.delegate}, efficientdet ${detector.objectModel}, blaze ${detector.faceModel})`,
        );
        return detector;
      }
    })().catch((error: unknown) => {
      detectorPromise = null;
      throw error;
    });
  }
  return detectorPromise;
}
