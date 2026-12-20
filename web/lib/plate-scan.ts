import type { Tensor as OrtTensor } from 'onnxruntime-web';

export interface PlateBox {
  /** Normalized 0..1 box relative to the video frame. */
  x: number;
  y: number;
  w: number;
  h: number;
  score: number;
}

export interface PlateReading extends PlateBox {
  text: string;
  textConfidence: number;
}

const SIZE = 640;
const SCORE_THRESHOLD = 0.4;
const MAX_BOXES = 10;
const MAX_OCR = 5;

type OrtModule = typeof import('onnxruntime-web');
type TesseractModule = typeof import('tesseract.js');
type OrtSession = Awaited<
  ReturnType<OrtModule['InferenceSession']['create']>
>;
type OcrWorker = Awaited<ReturnType<TesseractModule['createWorker']>>;

let ortPromise: Promise<OrtModule> | null = null;
let sessionPromise: Promise<OrtSession> | null = null;
let tesseractPromise: Promise<TesseractModule> | null = null;
let workerPromise: Promise<OcrWorker> | null = null;

function loadOrt(): Promise<OrtModule> {
  if (!ortPromise) {
    ortPromise = import('onnxruntime-web').then((ort) => {
      ort.env.wasm.wasmPaths = '/models/ort/';
      ort.env.wasm.numThreads = 1;
      return ort;
    });
  }
  return ortPromise;
}

function loadSession(): Promise<OrtSession> {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const ort = await loadOrt();
      return ort.InferenceSession.create(
        '/models/plates/plate-small-quantized.onnx',
        { executionProviders: ['wasm'] },
      );
    })().catch((error: unknown) => {
      sessionPromise = null;
      throw error;
    });
  }
  return sessionPromise;
}

function loadTesseract(): Promise<TesseractModule> {
  if (!tesseractPromise) {
    tesseractPromise = import('tesseract.js');
  }
  return tesseractPromise;
}

function loadWorker(): Promise<OcrWorker> {
  if (!workerPromise) {
    workerPromise = (async () => {
      const { createWorker, PSM } = await loadTesseract();
      let worker: OcrWorker;
      try {
        worker = await createWorker(['eng', 'nep']);
      } catch {
        worker = await createWorker('eng');
      }
      await worker.setParameters({
        tessedit_pageseg_mode: PSM.SINGLE_BLOCK,
      });
      return worker;
    })().catch((error: unknown) => {
      workerPromise = null;
      throw error;
    });
  }
  return workerPromise;
}

function clamp01(value: number): number {
  return Math.min(1, Math.max(0, value));
}

/**
 * Decode D-FINE outputs: scores (Q) and boxes (Q×4, cxcywh normalized).
 * DETR-style models are near-deduplicated, so no NMS pass is needed.
 */
export function decodePlateOutputs(
  scores: ArrayLike<number>,
  boxes: ArrayLike<number>,
  queryCount: number,
  threshold: number = SCORE_THRESHOLD,
  max: number = MAX_BOXES,
): PlateBox[] {
  const found: PlateBox[] = [];

  for (let index = 0; index < queryCount; index++) {
    const score = scores[index] ?? 0;
    if (score < threshold) {
      continue;
    }
    const cx = boxes[index * 4] ?? 0;
    const cy = boxes[index * 4 + 1] ?? 0;
    const bw = boxes[index * 4 + 2] ?? 0;
    const bh = boxes[index * 4 + 3] ?? 0;
    const w = clamp01(bw);
    const h = clamp01(bh);
    if (w < 0.005 || h < 0.005) {
      continue;
    }
    found.push({ x: clamp01(cx - bw / 2), y: clamp01(cy - bh / 2), w, h, score });
  }

  found.sort((a, b) => b.score - a.score);
  return found.slice(0, max);
}

function frameToTensor(
  ort: OrtModule,
  video: HTMLVideoElement,
): OrtTensor {
  const canvas = document.createElement('canvas');
  canvas.width = SIZE;
  canvas.height = SIZE;
  const context = canvas.getContext('2d', { willReadFrequently: true })!;
  context.drawImage(video, 0, 0, SIZE, SIZE);
  const pixels = context.getImageData(0, 0, SIZE, SIZE).data;
  const data = new Float32Array(3 * SIZE * SIZE);
  for (let index = 0; index < SIZE * SIZE; index++) {
    data[index] = pixels[index * 4] / 255;
    data[SIZE * SIZE + index] = pixels[index * 4 + 1] / 255;
    data[2 * SIZE * SIZE + index] = pixels[index * 4 + 2] / 255;
  }
  return new ort.Tensor(data, [1, 3, SIZE, SIZE]);
}

function cropPlateCanvas(
  frame: HTMLCanvasElement,
  box: PlateBox,
): HTMLCanvasElement {
  const pad = 0.12;
  const sx = Math.max(0, (box.x - box.w * pad) * frame.width);
  const sy = Math.max(0, (box.y - box.h * pad) * frame.height);
  const sw = Math.min(frame.width - sx, box.w * (1 + pad * 2) * frame.width);
  const sh = Math.min(frame.height - sy, box.h * (1 + pad * 2) * frame.height);

  const targetWidth = 400;
  const scale = targetWidth / Math.max(1, sw);
  const canvas = document.createElement('canvas');
  canvas.width = targetWidth;
  canvas.height = Math.max(1, Math.round(sh * scale));
  const context = canvas.getContext('2d')!;
  context.fillStyle = '#ffffff';
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(frame, sx, sy, sw, sh, 0, 0, canvas.width, canvas.height);
  return canvas;
}

function cleanPlateText(text: string): string {
  return text.replace(/[^A-Za-z0-9\u0900-\u097F ]+/g, ' ').replace(/\s+/g, ' ').trim();
}

/**
 * One-shot plate scan of the current video frame: detect plate boxes,
 * OCR each, and return readings with text. Slow by design (seconds) —
 * call from an explicit Scan action, not per frame.
 */
export async function scanVideoPlates(
  video: HTMLVideoElement,
  onStatus?: (status: string) => void,
): Promise<PlateReading[]> {
  if (video.videoWidth === 0 || video.readyState < 2) {
    throw new Error('No video frame available to scan.');
  }

  onStatus?.('Loading plate model…');
  const [ort, session] = await Promise.all([loadOrt(), loadSession()]);

  onStatus?.('Detecting plates…');
  const tensor = frameToTensor(ort, video);
  const output = await session.run({ pixel_values: tensor });
  const scores = output.scores.data as ArrayLike<number>;
  const boxes = output.boxes.data as ArrayLike<number>;
  const queryCount = (output.scores.dims?.[1] as number) ?? 0;
  const found = decodePlateOutputs(scores, boxes, queryCount);
  if (found.length === 0) {
    return [];
  }

  onStatus?.('Loading text reader…');
  const worker = await loadWorker();

  const frame = document.createElement('canvas');
  frame.width = video.videoWidth;
  frame.height = video.videoHeight;
  frame.getContext('2d')!.drawImage(video, 0, 0);

  const readings: PlateReading[] = [];
  for (const box of found.slice(0, MAX_OCR)) {
    onStatus?.('Reading plates…');
    const crop = cropPlateCanvas(frame, box);
    const result = await worker.recognize(crop);
    const text = cleanPlateText(result.data.text);
    readings.push({
      ...box,
      text,
      textConfidence: Math.round(result.data.confidence),
    });
  }
  return readings;
}
