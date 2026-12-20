import { useEffect, useState } from 'react';

export interface Suspect {
  id: string;
  name: string;
  enrolledAt: number;
  /** JPEG thumbnail data URL. */
  photo: string;
  /** 128-d face descriptor. */
  descriptor: number[];
}

export interface SuspectMatch {
  suspectId: string;
  name: string;
  distance: number;
  confidence: number;
}

export interface MatchAlert {
  id: string;
  suspectId: string;
  suspectName: string;
  cameraId: string;
  cameraName: string;
  time: number;
}

export const MATCH_THRESHOLD = 0.55;
const STORAGE_KEY = 'sentinel:suspects';
const ALERT_DEDUPE_MS = 90_000;
const MAX_ALERTS = 5;

const suspectListeners = new Set<() => void>();
const alertListeners = new Set<() => void>();

let alerts: MatchAlert[] = [];
const lastReported = new Map<string, number>();

function emit(target: Set<() => void>): void {
  for (const listener of target) {
    listener();
  }
}

export function euclideanDistance(
  a: ArrayLike<number>,
  b: ArrayLike<number>,
): number {
  let sum = 0;
  const length = Math.min(a.length, b.length);
  for (let index = 0; index < length; index++) {
    const diff = a[index] - b[index];
    sum += diff * diff;
  }
  return Math.sqrt(sum);
}

function toConfidence(distance: number): number {
  return Math.min(99, Math.max(1, Math.round((1 - distance) * 100)));
}

export function matchDescriptor(
  descriptor: ArrayLike<number>,
  suspects: Suspect[],
  threshold: number = MATCH_THRESHOLD,
): SuspectMatch | null {
  let best: SuspectMatch | null = null;
  for (const suspect of suspects) {
    const distance = euclideanDistance(descriptor, suspect.descriptor);
    if (distance <= threshold && (!best || distance < best.distance)) {
      best = {
        suspectId: suspect.id,
        name: suspect.name,
        distance,
        confidence: toConfidence(distance),
      };
    }
  }
  return best;
}

export function listSuspects(): Suspect[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) {
      return [];
    }
    const parsed = JSON.parse(raw) as Suspect[];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveSuspects(suspects: Suspect[]): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(suspects));
  } catch {
    // Private mode: keep them for this session only.
  }
  emit(suspectListeners);
}

export function useSuspects(): Suspect[] {
  const [suspects, setSuspects] = useState<Suspect[]>(() => listSuspects());

  useEffect(() => {
    setSuspects(listSuspects());
    const onChange = () => setSuspects(listSuspects());
    suspectListeners.add(onChange);
    return () => {
      suspectListeners.delete(onChange);
    };
  }, []);

  return suspects;
}

export function removeSuspect(id: string): void {
  saveSuspects(listSuspects().filter((suspect) => suspect.id !== id));
}

type FaceApiModule = typeof import('face-api.js');

let faceApiPromise: Promise<FaceApiModule> | null = null;
let modelsPromise: Promise<void> | null = null;

function loadFaceApi(): Promise<FaceApiModule> {
  if (!faceApiPromise) {
    faceApiPromise = import('face-api.js');
  }
  return faceApiPromise;
}

export function ensureRecognitionModels(): Promise<void> {
  if (!modelsPromise) {
    modelsPromise = (async () => {
      const faceapi = await loadFaceApi();
      const uri = '/models/face-api';
      await faceapi.nets.tinyFaceDetector.loadFromUri(uri);
      await faceapi.nets.faceLandmark68Net.loadFromUri(uri);
      await faceapi.nets.faceRecognitionNet.loadFromUri(uri);
    })().catch((error: unknown) => {
      modelsPromise = null;
      throw error;
    });
  }
  return modelsPromise;
}

function thumbnail(source: HTMLImageElement, size = 192): string {
  const scale = Math.min(1, size / Math.max(source.width, source.height));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(source.width * scale));
  canvas.height = Math.max(1, Math.round(source.height * scale));
  canvas
    .getContext('2d')!
    .drawImage(source, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL('image/jpeg', 0.8);
}

function storeSuspect(
  name: string,
  photo: string,
  descriptor: ArrayLike<number>,
): Suspect {
  const suspect: Suspect = {
    id: `suspect-${Date.now().toString(36)}-${Math.floor(Math.random() * 1e6).toString(36)}`,
    name: name.trim() || 'Unnamed suspect',
    enrolledAt: Date.now(),
    photo,
    descriptor: Array.from(descriptor),
  };

  const suspects = listSuspects();
  suspects.push(suspect);
  saveSuspects(suspects);
  return suspect;
}

export async function enrollSuspect(
  file: File,
  name: string,
): Promise<Suspect> {
  const faceapi = await loadFaceApi();
  await ensureRecognitionModels();

  const image = await faceapi.bufferToImage(file);
  const result = await faceapi
    .detectSingleFace(
      image,
      new faceapi.TinyFaceDetectorOptions({
        inputSize: 512,
        scoreThreshold: 0.4,
      }),
    )
    .withFaceLandmarks()
    .withFaceDescriptor();

  if (!result) {
    throw new Error('No face found in that photo. Try a clearer picture.');
  }

  return storeSuspect(name, thumbnail(image), result.descriptor);
}

/** Enroll directly from a tracked face box in live video. */
export async function enrollFaceBox(
  video: HTMLVideoElement,
  box: { x: number; y: number; w: number; h: number },
  name: string,
): Promise<Suspect> {
  const faceapi = await loadFaceApi();
  await ensureRecognitionModels();

  const frameWidth = video.videoWidth;
  const frameHeight = video.videoHeight;
  if (frameWidth === 0 || frameHeight === 0) {
    throw new Error('Video frame not available.');
  }

  const pad = 0.3;
  const sx = Math.max(0, box.x - box.w * pad) * frameWidth;
  const sy = Math.max(0, box.y - box.h * pad) * frameHeight;
  const sw = Math.min(frameWidth - sx, box.w * (1 + pad * 2) * frameWidth);
  const sh = Math.min(frameHeight - sy, box.h * (1 + pad * 2) * frameHeight);
  if (sw < 16 || sh < 16) {
    throw new Error('Face too small to enroll. Zoom the camera first.');
  }

  const canvas = document.createElement('canvas');
  const scale = Math.min(2, 320 / Math.max(sw, sh));
  canvas.width = Math.max(1, Math.round(sw * scale));
  canvas.height = Math.max(1, Math.round(sh * scale));
  canvas
    .getContext('2d')!
    .drawImage(video, sx, sy, sw, sh, 0, 0, canvas.width, canvas.height);

  const result = await faceapi
    .detectSingleFace(
      canvas,
      new faceapi.TinyFaceDetectorOptions({
        inputSize: 320,
        scoreThreshold: 0.3,
      }),
    )
    .withFaceLandmarks()
    .withFaceDescriptor();

  if (!result) {
    throw new Error('Could not lock onto that face. Try again.');
  }

  return storeSuspect(
    name,
    canvas.toDataURL('image/jpeg', 0.85),
    result.descriptor,
  );
}

/** Compute a descriptor for a face crop canvas. Null when no face found. */
export async function describeFaceCanvas(
  canvas: HTMLCanvasElement,
): Promise<Float32Array | null> {
  const faceapi = await loadFaceApi();
  await ensureRecognitionModels();

  const result = await faceapi
    .detectSingleFace(
      canvas,
      new faceapi.TinyFaceDetectorOptions({
        inputSize: 256,
        scoreThreshold: 0.4,
      }),
    )
    .withFaceLandmarks()
    .withFaceDescriptor();

  return result ? result.descriptor : null;
}

/**
 * Crop a normalized face box from a playing video into a small canvas,
 * expanded slightly so landmarks have context.
 */
export function cropFaceCanvas(
  video: HTMLVideoElement,
  box: { x: number; y: number; w: number; h: number },
  size = 160,
): HTMLCanvasElement | null {
  const frameWidth = video.videoWidth;
  const frameHeight = video.videoHeight;
  if (frameWidth === 0 || frameHeight === 0) {
    return null;
  }

  const padX = box.w * 0.25;
  const padY = box.h * 0.25;
  const sx = Math.max(0, (box.x - padX) * frameWidth);
  const sy = Math.max(0, (box.y - padY) * frameHeight);
  const sw = Math.min(frameWidth - sx, (box.w + padX * 2) * frameWidth);
  const sh = Math.min(frameHeight - sy, (box.h + padY * 2) * frameHeight);
  if (sw < 8 || sh < 8) {
    return null;
  }

  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  canvas
    .getContext('2d')!
    .drawImage(video, sx, sy, sw, sh, 0, 0, size, size);
  return canvas;
}

export function reportMatch(
  cameraId: string,
  cameraName: string,
  match: SuspectMatch,
): void {
  const dedupeKey = `${match.suspectId}:${cameraId}`;
  const now = Date.now();
  if (now - (lastReported.get(dedupeKey) ?? 0) < ALERT_DEDUPE_MS) {
    return;
  }
  lastReported.set(dedupeKey, now);

  alerts = [
    {
      id: `alert-${now.toString(36)}-${Math.floor(Math.random() * 1e6).toString(36)}`,
      suspectId: match.suspectId,
      suspectName: match.name,
      cameraId,
      cameraName,
      time: now,
    },
    ...alerts,
  ].slice(0, MAX_ALERTS);
  emit(alertListeners);
}

export function useMatchAlerts(): MatchAlert[] {
  const [current, setCurrent] = useState<MatchAlert[]>(() => alerts);

  useEffect(() => {
    const onChange = () => setCurrent([...alerts]);
    alertListeners.add(onChange);
    return () => {
      alertListeners.delete(onChange);
    };
  }, []);

  return current;
}

export function dismissAlert(id: string): void {
  alerts = alerts.filter((alert) => alert.id !== id);
  emit(alertListeners);
}
