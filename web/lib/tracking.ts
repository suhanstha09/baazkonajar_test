export type TrackKind = 'person' | 'face' | 'vehicle' | 'other';

export interface Track {
  id: string;
  /** Raw category name from the detector, e.g. "person", "car", "dog". */
  label: string;
  kind: TrackKind;
  /** Normalized 0..1 box relative to the video frame. */
  x: number;
  y: number;
  w: number;
  h: number;
  confidence: number;
}

const VEHICLES = new Set([
  'bicycle',
  'car',
  'motorcycle',
  'bus',
  'truck',
  'boat',
]);

export function classifyDetection(category: string): TrackKind {
  if (category === 'person') {
    return 'person';
  }
  if (VEHICLES.has(category)) {
    return 'vehicle';
  }
  return 'other';
}
