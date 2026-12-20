import { useCallback, useEffect, useState } from 'react';

export type DetectionMode = 'all' | 'faces' | 'off';

const MODES: DetectionMode[] = ['all', 'faces', 'off'];

function key(cameraId: string): string {
  return `sentinel:detection:${cameraId}`;
}

const listeners = new Set<() => void>();

function emit(): void {
  for (const listener of listeners) {
    listener();
  }
}

export function getDetectionMode(
  cameraId: string,
  serverDefault: DetectionMode = 'all',
): DetectionMode {
  try {
    const raw = window.localStorage.getItem(key(cameraId));
    if (raw && (MODES as string[]).includes(raw)) {
      return raw as DetectionMode;
    }
  } catch {
    // Private mode or server render: fall through to the default.
  }
  return serverDefault;
}

export function setDetectionMode(
  cameraId: string,
  mode: DetectionMode,
): void {
  try {
    window.localStorage.setItem(key(cameraId), mode);
  } catch {
    // Private mode: state still updates for this session.
  }
  emit();
}

export function useDetectionMode(
  cameraId: string,
  serverDefault: DetectionMode = 'all',
): [DetectionMode, (mode: DetectionMode) => void] {
  const [mode, setMode] = useState<DetectionMode>(() =>
    getDetectionMode(cameraId, serverDefault),
  );

  useEffect(() => {
    setMode(getDetectionMode(cameraId, serverDefault));
    const onChange = () => setMode(getDetectionMode(cameraId, serverDefault));
    listeners.add(onChange);
    return () => {
      listeners.delete(onChange);
    };
  }, [cameraId, serverDefault]);

  const update = useCallback(
    (next: DetectionMode) => setDetectionMode(cameraId, next),
    [cameraId],
  );

  return [mode, update];
}
