'use client';

import { useEffect, useRef, useState, type RefObject } from 'react';
import type { PlateReading } from '@/lib/plate-scan';

export function PlateOverlay({
  readings,
  videoRef,
}: {
  readings: PlateReading[];
  videoRef: RefObject<HTMLVideoElement | null>;
}) {
  const [frame, setFrame] = useState({ w: 0, h: 0 });
  const rootRef = useRef<HTMLDivElement>(null);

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

  const video = videoRef.current;
  const videoWidth = video?.videoWidth ?? 0;
  const videoHeight = video?.videoHeight ?? 0;
  const scale =
    videoWidth > 0 && frame.w > 0
      ? Math.min(frame.w / videoWidth, frame.h / videoHeight)
      : 0;
  const drawnWidth = videoWidth * scale;
  const drawnHeight = videoHeight * scale;
  const offsetX = (frame.w - drawnWidth) / 2;
  const offsetY = (frame.h - drawnHeight) / 2;

  if (scale <= 0) {
    return null;
  }

  return (
    <div
      ref={rootRef}
      aria-hidden
      className="pointer-events-none absolute inset-0 overflow-hidden"
    >
      {readings.map((reading, index) => {
        const left = offsetX + reading.x * drawnWidth;
        const top = offsetY + reading.y * drawnHeight;
        return (
          <div
            key={`${reading.x.toFixed(3)}-${reading.y.toFixed(3)}-${index}`}
            className="absolute rounded-[2px] border-2 border-violet-400 shadow-[0_0_10px_rgba(167,139,250,0.6)]"
            style={{
              left,
              top,
              width: reading.w * drawnWidth,
              height: reading.h * drawnHeight,
            }}
          >
            <span
              className={`absolute left-0 whitespace-nowrap rounded bg-violet-500 px-1 font-mono text-[10px] font-bold leading-[16px] text-white ${
                top < 20 ? 'top-0' : '-top-[17px]'
              }`}
            >
              {reading.text || `plate ${Math.round(reading.score * 100)}%`}
              {reading.text ? ` · ${reading.textConfidence}%` : ''}
            </span>
          </div>
        );
      })}
    </div>
  );
}
