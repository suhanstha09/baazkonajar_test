'use client';

import { ScanFace, X } from 'lucide-react';
import { dismissAlert, useMatchAlerts } from '@/lib/face-search';

function timeAgo(time: number): string {
  const seconds = Math.max(0, Math.round((Date.now() - time) / 1000));
  if (seconds < 10) {
    return 'just now';
  }
  if (seconds < 60) {
    return `${seconds}s ago`;
  }
  return `${Math.round(seconds / 60)}m ago`;
}

export function MatchAlerts({ onOpen }: { onOpen: (cameraId: string) => void }) {
  const alerts = useMatchAlerts();

  if (alerts.length === 0) {
    return null;
  }

  return (
    <div className="pointer-events-none fixed bottom-4 right-4 z-40 flex w-80 max-w-[calc(100vw-2rem)] flex-col gap-2">
      {alerts.map((alert) => (
        <div
          key={alert.id}
          className="animate-fade-up pointer-events-auto overflow-hidden rounded-xl border border-flag-red/40 bg-white shadow-2xl"
        >
          <div className="flex items-center gap-1.5 bg-flag-red px-3 py-1.5 text-[10px] font-bold uppercase tracking-widest text-white">
            <ScanFace className="h-3.5 w-3.5" />
            Suspect sighting
          </div>
          <div className="flex items-start gap-2 px-3 py-2.5">
            <button
              type="button"
              onClick={() => onOpen(alert.cameraId)}
              title="Open camera"
              className="min-w-0 flex-1 text-left"
            >
              <p className="truncate text-xs font-bold text-slate-900">
                {alert.suspectName}
              </p>
              <p className="mt-0.5 truncate text-[11px] text-slate-500">
                {alert.cameraName} · {timeAgo(alert.time)}
              </p>
            </button>
            <button
              type="button"
              onClick={() => dismissAlert(alert.id)}
              aria-label="Dismiss alert"
              className="flex h-6 w-6 shrink-0 items-center justify-center rounded text-slate-400 transition hover:bg-slate-100 hover:text-slate-600"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      ))}
    </div>
  );
}
