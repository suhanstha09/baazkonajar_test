'use client';

import { ScanFace, Trash2, Upload, UserPlus, X } from 'lucide-react';
import { useRef, useState } from 'react';
import {
  enrollSuspect,
  removeSuspect,
  useSuspects,
} from '@/lib/face-search';
import { cn } from '@/lib/cn';
import { TRACKING_CAMERA_IP } from '@/lib/tracking-config';

export function SuspectPanel({ onClose }: { onClose: () => void }) {
  const suspects = useSuspects();
  const [name, setName] = useState('');
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const enroll = async () => {
    if (!file || busy) {
      return;
    }
    setBusy(true);
    setError(null);
    setStatus('Loading recognition models…');

    try {
      const suspect = await enrollSuspect(file, name);
      setStatus(`Enrolled ${suspect.name}. Watching ${TRACKING_CAMERA_IP}.`);
      setName('');
      setFile(null);
      if (inputRef.current) {
        inputRef.current.value = '';
      }
    } catch (error) {
      setStatus(null);
      setError(error instanceof Error ? error.message : String(error));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-navy-950/70 p-4 backdrop-blur-sm"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) {
          onClose();
        }
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Suspect watchlist"
        className="animate-fade-up flex max-h-[90dvh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-line bg-white shadow-2xl"
      >
        <header className="flex items-center justify-between gap-4 border-b border-line bg-navy-950 px-4 py-3 sm:px-5">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-white">
              <ScanFace className="h-5 w-5 text-flag-blue" />
            </div>
            <div>
              <h2 className="text-sm font-bold text-white sm:text-base">
                Suspect Watchlist
              </h2>
              <p className="text-[11px] text-blue-100/70">
                Upload a photo — {TRACKING_CAMERA_IP} alerts on match
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close watchlist"
            className="flex h-8 w-8 items-center justify-center rounded-lg border border-white/25 bg-white/10 text-white transition hover:bg-white/20"
          >
            <X className="h-4 w-4" />
          </button>
        </header>

        <div className="min-h-0 flex-1 overflow-y-auto p-4 sm:p-5">
          <div className="rounded-xl border border-line bg-slate-50 p-3">
            <p className="text-[10px] font-bold uppercase tracking-[0.18em] text-slate-500">
              Enroll suspect
            </p>
            <div className="mt-2 flex flex-col gap-2 sm:flex-row">
              <label className="flex h-9 flex-1 cursor-pointer items-center gap-2 overflow-hidden rounded-lg border border-dashed border-slate-300 bg-white px-3 text-xs text-slate-500 transition hover:border-accent/60">
                <Upload className="h-3.5 w-3.5 shrink-0" />
                <span className="truncate">
                  {file ? file.name : 'Choose a clear face photo…'}
                </span>
                <input
                  ref={inputRef}
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(event) =>
                    setFile(event.target.files?.[0] ?? null)
                  }
                />
              </label>
              <input
                value={name}
                onChange={(event) => setName(event.target.value)}
                placeholder="Name / label"
                className="h-9 rounded-lg border border-line bg-white px-3 text-xs text-slate-800 outline-none placeholder:text-slate-400 focus:border-accent/50 focus:ring-2 focus:ring-accent/15 sm:w-40"
              />
              <button
                type="button"
                onClick={() => void enroll()}
                disabled={!file || busy}
                className="inline-flex h-9 shrink-0 items-center gap-1.5 rounded-lg bg-accent px-3 text-xs font-semibold text-white shadow-sm transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <UserPlus className="h-3.5 w-3.5" />
                {busy ? 'Enrolling…' : 'Enroll'}
              </button>
            </div>
            {status ? (
              <p className="mt-2 text-[11px] font-medium text-emerald-700">
                {status}
              </p>
            ) : null}
            {error ? (
              <p className="mt-2 text-[11px] font-medium text-rose-700">
                {error}
              </p>
            ) : null}
          </div>

          <div className="mt-4">
            <p className="text-[10px] font-bold uppercase tracking-[0.18em] text-slate-500">
              Watched ({suspects.length})
            </p>
            {suspects.length === 0 ? (
              <div className="mt-2 rounded-xl border border-dashed border-line bg-slate-50/60 px-4 py-8 text-center">
                <ScanFace className="mx-auto h-8 w-8 text-slate-300" />
                <p className="mt-2 text-xs text-slate-500">
                  No suspects enrolled. Upload a photo above to start
                  matching on the {TRACKING_CAMERA_IP} feed.
                </p>
              </div>
            ) : (
              <ul className="mt-2 grid gap-2 sm:grid-cols-2">
                {suspects.map((suspect) => (
                  <li
                    key={suspect.id}
                    className="flex items-center gap-3 rounded-xl border border-line bg-white p-2.5 shadow-sm"
                  >
                    <img
                      src={suspect.photo}
                      alt={suspect.name}
                      className="h-12 w-12 shrink-0 rounded-lg border border-line object-cover"
                    />
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-xs font-bold text-slate-900">
                        {suspect.name}
                      </p>
                      <p className="mt-0.5 font-mono text-[10px] text-slate-400">
                        {new Date(suspect.enrolledAt).toLocaleDateString([], {
                          day: '2-digit',
                          month: 'short',
                          year: 'numeric',
                        })}
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => removeSuspect(suspect.id)}
                      aria-label={`Remove ${suspect.name}`}
                      title="Remove from watchlist"
                      className={cn(
                        'flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-transparent text-slate-400 transition',
                        'hover:border-rose-200 hover:bg-rose-50 hover:text-rose-600',
                      )}
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
