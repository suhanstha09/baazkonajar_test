import type { LucideIcon } from 'lucide-react';
import { Loader2 } from 'lucide-react';
import type { ReactNode } from 'react';
import { cn } from '@/lib/cn';
import { codecLabel } from '@/lib/format';

type StatusState = 'live' | 'idle' | 'error' | 'unknown';

const statusColors: Record<StatusState, string> = {
  live: 'bg-emerald-500',
  idle: 'bg-slate-400',
  error: 'bg-rose-500',
  unknown: 'bg-amber-500',
};

export function StatusDot({
  state,
  pulse = true,
}: {
  state: StatusState;
  pulse?: boolean;
}) {
  const color = statusColors[state];

  return (
    <span className="relative flex h-2 w-2 shrink-0">
      {(state === 'live' || state === 'error') && pulse ? (
        <span
          className={cn(
            'absolute inline-flex h-full w-full animate-ping rounded-full opacity-60',
            color,
          )}
        />
      ) : null}
      <span
        className={cn('relative inline-flex h-2 w-2 rounded-full', color)}
      />
    </span>
  );
}

export function EmbedBadge() {
  return (
    <span className="rounded border border-cyan-400/25 bg-cyan-400/10 px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-cyan-300 backdrop-blur">
      Embed
    </span>
  );
}

export function CodecBadge({ codec }: { codec: string }) {
  const tone =
    codec === 'h264'
      ? 'border-emerald-400/25 bg-emerald-400/10 text-emerald-300'
      : codec === 'hevc'
        ? 'border-amber-400/25 bg-amber-400/10 text-amber-300'
        : 'border-zinc-500/25 bg-zinc-500/10 text-zinc-400';

  return (
    <span
      className={cn(
        'rounded border px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider backdrop-blur',
        tone,
      )}
    >
      {codecLabel(codec)}
    </span>
  );
}

type Tone = 'default' | 'emerald' | 'amber' | 'violet' | 'cyan' | 'red';

const tileTones: Record<Tone, string> = {
  default: 'border-line bg-slate-100 text-slate-500',
  emerald: 'border-emerald-200 bg-emerald-50 text-emerald-600',
  amber: 'border-amber-200 bg-amber-50 text-amber-600',
  violet: 'border-violet-200 bg-violet-50 text-violet-600',
  cyan: 'border-accent/25 bg-accent/10 text-accent',
  red: 'border-red-200 bg-red-50 text-red-600',
};

export function StatTile({
  icon: Icon,
  label,
  value,
  hint,
  tone = 'default',
}: {
  icon: LucideIcon;
  label: string;
  value: ReactNode;
  hint: string;
  tone?: Tone;
}) {
  return (
    <div className="rounded-xl border border-line bg-panel p-4 shadow-sm">
      <div className="flex items-center justify-between gap-3">
        <span className="text-[10px] font-medium uppercase tracking-[0.16em] text-slate-500">
          {label}
        </span>
        <span
          className={cn(
            'flex h-7 w-7 items-center justify-center rounded-lg border',
            tileTones[tone],
          )}
        >
          <Icon className="h-3.5 w-3.5" />
        </span>
      </div>
      <p className="mt-2 text-2xl font-semibold tracking-tight text-slate-900">
        {value}
      </p>
      <p className="mt-0.5 text-[11px] text-slate-500">{hint}</p>
    </div>
  );
}

export function FilterChip({
  active,
  count,
  onClick,
  children,
}: {
  active: boolean;
  count?: number;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={cn(
        'inline-flex h-8 items-center gap-1.5 rounded-lg border px-2.5 text-[11px] font-medium transition',
        active
          ? 'border-accent/40 bg-accent text-white shadow-sm'
          : 'border-line bg-ink-900 text-slate-500 hover:border-slate-400 hover:text-slate-700',
      )}
    >
      {children}
      {count !== undefined ? (
        <span
          className={cn(
            'rounded px-1 font-mono text-[10px]',
            active ? 'bg-white/20 text-white' : 'bg-slate-100 text-slate-500',
          )}
        >
          {count}
        </span>
      ) : null}
    </button>
  );
}

export function EmptyState({
  icon: Icon,
  title,
  description,
  action,
}: {
  icon: LucideIcon;
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-line bg-panel px-6 py-16 text-center shadow-sm">
      <div className="flex h-12 w-12 items-center justify-center rounded-full border border-line bg-panel-raised">
        <Icon className="h-5 w-5 text-slate-400" />
      </div>
      <h3 className="mt-4 text-sm font-semibold text-slate-800">{title}</h3>
      <p className="mt-1 max-w-sm text-xs leading-relaxed text-slate-500">
        {description}
      </p>
      {action ? <div className="mt-4">{action}</div> : null}
    </div>
  );
}

export function Spinner({ className }: { className?: string }) {
  return <Loader2 className={cn('animate-spin', className)} />;
}
