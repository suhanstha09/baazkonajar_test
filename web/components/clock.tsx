'use client';

import { useEffect, useState } from 'react';

export function Clock() {
  const [now, setNow] = useState<Date | null>(null);

  useEffect(() => {
    setNow(new Date());
    const interval = window.setInterval(() => setNow(new Date()), 1000);
    return () => window.clearInterval(interval);
  }, []);

  return (
    <span className="hidden items-center gap-2 rounded-lg border border-white/25 bg-white/10 px-2.5 py-1.5 font-mono text-[11px] tabular-nums text-white md:flex">
      <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
      {now
        ? `${now.toLocaleDateString([], {
            day: '2-digit',
            month: 'short',
            year: 'numeric',
          })} · ${now.toLocaleTimeString([], {
            hour: '2-digit',
            minute: '2-digit',
            second: '2-digit',
          })}`
        : '-- · --:--:--'}
    </span>
  );
}
