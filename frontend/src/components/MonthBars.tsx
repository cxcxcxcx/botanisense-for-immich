// Photos per calendar month, January to December (all years together).
import { useState } from 'react';

const NAMES = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];

/** "March", or "March and April" when the runner-up is close behind. */
export function peakMonths(months: number[]): string {
  const order = months.map((n, i) => ({ n, i })).filter(m => m.n > 0).sort((a, b) => b.n - a.n);
  const [first, second] = order;
  if (!first) return '';
  const adjacent = second && [1, 11].includes(Math.abs(second.i - first.i));
  if (!second || !adjacent || second.n < first.n * 0.6) return NAMES[first.i]!;
  const [a, b] = (first.i + 1) % 12 === second.i ? [first, second] : [second, first];
  return `${NAMES[a.i]} and ${NAMES[b.i]}`;
}

export function MonthBars({ months }: { months: number[] }) {
  const [hover, setHover] = useState<number | null>(null);
  const max = Math.max(1, ...months);
  const peak = months.indexOf(max);
  const now = new Date().getMonth();
  const shown = hover ?? peak;
  return (
    <figure className="m-0" aria-label="Photos per month">
      <div className="flex h-[92px] items-end gap-[3px] border-b border-line2" onPointerLeave={() => setHover(null)}>
        {months.map((n, i) => (
          <div key={i} className="relative flex h-full flex-1 items-end" onPointerEnter={() => setHover(i)} title={`${NAMES[i]}: ${n.toLocaleString()} photos`}>
            {i === shown && n > 0 && (
              <span
                className="absolute left-1/2 -translate-x-1/2 text-[12px] font-medium tabular-nums text-fg"
                style={{ bottom: `calc(${(n / max) * 74}% + 4px)` }}
              >
                {n.toLocaleString()}
              </span>
            )}
            <div
              className={`w-full rounded-t-[4px] bg-accent transition-opacity ${hover != null && hover !== i ? 'opacity-45' : ''}`}
              style={{ height: n > 0 ? `max(3px, ${(n / max) * 74}%)` : 0 }}
            />
          </div>
        ))}
      </div>
      <div className="mt-1.5 flex gap-[3px]" aria-hidden="true">
        {NAMES.map((m, i) => (
          <span key={m} className={`flex-1 text-center text-[11.5px] ${i === now ? 'font-semibold text-fg' : 'text-fg-1'}`} title={i === now ? 'This month' : undefined}>
            {m.charAt(0)}
          </span>
        ))}
      </div>
      <figcaption className="sr-only">{months.map((n, i) => `${NAMES[i]} ${n}`).join(', ')}</figcaption>
    </figure>
  );
}
