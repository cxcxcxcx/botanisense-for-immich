// The grid's scroll bar: a thin rail on the right edge, labelled with years
// (or months, or score bands) at the point in the list where they start.
// Hover shows what is at that point; click or drag-and-release jumps there.
// Positions are in cards, not pixels, so it works however much of the list
// has been loaded.
import { useEffect, useMemo, useRef, useState, type PointerEvent } from 'react';
import type { ScrollIndex } from '../api/types';
import { stickyBottom } from '../hooks/useWindowedPages';

interface Props {
  index: ScrollIndex;
  /** Global index of the first visible card. */
  position: number;
  onJump: (offset: number) => void;
  /** A jump is loading. */
  busy?: boolean;
}

type Bucket = ScrollIndex['buckets'][number];

const PAD = 10; // px above/below the rail ends

function monthName(label: string, withYear = true): string {
  const [y, m] = label.split('-').map(Number);
  if (!y || !m) return label;
  return new Date(y, m - 1, 1).toLocaleDateString(undefined, withYear ? { year: 'numeric', month: 'short' } : { month: 'short' });
}

function bucketAt(buckets: Bucket[], offset: number): Bucket | null {
  let lo = 0;
  let hi = buckets.length - 1;
  let ans: Bucket | null = null;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const b = buckets[mid]!;
    if (b.start <= offset) {
      ans = b;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return ans;
}

function describe(index: ScrollIndex, offset: number): string {
  if (index.kind === 'position') return `${(offset + 1).toLocaleString()} of ${index.n.toLocaleString()}`;
  const b = bucketAt(index.buckets, offset);
  if (!b) return '';
  if (index.kind === 'month') return b.label ? monthName(b.label) : 'No date';
  if (!b.label) return 'No score';
  const lo = parseInt(b.label, 10);
  return `${lo}–${Math.min(100, lo + 10)}%`;
}

/** Rail labels: years (months when the list spans ≤ 2 years), or score bands. */
function railLabels(index: ScrollIndex): { start: number; text: string }[] {
  if (index.kind === 'pct') return index.buckets.filter(b => b.label).map(b => ({ start: b.start, text: b.label! }));
  if (index.kind !== 'month') return [];
  const dated = index.buckets.filter(b => b.label);
  const years = new Set(dated.map(b => b.label!.slice(0, 4)));
  if (years.size <= 2) {
    return dated.map((b, i) => ({
      start: b.start,
      text: i === 0 || b.label!.slice(5) === '12' || b.label!.slice(5) === '01' ? monthName(b.label!) : monthName(b.label!, false),
    }));
  }
  const out: { start: number; text: string }[] = [];
  let year = '';
  for (const b of dated) {
    const y = b.label!.slice(0, 4);
    if (y !== year) {
      out.push({ start: b.start, text: y });
      year = y;
    }
  }
  return out;
}

export function ScrollScrubber({ index, position, onJump, busy = false }: Props) {
  const railRef = useRef<HTMLDivElement | null>(null);
  const [top, setTop] = useState(0);
  const [height, setHeight] = useState(0);
  const [hoverY, setHoverY] = useState<number | null>(null);
  const [dragging, setDragging] = useState(false);
  // Read by pointerup, which can arrive before the pointerdown re-render.
  const draggingRef = useRef(false);
  const [flash, setFlash] = useState(false);
  const n = Math.max(1, index.n);

  // Sit just below the sticky bars, which move until they stick.
  useEffect(() => {
    let frame = 0;
    const update = () => {
      frame = 0;
      setTop(Math.round(stickyBottom()));
    };
    const onScroll = () => {
      if (!frame) frame = requestAnimationFrame(update);
    };
    update();
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onScroll);
    return () => {
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('resize', onScroll);
      if (frame) cancelAnimationFrame(frame);
    };
  }, []);

  useEffect(() => {
    const el = railRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setHeight(el.clientHeight));
    ro.observe(el);
    setHeight(el.clientHeight);
    return () => ro.disconnect();
  }, []);

  // Show where you are for a moment after the page scrolls.
  useEffect(() => {
    setFlash(true);
    const t = window.setTimeout(() => setFlash(false), 1100);
    return () => window.clearTimeout(t);
  }, [position]);

  const span = Math.max(1, height - 2 * PAD);
  const yOf = (offset: number) => PAD + (offset / n) * span;
  const offsetAt = (y: number) => Math.min(n - 1, Math.max(0, Math.floor(((y - PAD) / span) * n)));

  const labels = useMemo(() => {
    const kept: { y: number; text: string }[] = [];
    for (const l of railLabels(index)) {
      const y = PAD + (l.start / n) * span;
      if (kept.length && y - kept[kept.length - 1]!.y < 16) continue;
      kept.push({ y, text: l.text });
    }
    return kept;
  }, [index, n, span]);

  const localY = (e: PointerEvent<HTMLDivElement>) => e.clientY - (railRef.current?.getBoundingClientRect().top ?? 0);

  const onDown = (e: PointerEvent<HTMLDivElement>) => {
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      /* not an active pointer (synthetic event) — dragging still works inside the rail */
    }
    draggingRef.current = true;
    setDragging(true);
    setHoverY(localY(e));
  };
  const onMove = (e: PointerEvent<HTMLDivElement>) => setHoverY(localY(e));
  const onUp = (e: PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    draggingRef.current = false;
    setDragging(false);
    onJump(offsetAt(localY(e)));
    if (e.pointerType !== 'mouse') setHoverY(null);
  };

  const pointerOffset = hoverY != null ? offsetAt(hoverY) : null;
  const thumbY = dragging && hoverY != null ? hoverY : yOf(position);
  const bubble =
    pointerOffset != null
      ? { y: hoverY!, text: describe(index, pointerOffset) }
      : flash || busy
        ? { y: yOf(position), text: describe(index, position) }
        : null;

  return (
    <div
      className="group/scrub fixed right-0 bottom-[var(--nav-h)] z-20 w-9 select-none sm:w-14"
      style={{ top }}
      aria-hidden="true"
    >
      <div
        ref={railRef}
        className="relative h-full cursor-pointer touch-none"
        onPointerDown={onDown}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onPointerCancel={() => {
          draggingRef.current = false;
          setDragging(false);
          setHoverY(null);
        }}
        onPointerLeave={() => {
          if (!draggingRef.current) setHoverY(null);
        }}
      >
        <div className="absolute right-2 w-[3px] rounded-full bg-line2/60 transition-colors group-hover/scrub:bg-line2" style={{ top: PAD, bottom: PAD }} />
        {labels.map(l => (
          <div
            key={`${l.text}-${l.y}`}
            className="pointer-events-none absolute right-4 hidden -translate-y-1/2 text-[10px] tabular-nums text-fg-2 sm:block"
            style={{ top: l.y }}
          >
            {l.text}
          </div>
        ))}
        {labels.map(l => (
          <div key={`t-${l.text}-${l.y}`} className="pointer-events-none absolute right-[7px] h-px w-[9px] bg-fg-2/50" style={{ top: l.y }} />
        ))}
        <div
          className={`pointer-events-none absolute right-[3px] h-[5px] w-[13px] -translate-y-1/2 rounded-full ${busy ? 'animate-pulse' : ''} bg-accent`}
          style={{ top: thumbY }}
        />
        {bubble && bubble.text && (
          <div
            className="pointer-events-none absolute right-7 -translate-y-1/2 whitespace-nowrap rounded-md bg-bg-1 px-2 py-1 text-[12px] font-medium text-fg shadow-[0_4px_14px_rgba(0,0,0,0.45)] ring-1 ring-line2 sm:right-12"
            style={{ top: bubble.y }}
          >
            {bubble.text}
          </div>
        )}
        {hoverY != null && (
          <div className="pointer-events-none absolute right-0 left-0 h-px bg-accent/60" style={{ top: hoverY }} />
        )}
      </div>
    </div>
  );
}
