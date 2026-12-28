// Top of the Plants page: what you tend to photograph at this time of year,
// then the plant photos from around this day in earlier years. Both come
// from the library's own dates; either part hides when there is nothing.
import { useEffect, useRef, useState } from 'react';
import { getHome } from '../api/endpoints';
import type { HomeResponse } from '../api/types';
import { useViewer } from '../hooks/useViewer';
import { framed, localDate, seasonLabel } from '../lib/photo';
import { SkimImage } from './SkimImage';

// Kept across tab switches so coming back to Plants is instant.
let cached: HomeResponse | null = null;

interface Props {
  onOpenPlant: (clusterId: number) => void;
}

function Arrow({ left = false }: { left?: boolean }) {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d={left ? 'M15 18l-6-6 6-6' : 'M9 18l6-6-6-6'} />
    </svg>
  );
}

export function HomeHighlights({ onOpenPlant }: Props) {
  const today = localDate();
  const [data, setData] = useState<HomeResponse | null>(cached);
  const viewer = useViewer();
  const strip = useRef<HTMLDivElement>(null);
  const [edges, setEdges] = useState({ left: false, right: false });

  useEffect(() => {
    let cancelled = false;
    getHome(today)
      .then(r => {
        cached = r;
        if (!cancelled) setData(r);
      })
      .catch(() => { /* the plant list below still works */ });
    return () => { cancelled = true; };
  }, [today]);

  const memories = data?.memories ?? [];
  useEffect(() => {
    const el = strip.current;
    if (!el) return;
    const update = () =>
      setEdges({ left: el.scrollLeft > 4, right: el.scrollLeft + el.clientWidth < el.scrollWidth - 4 });
    update();
    el.addEventListener('scroll', update, { passive: true });
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => {
      el.removeEventListener('scroll', update);
      ro.disconnect();
    };
  }, [memories.length]);

  // Hold the space while loading, so the plant list doesn't jump down.
  if (!data) return <div className="h-[60vh]" aria-hidden="true" />;
  if (data.stats.n_photos === 0) return null;
  const { season } = data;
  const lead = season[0];
  const scrollBy = (dir: 1 | -1) =>
    strip.current?.scrollBy({ left: dir * strip.current.clientWidth * 0.8, behavior: 'smooth' });
  const arrowBtn = 'hidden h-9 w-9 items-center justify-center rounded-full bg-bg-2 text-fg-0 hover:text-fg disabled:opacity-30 sm:flex';

  return (
    <div className="px-3 pt-4 sm:px-6 sm:pt-5">
      <section aria-label="In season">
        <h1 className="page-title">{lead ? seasonLabel() : 'Your plants'}</h1>
        <p className="mt-1 mb-3.5 text-[14px] leading-relaxed text-fg-1">
          {lead ? 'The plants you photograph more at this time of year than at any other.' : 'Every plant found in your photo library.'}
        </p>
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-6">
        {season.slice(0, 6).map((s, i) => {
          const big = i === 0;
          // Six columns fit two big tiles and four small ones.
          const wide = i === 1 && season.length >= 6;
          return (
            <button
              key={s.cluster_id}
              type="button"
              onClick={() => onOpenPlant(s.cluster_id)}
              title={`${s.n_season} of ${s.n_total} photos were taken around this time of year, in ${s.n_years} different years`}
              className={`group relative overflow-hidden rounded-xl bg-bg-2 text-left ${big ? 'col-span-2 aspect-[4/3] sm:row-span-2 sm:aspect-square' : `aspect-square ${wide ? 'lg:col-span-2 lg:row-span-2' : ''} ${i === 5 ? 'max-lg:hidden' : ''}`}`}
            >
              <span className="absolute inset-0 block transition-transform duration-500 ease-out group-hover:scale-[1.03] motion-reduce:transition-none">
                <SkimImage cover={framed(s.cover, big || wide ? 1100 : 500)} fallback={s.name.charAt(0)} />
              </span>
              <span className="tile-scrim" />
              <span className={`pointer-events-none absolute inset-x-0 bottom-0 text-white ${big ? 'p-5' : 'p-3'}`}>
                <span className={`block font-semibold leading-tight ${big ? 'text-[19px]' : `truncate text-[14px] ${wide ? 'lg:text-[19px]' : ''}`}`}>{s.name}</span>
                <span className={`mt-0.5 block text-white/80 ${big ? 'text-[13.5px]' : 'text-[12px]'}`}>
                  {s.n_season} photos{big ? ` around now, over ${s.n_years} years` : ''}
                </span>
              </span>
            </button>
          );
        })}
        </div>
      </section>

      {memories.length > 0 && (
        <section aria-label="Around this day" className="mt-10">
          {/* As tall as the arrows, which appear a moment later. */}
          <div className="mb-3 flex min-h-9 items-center gap-2">
            <h2 className="section-title flex-1">Around this day</h2>
            {(edges.left || edges.right) && (
              <>
                <button type="button" className={arrowBtn} disabled={!edges.left} onClick={() => scrollBy(-1)} aria-label="Later years"><Arrow left /></button>
                <button type="button" className={arrowBtn} disabled={!edges.right} onClick={() => scrollBy(1)} aria-label="Earlier years"><Arrow /></button>
              </>
            )}
          </div>
          <div ref={strip} className="no-scrollbar -mx-3 flex snap-x scroll-px-3 gap-2 overflow-x-auto px-3 sm:-mx-6 sm:scroll-px-6 sm:px-6">
            {memories.map(m => {
              const photos = m.photos.map(p => framed(p, 384));
              const cover = photos[0];
              if (!cover) return null;
              return (
                <button
                  key={m.year}
                  type="button"
                  onClick={() => viewer.open(m.photos[0]!.asset_id, m.photos.map(p => p.asset_id))}
                  className="group relative h-[230px] w-[168px] shrink-0 snap-start overflow-hidden rounded-xl bg-bg-2 text-left sm:h-[270px] sm:w-[200px]"
                >
                  <SkimImage cover={cover} load={() => photos} fallback={String(m.year)} />
                  <span className="tile-scrim" />
                  <span className="pointer-events-none absolute inset-x-0 bottom-0 p-3.5 text-white">
                    <span className="block text-[17px] font-semibold leading-none">{m.year}</span>
                    <span className="mt-1.5 block text-[12px] text-white/80">
                      {m.count.toLocaleString()} photo{m.count === 1 ? '' : 's'}
                    </span>
                  </span>
                </button>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
}
