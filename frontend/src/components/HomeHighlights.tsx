// Top of the Browse page: what you tend to photograph at this time of year,
// then the plant photos from around this day in earlier years. Both come
// from the library's own dates; either part hides when there is nothing.
import { useEffect, useRef, useState } from 'react';
import { getHome } from '../api/endpoints';
import type { HomeResponse } from '../api/types';
import { useApp } from '../state/AppContext';
import { framed, localDate, seasonLabel } from '../lib/photo';
import { SkimImage } from './SkimImage';

// Kept across tab switches so coming back to Browse is instant.
let cached: HomeResponse | null = null;

interface Props {
  onOpenPlant: (clusterId: number) => void;
  onOpenAll: () => void;
}

function Arrow({ left = false }: { left?: boolean }) {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d={left ? 'M15 18l-6-6 6-6' : 'M9 18l6-6-6-6'} />
    </svg>
  );
}

export function HomeHighlights({ onOpenPlant, onOpenAll }: Props) {
  const today = localDate();
  const [data, setData] = useState<HomeResponse | null>(cached);
  const { dispatch } = useApp();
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
  const { season, stats } = data;
  const [lead, ...rest] = season;
  const scrollBy = (dir: 1 | -1) =>
    strip.current?.scrollBy({ left: dir * strip.current.clientWidth * 0.8, behavior: 'smooth' });
  const arrowBtn = 'hidden h-9 w-9 items-center justify-center rounded-full bg-bg-2 text-fg-0 hover:text-fg disabled:opacity-30 sm:flex';

  return (
    <div className="px-3 pt-4 sm:px-6 sm:pt-5">
      <section aria-label="In season" className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-6">
        <div className="col-span-2 flex flex-col justify-end pt-2 pb-4 sm:row-span-2 sm:pr-8 sm:pb-2">
          <h1 className="page-title text-[2.9rem] sm:text-[clamp(2.8rem,5vw,5rem)]">{lead ? seasonLabel() : 'Your plants'}</h1>
          <p className="mt-3 mb-0 max-w-[34ch] text-[15px] leading-relaxed text-fg-0 sm:text-[16px]">
            {lead ? 'The plants you photograph more at this time of year than at any other.' : 'Every plant found in your photo library.'}
          </p>
          <div className="mt-5">
            <button
              type="button"
              onClick={onOpenAll}
              className="rounded-full bg-accent-dark px-5 py-2.5 text-[14px] font-medium text-white transition-colors hover:bg-accent-hover"
            >
              See all photos
            </button>
          </div>
          <p className="mt-4 mb-0 hidden text-[13px] text-fg-2 sm:block">
            {stats.first_year && stats.first_year !== stats.last_year ? `Your plant photos, ${stats.first_year} to ${stats.last_year}` : ''}
          </p>
        </div>
        {lead && [lead, ...rest.slice(0, 4)].map((s, i) => {
          const big = i === 0;
          return (
            <button
              key={s.cluster_id}
              type="button"
              onClick={() => onOpenPlant(s.cluster_id)}
              title={`${s.n_season} of ${s.n_total} photos were taken around this time of year, in ${s.n_years} different years`}
              className={`group relative overflow-hidden rounded-xl bg-bg-2 text-left ${big ? 'col-span-2 aspect-[4/3] sm:row-span-2 sm:aspect-square' : `aspect-square ${i > 2 ? 'sm:max-lg:hidden' : ''}`}`}
            >
              <span className="absolute inset-0 block transition-transform duration-500 ease-out group-hover:scale-[1.03] motion-reduce:transition-none">
                <SkimImage cover={framed(s.cover, big ? 1100 : 500)} fallback={s.name.charAt(0)} />
              </span>
              <span className="tile-scrim" />
              <span className={`pointer-events-none absolute inset-x-0 bottom-0 text-white ${big ? 'p-5' : 'p-3'}`}>
                <span className={`block font-display font-semibold leading-tight ${big ? 'text-[30px]' : 'truncate text-[17px]'}`}>{s.name}</span>
                <span className={`mt-0.5 block text-white/80 ${big ? 'text-[13.5px]' : 'text-[12px]'}`}>
                  {s.n_season} photos{big ? ` around now, over ${s.n_years} years` : ''}
                </span>
              </span>
            </button>
          );
        })}
      </section>

      {memories.length > 0 && (
        <section aria-label="Around this day" className="mt-10">
          <div className="mb-3 flex items-center gap-2">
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
                  onClick={() => dispatch({ type: 'OPEN_MODAL', assetId: m.photos[0]!.asset_id, siblings: m.photos.map(p => p.asset_id) })}
                  className="group relative h-[230px] w-[168px] shrink-0 snap-start overflow-hidden rounded-xl bg-bg-2 text-left sm:h-[270px] sm:w-[200px]"
                >
                  <SkimImage cover={cover} load={() => photos} fallback={String(m.year)} />
                  <span className="tile-scrim" />
                  <span className="pointer-events-none absolute inset-x-0 bottom-0 p-3.5 text-white">
                    <span className="block font-display text-[27px] font-semibold leading-none">{m.year}</span>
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
