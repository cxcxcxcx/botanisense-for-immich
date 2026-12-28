// "Similar photos" in the viewer: like the whole photo, or like one of the
// plants in it. The pictures on top switch between them; the results are one
// list, most similar first, with no cut-off (the last cell loads more).
import { useEffect, useRef, useState } from 'react';
import { getBboxNeighbors, getSimilarPhotos } from '../api/endpoints';
import { ApiError } from '../api/client';
import type { LibraryNeighbor } from '../api/types';
import type { DisplayDetection } from '../lib/bbox';
import { formatPct } from '../lib/format';
import { thumbUrl } from '../lib/thumb';

const FIRST = 12;
const MORE = 24;

interface Hit { id: string; src: string; title: string }
interface Found { hits: Hit[]; done: boolean }

// Results by query, so Back shows the list as long as it was left.
const cache = new Map<string, Found>();
function remember(key: string, f: Found) {
  cache.delete(key);
  cache.set(key, f);
  if (cache.size > 40) cache.delete(cache.keys().next().value!);
}

const photoHit = (n: LibraryNeighbor): Hit => ({
  id: n.asset_id,
  src: thumbUrl(n.asset_id),
  title: `${n.original_file_name ?? n.asset_id}, ${formatPct(n.similarity, 0)} similar`,
});

async function fetchHits(assetId: string, box: number | null, offset: number, k: number): Promise<Hit[]> {
  if (box == null) return (await getSimilarPhotos(assetId, k, offset)).neighbors.map(photoHit);
  const r = await getBboxNeighbors(box, k, offset);
  return r.neighbors.map(n => ({
    id: n.asset_id,
    src: n.thumb_url,
    title: `${n.common_name || n.species || n.original_file_name || 'Photo'}, ${formatPct(n.similarity, 0)} similar`,
  }));
}

interface Props {
  assetId: string;
  /** The first whole-photo results, which come with the photo's details. */
  initial: LibraryNeighbor[];
  boxes: DisplayDetection[];
  names: Map<number, string>;
  /** Detection to compare; null = the whole photo. */
  selected: number | null;
  onSelect: (id: number | null) => void;
  onOpen: (assetId: string, ids: string[]) => void;
}

export function SimilarPhotos({ assetId, initial, boxes, names, selected, onSelect, onOpen }: Props) {
  const key = `${assetId}:${selected ?? 'photo'}`;
  const read = (): Found | null =>
    cache.get(key) ?? (selected == null ? { hits: initial.map(photoHit), done: initial.length < FIRST } : null);
  const [found, setFound] = useState<Found | null>(read);
  const [shownKey, setShownKey] = useState(key);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const live = useRef(key);
  live.current = key;
  if (shownKey !== key) {
    setShownKey(key);
    setFound(read());
    setError(null);
    setBusy(false);
  }

  const load = (k: number) => {
    const have = found?.hits ?? [];
    setBusy(true);
    setError(null);
    fetchHits(assetId, selected, have.length, k)
      .then(got => {
        const seen = new Set(have.map(h => h.id));
        const next = { hits: [...have, ...got.filter(h => !seen.has(h.id))], done: got.length < k };
        remember(key, next);
        if (live.current === key) setFound(next);
      })
      .catch(e => {
        if (live.current !== key) return;
        setError(e instanceof ApiError && e.status === 404 ? 'This plant is not ready for searching yet. The next scan prepares it.' : 'Could not load similar photos.');
      })
      .finally(() => {
        if (live.current === key) setBusy(false);
      });
  };
  useEffect(() => {
    if (!found) load(FIRST);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  // Picked on the photo: its picture may be outside the visible part of the row.
  const row = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const on = row.current?.querySelector<HTMLElement>('[aria-pressed="true"]');
    if (on) row.current!.scrollTo({ left: on.offsetLeft - (row.current!.clientWidth - on.offsetWidth) / 2, behavior: 'smooth' });
  }, [selected]);

  // Named plants first, then by size (the order they come in).
  const plants = [...boxes].sort((a, b) => Number(!!nameOf(b, names)) - Number(!!nameOf(a, names)));
  const current = selected == null ? null : boxes.find(b => b.member_ids.includes(selected));
  const choice = (on: boolean) =>
    `relative h-14 w-14 shrink-0 overflow-hidden rounded-lg bg-bg-0 p-0 transition-opacity ${on ? 'ring-2 ring-accent ring-offset-2 ring-offset-bg-1' : 'opacity-65 hover:opacity-100'}`;
  const hits = found?.hits ?? [];
  // While there is more, the last picture's cell is the "Show more" button,
  // so the grid keeps whole rows and needs no extra line.
  const next = found && !found.done ? hits[hits.length - 1] : undefined;
  const shown = next ? hits.slice(0, -1) : hits;

  return (
    <section id="viewer-similar" aria-label="Similar photos" className="border-t border-line px-5 py-4">
      <h3 className="m-0 text-[14px] font-semibold text-fg">Similar photos</h3>
      {plants.length > 0 && (
        <>
          <div ref={row} role="group" aria-label="Compare by" className="no-scrollbar relative -mx-5 mt-1.5 flex gap-2.5 overflow-x-auto px-5 py-1.5">
            <button type="button" aria-pressed={selected == null} aria-label="Whole photo" title="Whole photo" className={choice(selected == null)} onClick={() => onSelect(null)}>
              <img src={thumbUrl(assetId)} alt="" className="h-full w-full object-cover" />
            </button>
            {plants.map(b => {
              const on = selected != null && b.member_ids.includes(selected);
              const label = nameOf(b, names) ?? `This ${b.label}`;
              return (
                <button key={b.id} type="button" aria-pressed={on} aria-label={label} title={label} className={choice(on)} onClick={() => onSelect(b.id)}>
                  <img src={`/api/bbox/${b.id}/thumb`} alt="" loading="lazy" className="h-full w-full object-cover" />
                </button>
              );
            })}
          </div>
          <p className="mt-1 mb-2.5 text-[12.5px] text-fg-1">
            {selected == null ? 'Like the whole photo' : `Like ${(current && nameOf(current, names)) ?? 'this plant'}`}
          </p>
        </>
      )}
      {error && <p className="my-2 text-[12.5px] text-fg-1">{error}</p>}
      {found && hits.length === 0 && !error && <p className="my-2 text-[12.5px] text-fg-1">Nothing similar in your library yet.</p>}
      <div className={`grid grid-cols-4 gap-1.5 ${plants.length > 0 ? '' : 'mt-2.5'}`}>
        {shown.map(h => (
          <button
            key={h.id}
            type="button"
            onClick={() => onOpen(h.id, hits.map(x => x.id))}
            title={h.title}
            aria-label={`Open ${h.title}`}
            className="group relative overflow-hidden rounded-md bg-bg-0 p-0"
          >
            <img src={h.src} alt="" loading="lazy" className="aspect-square w-full object-cover transition-transform group-hover:scale-[1.03]" />
          </button>
        ))}
        {next && (
          <button
            type="button"
            onClick={() => load(MORE)}
            disabled={busy}
            aria-label="Show more similar photos"
            className="group relative overflow-hidden rounded-md bg-bg-0 p-0"
          >
            <img src={next.src} alt="" loading="lazy" className="aspect-square w-full object-cover" />
            <span className="absolute inset-0 flex items-center justify-center bg-black/60 px-1 text-center text-[12.5px] font-medium leading-tight text-white transition-colors group-hover:bg-black/70">
              {busy ? 'Loading…' : 'Show more'}
            </span>
          </button>
        )}
        {busy && !found && Array.from({ length: FIRST }, (_, i) => <span key={i} className="shimmer aspect-square rounded-md bg-bg-2" />)}
      </div>
    </section>
  );
}

function nameOf(b: DisplayDetection, names: Map<number, string>): string | undefined {
  return b.member_ids.map(id => names.get(id)).find(Boolean);
}
