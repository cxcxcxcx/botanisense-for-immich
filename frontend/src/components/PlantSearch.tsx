// Find a plant from anywhere: the header's search button (or "/") opens a
// palette over the current page. Matches plant groups by name, common name
// and latin name, then species and genera the model saw in the library.
import { useEffect, useMemo, useRef, useState } from 'react';
import { getBboxClusters, getResults } from '../api/endpoints';
import type { BboxClusterSummary, TaxonomyEntry } from '../api/types';
import { useUrlFilters } from '../hooks/useUrlFilters';
import { navigate } from '../hooks/useRoute';
import { matchRank } from '../lib/search';
import { thumbUrl } from '../lib/thumb';
import type { Filters } from '../state/AppContext';

interface Hit {
  key: string;
  title: string;
  sub: string;
  count: number;
  img: string | null;
  italic: boolean;
  filters: Partial<Filters>;
}

export function SearchIcon({ size = 16 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <circle cx="11" cy="11" r="7" />
      <path d="m21 21-4.3-4.3" />
    </svg>
  );
}

export function PlantSearch() {
  const [open, setOpen] = useState(false);
  const [q, setQ] = useState('');
  const [active, setActive] = useState(0);
  const [groups, setGroups] = useState<BboxClusterSummary[] | null>(null);
  const [taxa, setTaxa] = useState<{ species: TaxonomyEntry[]; genus: TaxonomyEntry[] } | null>(null);
  const [failed, setFailed] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  const input = useRef<HTMLInputElement>(null);
  const setFilters = useUrlFilters();

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const chord = (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k';
      const slash = e.key === '/' && !e.ctrlKey && !e.metaKey && !e.altKey;
      if (!chord && !slash) return;
      if ((e.target as HTMLElement | null)?.closest('input, textarea, select, [contenteditable="true"]')) return;
      if (document.querySelector('dialog[open]')) return;
      e.preventDefault();
      setOpen(true);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  useEffect(() => {
    const d = dialog.current;
    if (!d) return;
    if (open && !d.open) {
      d.showModal();
      input.current?.select();
    }
    if (!open && d.open) d.close();
  }, [open]);

  // Names load on first open; the species list is large, so not before.
  useEffect(() => {
    if (!open || groups) return;
    getBboxClusters().then(r => setGroups(r.clusters)).catch(() => setFailed(true));
    getResults({ page: 0, page_size: 1, include_taxonomy: true })
      .then(r => setTaxa({ species: r.taxonomy?.species ?? [], genus: r.taxonomy?.genus ?? [] }))
      .catch(() => { /* groups alone still work */ });
  }, [open, groups]);

  const sections = useMemo(() => {
    const needle = q.trim().toLowerCase();
    const named = (groups ?? []).filter(g => g.name !== 'Mixed');
    const groupHit = (g: BboxClusterSummary): Hit => {
      const common = g.top_species[0]?.common_name;
      const latin = g.top_species[0]?.species;
      return {
        key: `g${g.cluster_id}`,
        title: g.name,
        sub: (common && common !== g.name ? common : latin) ?? '',
        count: g.n_assets,
        img: g.sample_thumb_url,
        italic: g.top_genus.some(t => g.name.startsWith(t.genus)),
        filters: { group_by: 'cluster', cluster_id: g.cluster_id, page: 0 },
      };
    };
    if (!needle) return [{ title: 'Most photographed', hits: named.slice(0, 8).map(groupHit) }];
    const best = <T,>(rows: T[], score: (t: T) => number, n: (t: T) => number, limit: number) =>
      rows
        .map(t => ({ t, s: score(t) }))
        .filter(x => x.s < 9)
        .sort((a, b) => a.s - b.s || n(b.t) - n(a.t))
        .slice(0, limit)
        .map(x => x.t);
    const groupHits = best(
      named,
      g => Math.min(
        matchRank(g.name, needle),
        // The main species counts like the name; the others a little less.
        ...g.top_species.flatMap((s, i) => [matchRank(s.common_name, needle), matchRank(s.species, needle)].map(r => (r < 9 && i > 0 ? r + 0.5 : r))),
        ...g.top_genus.map(s => matchRank(s.genus, needle)).map(r => (r < 9 ? r + 0.5 : 9)),
      ),
      g => g.n_assets,
      8,
    ).map(groupHit);
    const taxon = (kind: 'species' | 'genus', limit: number) =>
      best(taxa?.[kind] ?? [], t => matchRank(t.name, needle), t => t.n, limit).map(
        (t): Hit => ({
          key: `${kind}${t.name}`,
          title: t.name,
          sub: kind === 'genus' ? 'Genus' : 'Species',
          count: t.n,
          img: t.sample_asset_id ? thumbUrl(t.sample_asset_id) : null,
          italic: true,
          filters: { group_by: kind, [kind]: t.name, page: 0 },
        }),
      );
    return [
      { title: 'Your plants', hits: groupHits },
      { title: 'Identified in single photos', hits: [...taxon('genus', 2), ...taxon('species', 6)] },
    ].filter(s => s.hits.length > 0);
  }, [q, groups, taxa]);
  const flat = sections.flatMap(s => s.hits);

  const go = (h: Hit) => {
    setOpen(false);
    setFilters(h.filters);
    navigate('browse-content');
    window.scrollTo(0, 0);
  };

  return (
    <>
      <button
        type="button"
        onClick={() => setOpen(true)}
        aria-label="Search plants"
        className="flex h-9 w-9 items-center justify-center gap-2 rounded-full text-[13px] text-fg-1 transition-colors hover:bg-bg-2 hover:text-fg md:w-56 md:justify-start md:bg-bg-2 md:px-3.5 lg:w-72"
      >
        <SearchIcon />
        <span className="hidden md:inline">Search plants</span>
        <kbd className="ml-auto hidden font-sans text-[11px] text-fg-2 md:inline">/</kbd>
      </button>
      <dialog
        ref={dialog}
        aria-label="Search plants"
        onClose={() => setOpen(false)}
        onClick={e => e.target === dialog.current && setOpen(false)}
        className="mx-auto mt-[max(8px,8vh)] mb-0 w-[min(94vw,620px)] max-w-none overflow-hidden rounded-2xl border border-line2 bg-bg-1 p-0 text-fg shadow-2xl"
      >
        <div className="flex items-center gap-3 border-b border-line px-4">
          <span className="text-fg-2"><SearchIcon size={18} /></span>
          <input
            ref={input}
            value={q}
            onChange={e => {
              setQ(e.target.value);
              setActive(0);
            }}
            onKeyDown={e => {
              if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
                e.preventDefault();
                const n = flat.length;
                if (n) setActive(a => (a + (e.key === 'ArrowDown' ? 1 : n - 1)) % n);
              }
              if (e.key === 'Enter' && flat[active]) go(flat[active]!);
            }}
            placeholder="Rose, Acer palmatum, cactus…"
            aria-label="Plant name"
            autoComplete="off"
            className="h-14 min-w-0 flex-1 bg-transparent text-[16px] text-fg placeholder:text-fg-2 focus:outline-none"
          />
          <button type="button" onClick={() => setOpen(false)} className="text-[12.5px] text-fg-2 hover:text-fg">
            Close
          </button>
        </div>
        <div className="max-h-[min(64vh,560px)] overflow-y-auto p-2">
          {!groups && !failed && <p className="m-0 px-3 py-6 text-[13px] text-fg-1">Loading names…</p>}
          {failed && <p className="m-0 px-3 py-6 text-[13px] text-fg-1">Could not load the plant list. Check that the server is running, then reopen search.</p>}
          {groups && flat.length === 0 && (
            <p className="m-0 px-3 py-6 text-[13px] text-fg-1">
              {q.trim() ? <>Nothing in your library is named “{q.trim()}”.</> : 'No plants yet. Run the pipeline first.'}
            </p>
          )}
          {sections.map(s => (
            <section key={s.title}>
              <h3 className="m-0 px-3 pt-3 pb-1.5 text-[12px] font-medium text-fg-2">{s.title}</h3>
              {s.hits.map(h => {
                const i = flat.indexOf(h);
                return (
                  <button
                    key={h.key}
                    type="button"
                    ref={el => {
                      if (i === active) el?.scrollIntoView({ block: 'nearest' });
                    }}
                    onClick={() => go(h)}
                    onMouseMove={() => active !== i && setActive(i)}
                    className={`flex w-full items-center gap-3 rounded-xl px-3 py-2 text-left ${i === active ? 'bg-bg-2' : ''}`}
                  >
                    {h.img ? (
                      <img src={h.img} alt="" loading="lazy" className="h-11 w-11 shrink-0 rounded-lg bg-bg-2 object-cover" />
                    ) : (
                      <span className="h-11 w-11 shrink-0 rounded-lg bg-bg-2" />
                    )}
                    <span className="min-w-0 flex-1">
                      <span className={`block truncate font-display text-[16px] font-medium leading-tight ${h.italic ? 'italic' : ''}`}>{h.title}</span>
                      <span className="block truncate text-[12px] text-fg-1">{h.sub}</span>
                    </span>
                    <span className="text-[12.5px] tabular-nums text-fg-2">{h.count.toLocaleString()}</span>
                  </button>
                );
              })}
            </section>
          ))}
        </div>
      </dialog>
    </>
  );
}
