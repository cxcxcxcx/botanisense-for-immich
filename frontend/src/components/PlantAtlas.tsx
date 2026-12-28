// The Browse page's plant list: every plant group (or species / genus /
// family) as a cover tile. Groups the model could not agree on a name for
// ("Mixed") and photos in no group come last, under their own heading.
import { useEffect, useMemo, useState } from 'react';
import { getBboxClusters, getClusterGroups, getClusters, getPlantProfile, getResults, refitBboxClusters } from '../api/endpoints';
import type { BboxClustersResponse, ClusterGroupsResponse, ClustersResponse, ResultsResponse, TaxonomyEntry } from '../api/types';
import { useFilters, type Filters, type GroupBy } from '../state/AppContext';
import { useUrlFilters } from '../hooks/useUrlFilters';
import { framed, isGenusName } from '../lib/photo';
import { thumbUrl } from '../lib/thumb';
import { useToasts } from './ToastProvider';
import { SkimImage, type SkimPhoto } from './SkimImage';

type CardSort = 'size' | 'latest' | 'alpha';
const SORTS: { value: CardSort; label: string }[] = [
  { value: 'size', label: 'Most photos' },
  { value: 'latest', label: 'Recently seen' },
  { value: 'alpha', label: 'A to Z' },
];
const GROUPS: { v: GroupBy; label: string; noun: string }[] = [
  { v: 'cluster', label: 'Plants', noun: 'plant groups' },
  { v: 'species', label: 'Species', noun: 'species' },
  { v: 'genus', label: 'Genus', noun: 'genera' },
  { v: 'family', label: 'Family', noun: 'families' },
];
const SORT_KEY = (g: GroupBy) => `filtercards:sort:${g}`;

interface Tile {
  key: string;
  label: string;
  sub: string;
  count: number;
  latest: string | null;
  italic: boolean;
  /** Extra text the ?q= filter matches. */
  words: string;
  /** Cover for a tile `px` wide. */
  cover: (px: number) => SkimPhoto | null;
  skim?: (() => Promise<SkimPhoto[]>) | undefined;
  filters: Partial<Filters>;
}

function readSort(g: GroupBy): CardSort {
  const v = localStorage.getItem(SORT_KEY(g));
  return v === 'alpha' || v === 'latest' ? v : 'size';
}

// Kept across tab switches so Back lands on a ready page (and its scroll
// position); refreshed in the background on every mount.
let bboxCache: BboxClustersResponse | null = null;
const taxonomyCache = new Map<string, ResultsResponse>();

// Tiles drawn double size, spread through the first rows.
const isFeature = (i: number) => i < 60 && (i % 13 === 0 || i % 13 === 7);

interface Props {
  onOpen: (f: Partial<Filters>) => void;
  /** The photo grid with no plant picked. */
  onOpenAll: () => void;
}

export function PlantAtlas({ onOpen, onOpenAll }: Props) {
  const filters = useFilters();
  const setFilters = useUrlFilters();
  const push = useToasts();
  const by = filters.group_by;
  const isTaxon = by === 'species' || by === 'genus' || by === 'family';
  const [sort, setSort] = useState<CardSort>(() => readSort(by));
  const [bbox, setBbox] = useState<BboxClustersResponse | null>(bboxCache);
  const [legacy, setLegacy] = useState<ClustersResponse | null>(null);
  const [supers, setSupers] = useState<ClusterGroupsResponse | null>(null);
  const taxKey = filters.plantae ?? '';
  const [taxonomy, setTaxonomy] = useState<ResultsResponse | null>(taxonomyCache.get(taxKey) ?? null);
  const [failed, setFailed] = useState(false);
  const [refitting, setRefitting] = useState(false);

  useEffect(() => setSort(readSort(by)), [by]);
  const pickSort = (v: CardSort) => {
    setSort(v);
    localStorage.setItem(SORT_KEY(by), v);
  };

  useEffect(() => {
    let cancelled = false;
    const ok = <T,>(set: (r: T) => void) => (r: T) => {
      if (!cancelled) {
        set(r);
        setFailed(false);
      }
    };
    const bad = () => {
      if (!cancelled) setFailed(true);
    };
    // Whole-photo clusters: libraries without plant-box groups yet.
    const old = () => getClusters(filters.plantae).then(ok(setLegacy)).catch(bad);
    if (by === 'cluster') {
      getBboxClusters()
        .then(ok(r => {
          bboxCache = r;
          setBbox(r);
          if (r.clusters.length === 0) void old();
        }))
        .catch(old);
    } else if (by === 'supergroup') {
      getClusterGroups().then(ok(setSupers)).catch(bad);
    } else {
      getResults({ page: 0, page_size: 1, plantae: filters.plantae, include_taxonomy: true })
        .then(ok(r => {
          taxonomyCache.set(taxKey, r);
          setTaxonomy(r);
        }))
        .catch(bad);
    }
    return () => { cancelled = true; };
  }, [by, filters.plantae, taxKey]);

  const refit = () => {
    if (refitting) return;
    setRefitting(true);
    const before = bbox?.stats.fitted_at;
    const stop = (poll: number, message: string, kind: 'success' | 'error') => {
      window.clearInterval(poll);
      setRefitting(false);
      push({ kind, message }, 4000);
    };
    refitBboxClusters()
      .then(() => {
        const t0 = Date.now();
        const poll = window.setInterval(() => {
          getBboxClusters()
            .then(r => {
              if (r.stats.fitted_at && r.stats.fitted_at !== before) {
                bboxCache = r;
                setBbox(r);
                stop(poll, `Regrouped into ${r.clusters.length.toLocaleString()} plant groups.`, 'success');
              } else if (Date.now() - t0 > 180_000) {
                stop(poll, 'Regrouping is taking longer than 3 minutes. Reload the page later to see it.', 'error');
              }
            })
            .catch(() => undefined);
        }, 3000);
      })
      .catch(e => {
        setRefitting(false);
        push({ kind: 'error', message: `Could not regroup: ${e instanceof Error ? e.message : String(e)}` }, 5000);
      });
  };

  const tiles = useMemo<Tile[] | null>(() => {
    const thumb = (id: string | null | undefined) => (px: number): SkimPhoto | null =>
      id ? { src: thumbUrl(id, px > 300 ? 'preview' : 'thumbnail') } : null;
    if (by === 'cluster' && bbox && bbox.clusters.length > 0) {
      return bbox.clusters.map(c => {
        const s = c.top_species[0];
        const second = s?.common_name && s.common_name !== c.name ? s.common_name : s?.species;
        return {
          key: String(c.cluster_id),
          label: c.name,
          sub: second && second !== c.name ? second : '',
          count: c.n_assets,
          latest: c.latest_captured_at,
          italic: isGenusName(c.name, c.top_genus),
          words: [...c.top_species.flatMap(t => [t.species, t.common_name ?? '']), ...c.top_genus.map(t => t.genus)].join(' '),
          cover: px => ({ src: c.sample_detection_id != null && px > 384 ? `/api/bbox/${c.sample_detection_id}/thumb?max_size=768` : c.sample_thumb_url }),
          skim: () => getPlantProfile(c.cluster_id).then(p => p.covers.map(f => framed(f, 384))),
          filters: { group_by: 'cluster', cluster_id: c.cluster_id, page: 0 },
        };
      });
    }
    if (by === 'cluster') {
      return legacy
        ? legacy.clusters.map(c => ({
            key: String(c.cluster_id), label: c.name || `Group ${c.cluster_id}`, sub: '', count: c.n, latest: c.latest_captured_at,
            italic: false, words: '', cover: thumb(c.sample_asset_id), filters: { group_by: 'cluster', cluster_id: c.cluster_id, page: 0 },
          }))
        : null;
    }
    if (by === 'supergroup') {
      if (!supers) return null;
      return [...supers.groups, ...(supers.ungrouped ? [supers.ungrouped] : [])].map(g => ({
        key: String(g.group_id), label: g.name, sub: '', count: g.n, latest: null, italic: false, words: '',
        cover: thumb(g.sample_asset_id), filters: { group_by: 'supergroup', supergroup: g.group_id, page: 0 },
      }));
    }
    if (!taxonomy) return null;
    const rows: TaxonomyEntry[] = taxonomy.taxonomy?.[by] ?? [];
    return rows.map(t => ({
      key: t.name, label: t.name, sub: '', count: t.n, latest: t.latest_captured_at, italic: by !== 'family', words: '',
      cover: thumb(t.sample_asset_id), filters: { group_by: by, [by]: t.name, page: 0 },
    }));
  }, [by, bbox, legacy, supers, taxonomy]);

  const { named, unnamed } = useMemo(() => {
    const q = filters.q.trim().toLowerCase();
    const list = (tiles ?? []).filter(t => !q || t.label.toLowerCase().includes(q) || t.words.toLowerCase().includes(q));
    const byCount = (a: Tile, b: Tile) => b.count - a.count || a.label.localeCompare(b.label);
    list.sort((a, b) =>
      sort === 'alpha' ? a.label.localeCompare(b.label)
      : sort === 'latest' ? (b.latest ?? '').localeCompare(a.latest ?? '') || byCount(a, b)
      : byCount(a, b),
    );
    return {
      named: list.filter(t => by !== 'cluster' || t.label !== 'Mixed'),
      unnamed: by === 'cluster' ? list.filter(t => t.label === 'Mixed') : [],
    };
  }, [tiles, filters.q, sort, by]);

  const group = GROUPS.find(g => g.v === by);
  const unclustered = by === 'cluster' ? bbox?.unclustered : null;
  const grid = 'grid grid-flow-dense grid-cols-2 gap-2 sm:grid-cols-4 md:grid-cols-5 lg:grid-cols-6 2xl:grid-cols-8';

  return (
    <section aria-label="Plants" className="mt-10">
      <div className="sticky-toolbar">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 px-3 py-2.5 sm:px-6">
          <h2 className="section-title">
            Every plant
            {tiles && <span className="ml-2.5 font-sans text-[13px] font-normal text-fg-2">{named.length.toLocaleString()} {group?.noun ?? 'groups'}</span>}
          </h2>
          <button type="button" onClick={onOpenAll} className="ml-auto text-[13.5px] font-medium text-accent hover:underline sm:ml-0">
            See all photos
          </button>
          <div className="flex w-full items-center gap-2 sm:ml-auto sm:w-auto">
            <div className="seg" role="group" aria-label="Group by">
              {GROUPS.map(g => (
                <button key={g.v} type="button" aria-pressed={by === g.v} className={`seg-btn ${by === g.v ? 'seg-btn-on' : ''}`} onClick={() => setFilters({ group_by: g.v, page: 0 })}>
                  {g.label}
                </button>
              ))}
            </div>
            <select
              value={sort}
              onChange={e => pickSort(e.target.value as CardSort)}
              aria-label="Sort plants"
              className="ml-auto h-8 min-w-0 cursor-pointer rounded-full border-0 bg-transparent px-2 text-[12.5px] text-fg-1 hover:text-fg focus:outline-none focus-visible:ring-2 focus-visible:ring-accent [&>option]:bg-bg-1"
            >
              {SORTS.map(s => <option key={s.value} value={s.value}>{s.label}</option>)}
            </select>
          </div>
        </div>
      </div>

      <div className="px-3 sm:px-6">
        {filters.q.trim() && (
          <p className="mt-1 mb-3 text-[13.5px] text-fg-1">
            Matching “{filters.q.trim()}”{' '}
            <button type="button" className="text-accent hover:underline" onClick={() => setFilters({ q: '', page: 0 })}>Show all</button>
          </p>
        )}
        {!tiles && !failed && (
          <div className={grid} aria-hidden="true">
            {Array.from({ length: 18 }, (_, i) => <div key={i} className="shimmer aspect-square rounded-xl bg-bg-2" />)}
          </div>
        )}
        {!tiles && failed && (
          <p className="py-10 text-[14px] text-fg-1">Could not load your plants. Check that the server is running, then reload the page.</p>
        )}
        {tiles && named.length === 0 && unnamed.length === 0 && (
          <p className="py-10 text-[14px] text-fg-1">
            {filters.q.trim() ? 'Nothing in your library has that name.' : 'No plants here yet. They appear once a pipeline run has scanned some photos.'}
          </p>
        )}
        <div className={grid}>
          {named.map((t, i) => (
            <PlantTile key={t.key} tile={t} big={sort === 'size' && !filters.q.trim() && isFeature(i)} onOpen={onOpen} />
          ))}
        </div>

        {(unnamed.length > 0 || unclustered) && !filters.q.trim() && (
          <div className="mt-12">
            <div className="mb-4 flex flex-wrap items-end gap-x-6 gap-y-3">
              <div className="min-w-0 flex-1 basis-72">
                <h2 className="section-title">Look alike, not named yet</h2>
                <p className="mt-1.5 mb-0 max-w-[62ch] text-[13.5px] leading-relaxed text-fg-1">
                  The plants in each of these groups look similar, but the model did not settle on one name.
                </p>
              </div>
              {unclustered && (
                <button type="button" onClick={() => onOpen({ group_by: 'cluster', cluster_id: -1, page: 0 })} className="chip">
                  In no group <span className="chip-count">{unclustered.n_assets.toLocaleString()}</span>
                </button>
              )}
              {bbox && (
                <button type="button" onClick={refit} disabled={refitting} className="chip disabled:opacity-50" title="Group all plant photos again, including ones added since the last time">
                  {refitting ? 'Regrouping…' : 'Regroup photos'}
                </button>
              )}
            </div>
            <div className={grid.replace('grid-cols-2', 'grid-cols-3').replace('sm:grid-cols-4', 'sm:grid-cols-6').replace('lg:grid-cols-6', 'lg:grid-cols-8').replace('2xl:grid-cols-8', '2xl:grid-cols-10')}>
              {unnamed.map(t => <PlantTile key={t.key} tile={t} onOpen={onOpen} plain />)}
            </div>
          </div>
        )}
        {isTaxon && tiles && (
          <p className="mt-6 mb-0 text-[12.5px] text-fg-2">Names come from single photos, so rare ones are often guesses. “Plants” groups photos that look alike and is more reliable.</p>
        )}
      </div>
    </section>
  );
}

function PlantTile({ tile, big = false, plain = false, onOpen }: { tile: Tile; big?: boolean; plain?: boolean; onOpen: (f: Partial<Filters>) => void }) {
  const cover = tile.cover(big ? 768 : 300);
  return (
    <button
      type="button"
      onClick={() => onOpen(tile.filters)}
      aria-label={`${tile.label}, ${tile.count.toLocaleString()} photos`}
      className={`group relative aspect-square overflow-hidden rounded-xl bg-bg-2 text-left focus:outline-none focus-visible:ring-2 focus-visible:ring-accent ${big ? 'col-span-2 row-span-2' : ''}`}
    >
      {cover && <SkimImage cover={cover} load={tile.skim} fallback={tile.label.charAt(0).toUpperCase()} />}
      <span className="tile-scrim" />
      <span className={`pointer-events-none absolute inset-x-0 bottom-0 text-white ${big ? 'p-4' : 'p-3'}`}>
        {!plain && (
          <span className={`block truncate font-display font-semibold leading-tight ${tile.italic ? 'italic' : ''} ${big ? 'text-[25px]' : 'text-[16.5px]'}`}>
            {tile.label}
          </span>
        )}
        <span className={`mt-0.5 flex items-baseline gap-2 text-white/80 ${big ? 'text-[13px]' : 'text-[12px]'}`}>
          <span className="tabular-nums">{tile.count.toLocaleString()}</span>
          {!plain && tile.sub && <span className="truncate">{tile.sub}</span>}
        </span>
      </span>
    </button>
  );
}
