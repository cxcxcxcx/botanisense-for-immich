import { useCallback, useEffect, useMemo, useState } from 'react';
import { SortPicker } from './SortPicker';
import { getResults } from '../api/endpoints';
import { ApiError } from '../api/client';
import type { ResultRow, ResultsResponse } from '../api/types';
import { useFilters, type SortMode } from '../state/AppContext';
import { NO_SUBSET, useUrlFilters } from '../hooks/useUrlFilters';
import { goUp } from '../hooks/useRoute';
import { Card } from './Card';
import { ScrollScrubber } from './ScrollScrubber';
import { useWindowedPages } from '../hooks/useWindowedPages';
import { FilterModal } from './FilterModal';
import { LocationMapView, type MapScope } from './LocationMapView';
import { Modal } from './Modal';
import { useViewerPaging } from '../hooks/useViewerPaging';
import { useIntersectionObserver } from '../hooks/useIntersectionObserver';
import { useToasts } from './ToastProvider';
import { libraryTitle } from '../lib/photo';

const SORT_OPTIONS: { value: SortMode; label: string }[] = [
  { value: 'time',    label: 'Newest first' },
  { value: 'added',   label: 'Recently added' },
  { value: 'score',   label: 'Surest names first' },
  { value: 'plantae', label: 'Most plant-like first' },
  { value: 'rank',    label: 'Immich search order' },
];

/** "Dec 2025" where the month differs from the tile before it. */
function monthMarkers(rows: ResultRow[]): (string | null)[] {
  let prev: string | null = null;
  return rows.map(r => {
    const m = r.captured_at?.slice(0, 7) ?? null;
    const isNew = m !== prev;
    prev = m;
    return isNew && m ? new Date(`${m}-15T12:00:00`).toLocaleDateString('en-US', { year: 'numeric', month: 'short' }) : null;
  });
}

export function Grid() {
  const filters = useFilters();
  const setFilters = useUrlFilters();
  const push = useToasts();
  const [filterModalOpen, setFilterModalOpen] = useState(false);
  // Scoped map dialog: "show me where these filtered photos are" without
  // turning the independent Map tab into a filtered view.
  const [mapOpen, setMapOpen] = useState(false);

  // The list as the server sorts it (every sort is server-side, so a page
  // is a true slice and the scroll bar can jump anywhere).
  const query = useMemo(
    () => ({
      cluster_id: filters.cluster_id,
      cluster_group: filters.supergroup,
      species: filters.species,
      genus: filters.genus,
      family: filters.family,
      // Top-level facets, independent of group_by. has_person 0/1 is an
      // exact match (unscanned rows excluded); plantae narrows by tier.
      has_person: filters.has_person,
      plantae: filters.plantae,
      // Manual opt-in for the all-view: default false (plants only).
      include_non_plants: filters.include_non_plants,
      // Map click-through: keep only assets within the place's radius.
      near_lat: filters.near_lat,
      near_lng: filters.near_lng,
      near_radius: filters.near_radius,
      place_id: filters.place_id,
      place_granularity: filters.place_granularity,
      place_min_photos: filters.place_min_photos,
      place_guessed: filters.place_guessed,
      sort: filters.sort,
    }),
    [
      filters.cluster_id, filters.supergroup, filters.species, filters.genus, filters.family,
      filters.has_person, filters.plantae, filters.include_non_plants,
      filters.near_lat, filters.near_lng, filters.near_radius,
      filters.place_id, filters.place_granularity, filters.place_min_photos,
      filters.place_guessed, filters.sort,
    ],
  );
  const fetchPage = useCallback(
    (page: number, withIndex: boolean) =>
      getResults({ ...query, page, page_size: filters.page_size, include_index: withIndex || undefined }).then(r => ({
        items: r.results ?? [],
        pagination: r.pagination,
        scroll_index: r.scroll_index,
        raw: r,
      })),
    [query, filters.page_size],
  );
  const list = useWindowedPages<ResultRow, ResultsResponse>({
    fetchPage,
    pageSize: filters.page_size,
    listKey: JSON.stringify(query) + `:${filters.page_size}`,
    // A deep link to ?page=N starts the window there.
    startPage: filters.page,
    // 5xx → toast with Retry. 401/403 are owned by HealthBanner (it polls
    // /api/health and shows a red banner), so no double toast.
    onError: e => {
      if (e instanceof ApiError && e.status >= 500) {
        push({ kind: 'error', message: `Server error: ${e.detail || 'HTTP ' + e.status}` }, 6000);
      }
    },
  });
  const data = list.meta;
  const { loading, error } = list;

  // A map place is orthogonal to group_by and wins the title, so it is
  // clear where the photos came from.
  const isPlace = filters.near_lat != null && filters.near_lng != null;
  const taxon = { species: filters.species, genus: filters.genus, family: filters.family }[filters.group_by as string];
  // The Photos tab: a page of its own, with nothing to go back to.
  const isAll = !isPlace && !taxon;
  const title = isPlace ? 'Photos from this place' : taxon ?? libraryTitle(filters);
  const clearActiveFilter = () => {
    // Reached from the map → Back means "back to the map", not "back to
    // the cluster cards". The near triple is dropped either way.
    if (filters.near_lat != null) {
      goUp('map', () => setFilters({ ...NO_SUBSET, page: 0 }, 'map'));
      return;
    }
    goUp('browse-list', () => setFilters({ ...NO_SUBSET, page: 0 }, 'browse-list'));
  };

  const rowIds = useMemo(() => list.items.map(r => r.asset_id), [list.items]);
  // Near-duplicates are stacked in the grid but stepped through in the viewer.
  const viewerIds = useMemo(
    () => list.items.flatMap(r => [r.asset_id, ...(r.near_dups ?? []).map(d => d.asset_id)]),
    [list.items],
  );
  useViewerPaging(viewerIds, list);
  const markers = useMemo(() => (filters.sort === 'time' ? monthMarkers(list.items) : null), [list.items, filters.sort]);

  // Load the next page near the bottom, the previous one near the top
  // (after a jump). Re-checked after every load: a short page can leave
  // the sentinel in view.
  const [bottomRef, bottomVisible] = useIntersectionObserver<HTMLDivElement>({ rootMargin: '600px 0px' });
  const [topRef, topVisible] = useIntersectionObserver<HTMLDivElement>({ rootMargin: '600px 0px' });
  useEffect(() => {
    if (bottomVisible && !list.busy && !list.loading) list.loadNext();
  }, [bottomVisible, list.busy, list.loading, list.items.length, list.loadNext]);
  useEffect(() => {
    if (topVisible && !list.busy && !list.loading) list.loadPrev();
  }, [topVisible, list.busy, list.loading, list.firstPage, list.loadPrev]);
  // A new library: photos show up here while the first scan is running.
  const waiting = isAll && !list.loading && !error && data?.pagination?.total === 0 && filters.plantae == null && filters.has_person == null;
  useEffect(() => {
    if (!waiting) return;
    const t = window.setInterval(list.restart, 10_000);
    return () => window.clearInterval(t);
  }, [waiting, list.restart]);
  const showScrubber = !!list.index && list.index.n > filters.page_size * 2;

  const filtersActive = filters.plantae != null || filters.has_person != null || !!filters.include_non_plants;

  const mapScope: MapScope = {
    cluster_id: filters.cluster_id,
    supergroup: filters.supergroup,
    species: filters.species,
    genus: filters.genus,
    family: filters.family,
    has_person: filters.has_person,
    plantae: filters.plantae,
    include_non_plants: filters.include_non_plants,
  };

  return (
    <div>
      <div className="back-bar">
        {isAll ? null : (
          <button type="button" onClick={clearActiveFilter} className="back-bar-back" title={isPlace ? 'Back to the map' : 'Back to all plants'}>
            <BackArrowIcon />
            <span className="hidden text-[13px] sm:inline">{isPlace ? 'Map' : 'Plants'}</span>
          </button>
        )}
        <div className={`back-bar-title ${isAll ? 'pl-1 text-left sm:pl-4' : ''}`}>
          <h1 className={`back-bar-name ${!isPlace && (filters.group_by === 'genus' || filters.group_by === 'species') && taxon ? 'italic' : ''}`}>{title}</h1>
          {data?.pagination?.total != null && (
            <p className="back-bar-count">
              {data.pagination.total.toLocaleString()} photo{data.pagination.total === 1 ? '' : 's'}
              {filters.has_person === 1 ? ' with people' : filters.has_person === 0 ? ' without people' : ''}
            </p>
          )}
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setMapOpen(true)}
            className="filter-trigger"
            title="Map these photos"
            aria-label="Map these photos"
          >
            <MapPinIcon />
          </button>
          <button
            type="button"
            onClick={() => setFilterModalOpen(true)}
            className="filter-trigger"
            title="Open filters"
            aria-label="Open filters"
          >
            <FilterIcon />
            {filtersActive && <span className="filter-trigger-dot" aria-hidden="true" />}
          </button>
          <SortPicker
            value={filters.sort}
            options={SORT_OPTIONS}
            onChange={(v) => setFilters({ sort: v as SortMode })}
          />
        </div>
      </div>

      {loading && !data ? (
        <div className="grid grid-cols-3 gap-0.5 p-0.5 sm:grid-cols-4 sm:gap-1 sm:px-6 md:grid-cols-5 lg:grid-cols-6 2xl:grid-cols-8" aria-label="Loading photos">
          {Array.from({ length: 24 }, (_, i) => <div key={i} className="shimmer aspect-square rounded-md bg-bg-2" />)}
        </div>
      ) : error && !data ? (
        // Smart error surface: 401/403 hint at the HealthBanner (which
        // already shows a red "API key invalid" banner in this state);
        // 5xx/other keep the inline message + a Retry button that
        // re-runs the same fetch via the runFetch closure.
        <div className="p-10 text-center text-red-300 whitespace-pre-wrap">
          {error instanceof ApiError && (error.status === 401 || error.status === 403) ? (
            <>
              <p className="m-0">Authorization failed.</p>
              <p className="m-0 mt-1 text-[12px] text-fg-1">
                Check the health banner at the top of the page for details.
              </p>
            </>
          ) : (
            <p className="m-0">Failed to load: {error.message}</p>
          )}
          <button
            type="button"
            className="mt-3 px-2.5 py-1 rounded border border-score-red bg-transparent text-score-red text-sm hover:bg-bg-2"
            onClick={list.restart}
          >
            Retry
          </button>
        </div>
      ) : !data || list.items.length === 0 ? (
        // Two distinct empty states: filtered-out (filters active, no
        // matches) vs unfiltered (DB empty). The filtered-out branch
        // shows why nothing matched and offers a one-click escape.
        <FilteredEmpty
          filters={filters}
          totalAll={data?.pagination?.total ?? 0}
          onClearFilters={() => {
            setFilters({
              cluster_id: undefined,
              supergroup: undefined,
              species: undefined,
              genus: undefined,
              family: undefined,
              has_person: undefined,
              plantae: undefined,
              include_non_plants: undefined,
              q: '',
              page: 0,
            }, isAll ? undefined : 'browse-list');
          }}
        />
      ) : (
        <>
          <div className={`px-0.5 pt-0.5 sm:pt-1 sm:pl-6 ${showScrubber ? 'pr-7 sm:pr-14' : 'sm:pr-6'}`}>
            {list.hasPrev && (
              <div ref={topRef} className="h-10 flex items-center justify-center text-[11px] text-fg-2">
                {list.busy === 'prev' ? 'Loading…' : ''}
              </div>
            )}
            <div
              ref={list.containerRef}
              className="grid grid-cols-3 gap-0.5 sm:grid-cols-4 sm:gap-1 md:grid-cols-5 lg:grid-cols-6 2xl:grid-cols-8"
            >
              {list.items.map((r, i) => (
                <Card key={r.asset_id} row={r} siblings={rowIds} viewerIds={viewerIds} pos={list.baseOffset + i} marker={markers?.[i]} />
              ))}
            </div>
            <div
              ref={bottomRef}
              className="h-10 flex items-center justify-center text-[11px] text-fg-1"
              aria-live="polite"
            >
              {list.busy === 'next'
                ? 'Loading…'
                : !list.hasNext
                  ? `All ${(list.index?.n ?? list.baseOffset + list.items.length).toLocaleString()} photos shown`
                  : ''}
            </div>
          </div>
          {showScrubber && (
            <ScrollScrubber index={list.index!} position={list.position} onJump={list.jumpTo} busy={list.busy === 'jump'} />
          )}
        </>
      )}

      <FilterModal open={filterModalOpen} onClose={() => setFilterModalOpen(false)} />

      <Modal
        open={mapOpen}
        onClose={() => setMapOpen(false)}
        title={taxon ? `Where ${taxon} was photographed` : 'Where these photos were taken'}
        wide
      >
        <LocationMapView
          scope={mapScope}
          variant="modal"
          onOpenInGrid={patch => {
            setMapOpen(false);
            setFilters(patch);
          }}
        />
      </Modal>
    </div>
  );
}

function BackArrowIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <line x1="19" y1="12" x2="5" y2="12" />
      <polyline points="12 19 5 12 12 5" />
    </svg>
  );
}

// Empty-state block for the photo grid. Renders a context-aware
// message: when filters are active, tells the user *which* filter is
// hiding everything and offers a "Change filters" button. When no
// filters are active (the DB is empty), says when photos will appear.
function FilteredEmpty({
  filters,
  totalAll,
  onClearFilters,
}: {
  filters: import('../state/AppContext').Filters;
  totalAll: number;
  onClearFilters: () => void;
}) {
  const reasons: string[] = [];
  if (filters.cluster_id != null) reasons.push(`cluster #${filters.cluster_id}`);
  if (filters.species) reasons.push(`species "${filters.species}"`);
  if (filters.genus) reasons.push(`genus "${filters.genus}"`);
  if (filters.family) reasons.push(`family "${filters.family}"`);
  if (filters.has_person === 0) reasons.push('no people');
  if (filters.has_person === 1) reasons.push('with people');
  if (filters.plantae) reasons.push(libraryTitle(filters).toLowerCase());
  if (filters.q.trim()) reasons.push(`search "${filters.q.trim()}"`);

  if (reasons.length === 0) {
    return (
      <div className="p-10 text-center text-fg-1">
        <p className="m-0">No plant photos yet. They appear here once a scan has found some.</p>
      </div>
    );
  }

  return (
    <div className="p-10 text-center text-fg-1">
      <p className="m-0">
        No photos match the current filter{reasons.length > 1 ? 's' : ''}:
      </p>
      <ul className="m-2 mb-4 list-none p-0 text-[12px] text-fg-1">
        {reasons.map((r, i) => (
          <li key={i}>
            <code className="font-mono">{r}</code>
          </li>
        ))}
      </ul>
      {totalAll > 0 && (
        <p className="m-0 mb-3 text-[11px] text-fg-2">
          {totalAll.toLocaleString()} photo{totalAll === 1 ? '' : 's'} in the library overall.
        </p>
      )}
      <button
        type="button"
        className="px-2.5 py-1 rounded bg-accent-dark border border-accent text-white text-sm hover:bg-accent-hover"
        onClick={onClearFilters}
      >
        Change filters
      </button>
    </div>
  );
}

function MapPinIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z" />
      <circle cx="12" cy="10" r="3" />
    </svg>
  );
}

function FilterIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3" />
    </svg>
  );
}