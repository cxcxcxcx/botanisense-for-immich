import { useCallback, useEffect, useMemo, useState } from 'react';
import { SortPicker } from './SortPicker';
import { getClusterGroups, getResults } from '../api/endpoints';
import { ApiError } from '../api/client';
import type { ClusterGroup, ResultRow, ResultsResponse } from '../api/types';
import { useFilters, type SortMode } from '../state/AppContext';
import { useUrlFilters } from '../hooks/useUrlFilters';
import { navigate } from '../hooks/useRoute';
import { Card } from './Card';
import { ScrollScrubber } from './ScrollScrubber';
import { useWindowedPages } from '../hooks/useWindowedPages';
import { FilterModal } from './FilterModal';
import { LocationMapView, type MapScope } from './LocationMapView';
import { Modal } from './Modal';
import { GroupMembersStrip, RelatedClusters } from './RelatedClusters';
import { useIntersectionObserver } from '../hooks/useIntersectionObserver';
import { useToasts } from './ToastProvider';

// Photo-grid sort options — surfaced as a small native <select> in
// the back-bar so the user can re-sort without leaving the photo
// view. Labels are self-explanatory at a glance.
const SORT_OPTIONS: { value: SortMode; label: string }[] = [
  // 'time' (capture date DESC) is the default — keep it first so the
  // pill mirrors DEFAULT_FILTERS.sort. Photo capture time is what most
  // visitors care about on a personal-library browse; the "default"
  // label here previously read "Default order" but that was misleading
  // (it's Immich's search rank, not a project-default order). The
  // rename makes the actual semantics explicit.
  { value: 'time',    label: 'Newest first' },
  { value: 'plantae', label: 'Plantae confidence ↓' },
  { value: 'score',   label: 'ID confidence ↓' },
  { value: 'added',   label: 'Date added ↓' },
  { value: 'rank',    label: 'Immich search rank' },
];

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
      sort: filters.sort,
    }),
    [
      filters.cluster_id, filters.supergroup, filters.species, filters.genus, filters.family,
      filters.has_person, filters.plantae, filters.include_non_plants,
      filters.near_lat, filters.near_lng, filters.near_radius,
      filters.place_id, filters.place_granularity, filters.place_min_photos,
      filters.sort,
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

  // Super-group browse: Grid owns the /api/cluster-groups fetch — the
  // back-bar needs the family NAME (not just "#4"), and the member strip
  // below consumes the same payload. Server caches it, so this is cheap
  // and never refetches per navigation within a cache generation.
  const [groupsData, setGroupsData] = useState<ClusterGroup[] | null>(null);
  useEffect(() => {
    if (filters.group_by !== 'supergroup') { setGroupsData(null); return; }
    let cancelled = false;
    getClusterGroups()
      .then(j => {
        if (cancelled) return;
        setGroupsData(j.ungrouped ? [...j.groups, j.ungrouped] : j.groups);
      })
      .catch(() => { if (!cancelled) setGroupsData([]); });
    return () => { cancelled = true; };
  }, [filters.group_by]);
  const activeGroup = useMemo<ClusterGroup | null>(() => {
    if (filters.group_by !== 'supergroup' || filters.supergroup == null) return null;
    return groupsData?.find(g => g.group_id === filters.supergroup) ?? null;
  }, [groupsData, filters.group_by, filters.supergroup]);

  const activeFilterLabel: string | null = (() => {
    // A map place is orthogonal to group_by: the marker click sets a
    // centroid + radius on top of whatever taxonomy filter was active.
    // It wins the title so the user can tell where the photos came from.
    if (filters.near_lat != null && filters.near_lng != null) {
      return `Place · ${filters.near_lat.toFixed(3)}, ${filters.near_lng.toFixed(3)}`;
    }
    const g = filters.group_by;
    if (g === 'supergroup') {
      if (activeGroup) return activeGroup.name;
      return filters.supergroup != null ? `super-group #${filters.supergroup}` : null;
    }
    if (g === 'cluster') {
      if (filters.cluster_id == null) return null;
      // Prefer the server's card name ("Camellia"); fall back to the
      // raw id until the first results page lands.
      return data?.cluster_name || `cluster #${filters.cluster_id}`;
    }
    if (g === 'species') return filters.species ?? null;
    if (g === 'genus') return filters.genus ?? null;
    if (g === 'family') return filters.family ?? null;
    return null;
  })();
  const clearActiveFilter = () => {
    // Reached from the map → Back means "back to the map", not "back to
    // the cluster cards". The near triple is dropped either way.
    if (filters.near_lat != null) {
      setFilters({
        near_lat: undefined,
        near_lng: undefined,
        near_radius: undefined,
        place_id: undefined,
        place_granularity: undefined,
        place_min_photos: undefined,
        page: 0,
      });
      navigate('map');
      return;
    }
    if (filters.group_by === 'supergroup') setFilters({ supergroup: undefined, page: 0 });
    else if (filters.group_by === 'cluster') setFilters({ cluster_id: undefined, page: 0 });
    else if (filters.group_by === 'species') setFilters({ species: undefined, page: 0 });
    else if (filters.group_by === 'genus') setFilters({ genus: undefined, page: 0 });
    else if (filters.group_by === 'family') setFilters({ family: undefined, page: 0 });
    navigate('browse-list');
  };

  const rowIds = useMemo(() => list.items.map(r => r.asset_id), [list.items]);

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
  const showScrubber = !!list.index && list.index.n > filters.page_size * 2;

  const filtersActive = filters.plantae != null || filters.has_person != null;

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
      {/* Sticky back-bar at the top of the photo view. Per the mock:
          Back button on the left, cluster/taxon name + count centered,
          a small Filter button + sort dropdown on the right. Stays
          visible while the user scrolls the photo grid. */}
      <div className="back-bar">
        <button
          type="button"
          onClick={clearActiveFilter}
          className="back-bar-back"
          title={filters.near_lat != null ? 'Back to the map' : 'Back to all clusters'}
        >
          <BackArrowIcon />
          <span className="text-xs font-medium hidden sm:inline">Back</span>
        </button>

        <div className="back-bar-title">
          <h2 className="back-bar-name">
            {activeFilterLabel ?? 'all photos'}
          </h2>
          {data?.pagination?.total != null && (
            <p className="back-bar-count">
              {data.pagination.total.toLocaleString()} photo{data.pagination.total === 1 ? '' : 's'}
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

      {/* Cluster browse-sideways strip (nearest clusters by embedding
          centroid similarity) — active while a CLUSTER filter is set.
          The super-group variant (member clusters of the active family)
          replaces it while a SUPER-GROUP filter is set. Each owns its
          own gate; exactly one can render at a time. */}
      <RelatedClusters />
      {filters.group_by === 'supergroup' && <GroupMembersStrip group={activeGroup} />}

      {loading && !data ? (
        <div className="p-10 text-center text-fg-1 whitespace-pre-wrap">Loading…</div>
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
            className="mt-3 px-2.5 py-1 rounded border border-[#a44] bg-transparent text-red-300 text-sm hover:bg-[#3a1414]"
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
              q: '',
              page: 0,
            });
            navigate('browse-list');
          }}
          onBackToAll={() => navigate('browse-list')}
        />
      ) : (
        <>
          {/* Responsive column count — packs more thumbnails on wider
              screens. Photo cards are now aspect-square (per the
              mock), so 8 columns fits comfortably at 2xl. */}
          <div className={`p-0.5 sm:p-2 ${showScrubber ? 'pr-9 sm:pr-14' : ''}`}>
            {list.hasPrev && (
              <div ref={topRef} className="h-10 flex items-center justify-center text-[11px] text-fg-2">
                {list.busy === 'prev' ? 'Loading…' : ''}
              </div>
            )}
            <div
              ref={list.containerRef}
              className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-5 lg:grid-cols-6 2xl:grid-cols-8 gap-0.5 sm:gap-2"
            >
              {list.items.map((r, i) => (
                <Card key={r.asset_id} row={r} siblings={rowIds} pos={list.baseOffset + i} />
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
                  ? `End of results · ${(list.index?.n ?? list.baseOffset + list.items.length).toLocaleString()} photos`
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
        title={`Map · ${activeFilterLabel ?? 'all photos'}`}
        wide
      >
        <LocationMapView
          scope={mapScope}
          variant="modal"
          scopeLabel={activeFilterLabel ?? undefined}
          onOpenInGrid={(place, granularity, minPhotos) => {
            setMapOpen(false);
            setFilters({
              near_lat: place.latitude,
              near_lng: place.longitude,
              near_radius: Math.ceil(place.radius_m * 1.05),
              place_id: place.id,
              place_granularity: granularity,
              place_min_photos: minPhotos,
              page: 0,
            });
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
// filters are active (i.e. the DB is empty), falls back to a generic
// "no photos" message and a back-to-all CTA.
function FilteredEmpty({
  filters,
  totalAll,
  onClearFilters,
  onBackToAll,
}: {
  filters: import('../state/AppContext').Filters;
  totalAll: number;
  onClearFilters: () => void;
  onBackToAll: () => void;
}) {
  const reasons: string[] = [];
  if (filters.cluster_id != null) reasons.push(`cluster #${filters.cluster_id}`);
  if (filters.species) reasons.push(`species "${filters.species}"`);
  if (filters.genus) reasons.push(`genus "${filters.genus}"`);
  if (filters.family) reasons.push(`family "${filters.family}"`);
  if (filters.has_person === 0) reasons.push('no people');
  if (filters.has_person === 1) reasons.push('with people');
  if (filters.plantae === 'plant') reasons.push('Plantae only');
  if (filters.plantae === 'non_plant') reasons.push('non-plants only');
  if (filters.plantae === 'uncertain') reasons.push('uncertain plants only');
  // Surface the all-view-only opt-in: when the user is on the bare
  // "All" tier (no explicit plantae) and hasn't flipped the toggle
  // on, the grid is scoped to plant-only and we should call that out
  // so a "where did my non-plant photo go?" isn't a mystery.
  if (filters.plantae == null && !filters.include_non_plants
      && filters.cluster_id == null && !filters.species
      && !filters.genus && !filters.family && !filters.q.trim()) {
    reasons.push('non-plants hidden');
  }
  if (filters.q.trim()) reasons.push(`search "${filters.q.trim()}"`);

  if (reasons.length === 0) {
    return (
      <div className="p-10 text-center text-fg-1">
        <p className="m-0">No photos in the library yet.</p>
        <button
          type="button"
          className="mt-3 px-2.5 py-1 rounded border border-[#456] bg-transparent text-fg text-sm hover:bg-[#345] hover:border-accent"
          onClick={onBackToAll}
        >
          Back to all
        </button>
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