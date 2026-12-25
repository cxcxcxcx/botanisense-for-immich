// Plant page: one plant group. A header with its best photos, season and
// places, the groups that look like it, then every photo of it. A photo
// with several boxes in the group appears once, framed on the plant.
import { useCallback, useEffect, useMemo, useState } from 'react';
import { SortPicker } from './SortPicker';
import { getBboxClusterItems, getClusterGroupItems, getClusterGroups } from '../api/endpoints';
import type { BboxClusterItem, BboxClusterItemsResponse, ClusterGroup } from '../api/types';
import { useFilters } from '../state/AppContext';
import { usePersistedState } from '../hooks/usePersistedState';
import { useUrlFilters } from '../hooks/useUrlFilters';
import { navigate } from '../hooks/useRoute';
import { framePosition, unionBox } from '../lib/photo';
import { thumbUrl } from '../lib/thumb';
import { useIntersectionObserver } from '../hooks/useIntersectionObserver';
import { useViewerPaging } from '../hooks/useViewerPaging';
import { useWindowedPages } from '../hooks/useWindowedPages';
import { PhotoTile } from './PhotoTile';
import { PlantHeader, plantTitle } from './PlantHeader';
import { ScrollScrubber } from './ScrollScrubber';
import { GroupMembersStrip, RelatedClusters } from './RelatedClusters';

type BboxSort = 'score' | 'time' | 'area' | 'yolo';

const PAGE_SIZE = 60;

const SORT_OPTIONS: { value: BboxSort; label: string }[] = [
  { value: 'score', label: 'Best match first' },
  { value: 'time',  label: 'Newest first' },
  { value: 'area',  label: 'Close-ups first' },
  { value: 'yolo',  label: 'Clearest plant first' },
];

// The Level-2 sort is a per-browser view preference, NOT part of the
// URL contract (a link you share shouldn't carry someone else's
// ordering). Persisted to localStorage so opening a second cluster keeps
// the ordering the user picked in the first one instead of snapping back
// to 'score'.
const SORT_STORAGE_KEY = 'clusterdetail:sort';
const isBboxSort = (v: unknown): v is BboxSort =>
  v === 'score' || v === 'time' || v === 'area' || v === 'yolo';

export function BboxClusterGrid() {
  const filters = useFilters();
  const setFilters = useUrlFilters();

  const isSuper = filters.group_by === 'supergroup' && filters.supergroup != null;
  const targetId = isSuper ? filters.supergroup : filters.cluster_id;
  const [sort, setSort] = usePersistedState<BboxSort>(SORT_STORAGE_KEY, 'score', isBboxSort);
  const [groupsData, setGroupsData] = useState<ClusterGroup[] | null>(null);

  useEffect(() => {
    if (!isSuper) { setGroupsData(null); return; }
    let cancelled = false;
    getClusterGroups()
      .then(j => {
        if (cancelled) return;
        setGroupsData(j.ungrouped ? [...j.groups, j.ungrouped] : j.groups);
      })
      .catch(() => { if (!cancelled) setGroupsData([]); });
    return () => { cancelled = true; };
  }, [isSuper]);

  const activeGroup = useMemo<ClusterGroup | null>(() => {
    if (!isSuper || filters.supergroup == null) return null;
    return groupsData?.find(g => g.group_id === filters.supergroup) ?? null;
  }, [groupsData, isSuper, filters.supergroup]);

  const fetchPage = useCallback(
    (page: number, withIndex: boolean) => {
      if (targetId == null) return Promise.reject(new Error('missing id'));
      const q = { page, page_size: PAGE_SIZE, sort, include_index: withIndex || undefined };
      const req = isSuper ? getClusterGroupItems(targetId, q) : getBboxClusterItems(targetId, { ...q, dedupe_assets: true });
      return req.then(r => ({ items: r.items, pagination: r.pagination, scroll_index: r.scroll_index, raw: r }));
    },
    [isSuper, targetId, sort],
  );
  const list = useWindowedPages<BboxClusterItem, BboxClusterItemsResponse>({
    fetchPage,
    pageSize: PAGE_SIZE,
    listKey: `${isSuper ? 'g' : 'c'}:${targetId}:${sort}`,
    enabled: targetId != null,
  });
  const data = list.meta;
  const items = list.items;
  const { loading } = list;
  const error = list.error?.message ?? null;
  const ids = useMemo(() => items.map(i => i.asset_id), [items]);
  useViewerPaging(ids, list);
  // The bar takes over the name once the big title has scrolled away.
  const [titleRef, titleVisible] = useIntersectionObserver<HTMLHeadingElement>({ rootMargin: '-110px 0px 0px 0px' });

  const [bottomRef, bottomVisible] = useIntersectionObserver<HTMLDivElement>({ rootMargin: '600px 0px' });
  const [topRef, topVisible] = useIntersectionObserver<HTMLDivElement>({ rootMargin: '600px 0px' });
  useEffect(() => {
    if (bottomVisible && !list.busy && !loading) list.loadNext();
  }, [bottomVisible, list.busy, loading, items.length, list.loadNext]);
  useEffect(() => {
    if (topVisible && !list.busy && !loading) list.loadPrev();
  }, [topVisible, list.busy, loading, list.firstPage, list.loadPrev]);
  const showScrubber = !!list.index && list.index.n > PAGE_SIZE * 2;

  const handleBack = () => {
    if (isSuper) setFilters({ supergroup: undefined, page: 0 });
    else setFilters({ cluster_id: undefined, page: 0 });
    navigate('browse-list');
  };

  if (targetId == null) return null;

  const meta = data?.cluster;
  const isUnclustered = !isSuper && targetId === -1;
  const hasHeader = !isSuper && !isUnclustered;
  const title = isUnclustered
    ? 'In no group'
    : (isSuper ? activeGroup?.name : null) || (meta ? plantTitle(meta.name) : '');

  return (
    <div className="flex flex-col">
      <div className="sticky-toolbar">
        <div className="flex h-14 items-center gap-2 px-1 sm:px-4">
          <button type="button" onClick={handleBack} className="back-bar-back" title="Back to all plants">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <line x1="19" y1="12" x2="5" y2="12" /><polyline points="12 19 5 12 12 5" />
            </svg>
            <span className="text-[13px]">Plants</span>
          </button>
          <div className={`min-w-0 flex-1 truncate text-center transition-opacity ${hasHeader && titleVisible ? 'opacity-0' : ''}`} aria-hidden={hasHeader}>
            <span className="font-display text-[17px] font-semibold text-fg">{title}</span>
            {meta && <span className="ml-2.5 text-[12.5px] tabular-nums text-fg-1">{meta.n_assets.toLocaleString()} photos</span>}
          </div>
          <SortPicker value={sort} options={SORT_OPTIONS} onChange={setSort} />
        </div>
      </div>

      {hasHeader && <PlantHeader key={targetId} clusterId={targetId} meta={meta?.cluster_id === targetId ? meta : undefined} titleRef={titleRef} />}
      {isUnclustered && (
        <p className="m-0 px-3 pb-4 text-[13.5px] text-fg-1 sm:px-6">Plant photos that do not look enough like any others to form a group.</p>
      )}
      {isSuper ? activeGroup && <GroupMembersStrip group={activeGroup} /> : !isUnclustered && <RelatedClusters />}

      <div className={`px-0.5 pt-3 sm:pl-6 ${showScrubber ? 'pr-7 sm:pr-14' : 'sm:pr-6'}`}>
        {loading && (
          <div className={GRID} aria-label="Loading photos">
            {Array.from({ length: 18 }, (_, i) => <div key={i} className="shimmer aspect-square rounded-md bg-bg-2" />)}
          </div>
        )}
        {error && <p className="p-10 text-center text-[14px] text-score-red">Could not load these photos: {error}</p>}
        {!loading && !error && items.length === 0 && (
          <p className="p-10 text-center text-[14px] text-fg-1">No photos in this group.</p>
        )}
        {!loading && !error && items.length > 0 && (
          <>
            {list.hasPrev && <div ref={topRef} className="h-10" />}
            <div ref={list.containerRef} className={GRID}>
              {items.map((item, i) => <PlantPhoto key={item.asset_id} item={item} ids={ids} pos={list.baseOffset + i} />)}
            </div>
            {list.hasNext && <div ref={bottomRef} className="h-16" />}
          </>
        )}
      </div>
      {showScrubber && !(hasHeader && titleVisible) && (
        <ScrollScrubber index={list.index!} position={list.position} onJump={list.jumpTo} busy={list.busy === 'jump'} />
      )}
    </div>
  );
}

const GRID = 'grid grid-cols-3 gap-0.5 sm:grid-cols-4 sm:gap-1 md:grid-cols-5 lg:grid-cols-6 2xl:grid-cols-8';

/** Smaller boxes than this (share of the frame) crop too soft for a tile. */
const MIN_CROP_AREA = 0.035;

function PlantPhoto({ item, ids, pos }: { item: BboxClusterItem; ids: string[]; pos: number }) {
  const boxes = item.boxes ?? [];
  // One clear plant: its crop. Several, or a small one: the photo itself,
  // positioned so the plants stay in the square.
  const crop = boxes.length === 1 && item.area >= MIN_CROP_AREA;
  const name = item.common_name || item.species || item.label;
  const date = item.captured_at
    ? new Date(item.captured_at).toLocaleDateString('en-US', { year: 'numeric', month: 'short', day: 'numeric' })
    : item.original_file_name;
  return (
    <PhotoTile
      assetId={item.asset_id}
      src={crop ? item.thumb_url : thumbUrl(item.asset_id, 'thumbnail')}
      position={crop ? undefined : framePosition(unionBox(boxes))}
      alt={`${name}, ${date}`}
      siblings={ids}
      pos={pos}
      caption={
        <>
          <span className="block text-[12.5px] font-medium">{date}</span>
          <span className="mt-0.5 flex justify-between gap-2 text-[11.5px] text-white/85">
            <span className="truncate">{name}</span>
            {item.species_score != null && <span className="tabular-nums">{Math.round(item.species_score * 100)}%</span>}
          </span>
        </>
      }
    />
  );
}
