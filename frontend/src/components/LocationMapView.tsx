// Map view: photos with a location, grouped into places by distance and drawn
// as round thumbnails that merge and split with the zoom.
//
// The places come from the server (`map_clusters.py` + /api/map/clusters);
// which of them share a marker is decided here, per zoom level
// (lib/mapBubbles). Clicking a marker that covers a wide area zooms into it;
// a compact one opens the place panel: its dates, the plants photographed
// there and a preview of the photos, without leaving the map. "See all"
// opens the same set in the photo grid.
import { useEffect, useMemo, useRef, useState } from 'react';
import { TileLayer, useMap } from 'react-leaflet';
import L, { type Map as LeafletMap } from 'leaflet';
import 'leaflet/dist/leaflet.css';

import SafeMapContainer from './SafeMapContainer';
import { PhotoMarkers } from './PhotoMarkers';
import {
  applyLocationGuesses,
  clearLocationGuesses,
  getLocationGuesses,
  getMapClusters,
  getMapPlants,
  getResults,
} from '../api/endpoints';
import type { LocationGuessStats, MapClustersResponse, ResultRow } from '../api/types';
import { useModal, type Filters } from '../state/AppContext';
import { useViewer } from '../hooks/useViewer';
import { useCloseWatcher } from '../hooks/useCloseWatcher';
import { useUrlFilters } from '../hooks/useUrlFilters';
import { navigate } from '../hooks/useRoute';
import { thumbUrl } from '../lib/thumb';
import { selectPlaces, selectionFilters, type Bubble, type PlaceSelection } from '../lib/mapBubbles';
import { onShowOnMap, readMapView, saveMapView, type SavedView } from '../lib/mapView';

const OSM_TILE_URL = 'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png';
const OSM_ATTRIBUTION =
  '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>';

/** World view used until the first payload arrives (or when there is no GPS). */
const FALLBACK_CENTER: [number, number] = [25, 0];
const FALLBACK_ZOOM = 2;
const MAX_FIT_ZOOM = 14;
const MAX_ZOOM = 19;

/** A marker covering more ground than this zooms in instead of opening. */
const OPEN_WITHIN_M = 1500;

/** Photos previewed in the place panel (also the viewer's prev/next set). */
const PREVIEW = 60;

// The open place survives a trip to the grid and back, like the viewport.
// Its place ids belong to one setting of "estimated positions", so that is
// kept too.
let pageSelection: PlaceSelection | null = null;
let pageGuessed = true;

/** "Oct 2021 to Nov 2026", or the full date when it was all one day. */
function fmtRange(start: string | null, end: string | null): string {
  const parse = (iso: string | null) => {
    const d = iso ? new Date(iso) : null;
    return d && !Number.isNaN(d.getTime()) ? d : null;
  };
  const a = parse(start) ?? parse(end);
  const b = parse(end) ?? a;
  if (!a || !b) return '';
  const day = (d: Date) => d.toLocaleDateString('en-US', { year: 'numeric', month: 'short', day: 'numeric' });
  const month = (d: Date) => d.toLocaleDateString('en-US', { year: 'numeric', month: 'short' });
  if (day(a) === day(b)) return day(a);
  return month(a) === month(b) ? month(a) : `${month(a)} to ${month(b)}`;
}

function fmtCoords(lat: number, lng: number): string {
  return `${Math.abs(lat).toFixed(3)}°${lat >= 0 ? 'N' : 'S'} ${Math.abs(lng).toFixed(3)}°${lng >= 0 ? 'E' : 'W'}`;
}

const HOME_KM = 10;

/**
 * The places around "home": the place whose HOME_KM neighbourhood holds the
 * most photos, plus every place in that neighbourhood. A library with a few
 * trips abroad opens on where most photos were taken, not on a world view.
 */
export function homePoints(
  points: Array<[number, number]>,
  weights: number[],
): Array<[number, number]> {
  if (points.length <= 1) return points;
  const near = (a: [number, number], b: [number, number]) => {
    const dy = (a[0] - b[0]) * 111;
    const dx = (a[1] - b[1]) * 111 * Math.cos((a[0] * Math.PI) / 180);
    return dx * dx + dy * dy <= HOME_KM * HOME_KM;
  };
  let best = 0;
  let bestW = -1;
  points.forEach((p, i) => {
    let w = 0;
    points.forEach((q, j) => {
      if (near(p, q)) w += weights[j] ?? 1;
    });
    if (w > bestW || (w === bestW && (weights[i] ?? 1) > (weights[best] ?? 1))) {
      best = i;
      bestW = w;
    }
  });
  const center = points[best]!;
  return points.filter((q) => near(center, q));
}

/**
 * Frame the markers on the first data load only (the home area, not every
 * place), or restore the saved viewport. Later data changes keep the view;
 * "Fit all" is the explicit way to re-frame. Also keeps Leaflet's cached
 * container size honest: the map can mount mid-layout (modal animation).
 */
function FitToPlaces({ points, weights, initialView }: { points: Array<[number, number]>; weights: number[]; initialView: SavedView | null }) {
  const map = useMap();
  const latest = useRef({ points, weights });
  latest.current = { points, weights };
  const fitted = useRef(false);

  const fitOnce = () => {
    const { points: all, weights: w } = latest.current;
    if (fitted.current || all.length === 0) return;
    fitted.current = true;
    if (initialView) {
      map.setView([initialView.lat, initialView.lng], initialView.zoom, { animate: false });
      return;
    }
    map.fitBounds(homePoints(all, w), { padding: [48, 48], maxZoom: MAX_FIT_ZOOM, animate: false });
  };

  useEffect(() => {
    const observer = new ResizeObserver(() => {
      map.invalidateSize({ animate: false });
      fitOnce();
    });
    observer.observe(map.getContainer());
    return () => observer.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map]);

  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(fitOnce, [points, map]);
  return null;
}

/** Page variant: remember the viewport, and follow "Show on map". */
function PageView() {
  const map = useMap();
  useEffect(() => {
    const save = () => {
      const c = map.getCenter();
      saveMapView({ lat: c.lat, lng: c.lng, zoom: map.getZoom() });
    };
    map.on('moveend zoomend', save);
    const off = onShowOnMap(v => map.setView([v.lat, v.lng], v.zoom));
    return () => {
      map.off('moveend zoomend', save);
      off();
    };
  }, [map]);
  return null;
}

/** Slide a newly opened place out from under the panel. */
function KeepInView({ place, panel }: { place: PlaceSelection | null; panel: React.RefObject<HTMLElement> }) {
  const map = useMap();
  const id = place?.ids.join(',') ?? '';
  useEffect(() => {
    if (!place || !panel.current) return;
    const box = map.getContainer().getBoundingClientRect();
    const p = panel.current.getBoundingClientRect();
    const at = map.latLngToContainerPoint([place.latitude, place.longitude]);
    const side = p.height > box.height * 0.8 && p.width < box.width * 0.6;
    const free = side ? { x: (p.left - box.left) / 2, y: at.y } : { x: at.x, y: (p.top - box.top) / 2 };
    const hidden = side ? at.x > p.left - box.left - 50 : at.y > p.top - box.top - 50;
    if (hidden) map.panBy([at.x - free.x, at.y - free.y]);
    // Only when another place opens; panning afterwards is the user's.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id, map]);
  return null;
}

/** Browse facets a scoped map (the grid's map dialog) may apply. */
export type MapScope = Pick<
  Filters,
  | 'cluster_id'
  | 'supergroup'
  | 'species'
  | 'genus'
  | 'family'
  | 'has_person'
  | 'plantae'
  | 'include_non_plants'
>;

export interface LocationMapViewProps {
  /** Facets to scope the map to. Omit on the Map tab: it must not inherit
   *  whatever the Browse tab happens to be filtered to. */
  scope?: MapScope;
  /** 'page' fills the viewport; 'modal' fits inside the grid's map dialog. */
  variant?: 'page' | 'modal';
  /** "See all" handler for the scoped dialog, which keeps its scope. */
  onOpenInGrid?: (patch: Partial<Filters>) => void;
}

const ghost =
  'flex h-9 items-center gap-1.5 rounded-full bg-bg-1/95 text-[13px] text-fg-0 shadow-[0_2px_10px_rgba(0,0,0,0.25)] backdrop-blur hover:text-fg focus:outline-none focus-visible:ring-2 focus-visible:ring-accent';

export function LocationMapView({ scope, variant = 'page', onOpenInGrid }: LocationMapViewProps = {}) {
  const setFilters = useUrlFilters();
  const modal = useModal();
  const page = variant === 'page';
  const [initialView] = useState<SavedView | null>(() => (page ? readMapView() : null));
  const mapRef = useRef<LeafletMap | null>(null);
  const panelRef = useRef<HTMLElement | null>(null);
  const [data, setData] = useState<MapClustersResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  // Inferred coordinates (location_guesses): shown by default.
  const [includeGuessed, setIncludeGuessed] = useState(page ? pageGuessed : true);
  const [dataVersion, setDataVersion] = useState(0);
  const [selected, setSelectedState] = useState<PlaceSelection | null>(page ? pageSelection : null);
  const setSelected = (s: PlaceSelection | null) => {
    setSelectedState(s);
    if (page) pageSelection = s;
  };
  const guessed = includeGuessed ? 'include' : 'exclude';

  const facets = useMemo(
    () => ({
      cluster_id: scope?.cluster_id,
      cluster_group: scope?.supergroup,
      species: scope?.species,
      genus: scope?.genus,
      family: scope?.family,
      has_person: scope?.has_person,
      plantae: scope?.plantae,
      include_non_plants: scope?.include_non_plants,
    }),
    [scope?.cluster_id, scope?.supergroup, scope?.species, scope?.genus, scope?.family, scope?.has_person, scope?.plantae, scope?.include_non_plants],
  );

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    getMapClusters({ granularity: 'fine', min_photos: 1, guessed, ...facets })
      .then(r => {
        if (cancelled) return;
        setData(r);
        setError(null);
      })
      .catch((e: unknown) => {
        if (!cancelled) setError(e instanceof Error ? e.message : 'the server did not answer');
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => { cancelled = true; };
  }, [guessed, facets, dataVersion]);

  const places = useMemo(() => data?.clusters ?? [], [data]);
  const points = useMemo(() => places.map(p => [p.latitude, p.longitude] as [number, number]), [places]);
  const weights = useMemo(() => places.map(p => p.count), [places]);
  const selectedIds = useMemo(() => new Set(selected?.ids), [selected]);

  const pick = (b: Bubble) => {
    const s = selectPlaces(b.places);
    const map = mapRef.current;
    if (map && s.radius_m > OPEN_WITHIN_M && map.getZoom() < 15) {
      const bounds = L.latLngBounds(b.places.map(p => [p.latitude, p.longitude] as [number, number]));
      // Zooming in that barely changes the picture is a wasted tap: open it.
      if (Math.min(15, map.getBoundsZoom(bounds, false, L.point(60, 60))) >= map.getZoom() + 2) {
        setSelected(null);
        map.flyToBounds(bounds, { padding: [30, 30], maxZoom: 15, duration: 0.6 });
        return;
      }
    }
    setSelected(s);
  };

  useCloseWatcher(page && selected != null && !modal.open, () => setSelected(null));
  // Escape closes the place panel (the photo viewer on top handles its own).
  useEffect(() => {
    if (!selected || !page || modal.open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !e.defaultPrevented) setSelected(null);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected, page, modal.open]);

  const fitAll = () => {
    if (points.length === 0) return;
    setSelected(null);
    mapRef.current?.flyToBounds(points, { padding: [60, 60], maxZoom: MAX_FIT_ZOOM, duration: 0.8 });
  };

  const openInGrid = () => {
    if (!selected) return;
    const patch = selectionFilters(selected, guessed);
    if (onOpenInGrid) {
      onOpenInGrid(patch);
      return;
    }
    // From the Map tab this is a fresh browse: drop any leftover facets.
    setFilters({
      cluster_id: undefined, supergroup: undefined, species: undefined, genus: undefined, family: undefined,
      has_person: undefined, plantae: undefined, include_non_plants: false,
      ...patch,
    }, 'browse-content');
  };

  const regroup = () => {
    // Place ids are positions in the server's list; new data, new ids.
    setSelected(null);
    setDataVersion(v => v + 1);
  };

  return (
    <section
      aria-label="Photo map"
      className={`relative isolate overflow-hidden bg-bg-2 ${page ? '' : 'rounded-xl'}`}
      style={page ? { height: 'calc(100dvh - var(--header-h, 56px) - var(--nav-h))', minHeight: 420 } : { height: 'min(74vh, 780px)', minHeight: 360 }}
    >
      <SafeMapContainer
        ref={mapRef}
        center={initialView ? [initialView.lat, initialView.lng] : FALLBACK_CENTER}
        zoom={initialView?.zoom ?? FALLBACK_ZOOM}
        minZoom={2}
        maxZoom={MAX_ZOOM}
        worldCopyJump
        scrollWheelZoom
        className="h-full w-full"
        attributionControl
      >
        <TileLayer attribution={OSM_ATTRIBUTION} url={OSM_TILE_URL} maxZoom={MAX_ZOOM} />
        <FitToPlaces points={points} weights={weights} initialView={initialView} />
        {page && <PageView />}
        <PhotoMarkers places={places} selectedIds={selectedIds} onPick={pick} />
        <KeepInView place={selected} panel={panelRef} />
      </SafeMapContainer>

      <div className="absolute top-3 left-14 z-[500] flex items-center gap-2">
        <button type="button" className={`${ghost} px-3.5`} onClick={fitAll} title="Zoom out to every place with photos" disabled={points.length === 0}>
          {data && data.photo_count > 0 ? (
            <>
              <strong className="font-semibold text-fg">{data.photo_count.toLocaleString()}</strong> photos on the map
            </>
          ) : loading ? 'Loading places…' : 'No places yet'}
        </button>
        <MapOptions
          data={data}
          includeGuessed={includeGuessed}
          onIncludeGuessed={v => {
            setSelected(null);
            setIncludeGuessed(v);
            if (page) pageGuessed = v;
          }}
          onChanged={regroup}
        />
      </div>

      {error && (
        <p className="absolute bottom-8 left-1/2 z-[500] m-0 -translate-x-1/2 rounded-full bg-bg-1/95 px-4 py-2 text-[13px] text-score-red shadow-lg">
          Could not load the map: {error}
        </p>
      )}
      {!loading && !error && places.length === 0 && (
        <div className="pointer-events-none absolute inset-0 z-[400] flex items-center justify-center p-6">
          <div className="max-w-sm rounded-2xl bg-bg-1/95 px-6 py-5 text-center shadow-2xl backdrop-blur">
            <h2 className="m-0 font-display text-[22px] text-fg">No photos with a location</h2>
            <p className="mt-2 mb-0 text-[13.5px] leading-relaxed text-fg-1">
              The map uses the GPS position stored in your photos. “Read dates and GPS” on the Run page gets it from Immich.
            </p>
          </div>
        </div>
      )}

      {selected && (
        <PlacePanel
          key={selected.ids.join(',')}
          panelRef={panelRef}
          place={selected}
          facets={facets}
          guessed={guessed}
          showPlants={page}
          onSeeAll={openInGrid}
          onClose={() => setSelected(null)}
        />
      )}
    </section>
  );
}

/** What the map shows and where the positions come from. */
function MapOptions({ data, includeGuessed, onIncludeGuessed, onChanged }: {
  data: MapClustersResponse | null;
  includeGuessed: boolean;
  onIncludeGuessed: (v: boolean) => void;
  onChanged: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [stats, setStats] = useState<LocationGuessStats | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const box = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    getLocationGuesses().then(setStats).catch(() => { /* no count shown */ });
    const onDown = (e: PointerEvent) => {
      if (!box.current?.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener('pointerdown', onDown, true);
    return () => document.removeEventListener('pointerdown', onDown, true);
  }, [open]);

  const run = async (work: () => Promise<unknown>) => {
    setBusy(true);
    setError(null);
    try {
      await work();
      setStats(await getLocationGuesses());
      onChanged();
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };
  const has = !!stats && stats.total > 0;

  return (
    <div ref={box} className="relative">
      <button type="button" className={`${ghost} w-9 justify-center`} aria-label="Map options" aria-expanded={open} title="Map options" onClick={() => setOpen(o => !o)}>
        <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden="true">
          <path d="M4 7h10M18 7h2M4 17h2M10 17h10" /><circle cx="16" cy="7" r="2" /><circle cx="8" cy="17" r="2" />
        </svg>
      </button>
      {open && (
        <div className="absolute top-11 right-0 w-[290px] rounded-2xl bg-bg-1 p-4 text-[13px] text-fg-1 shadow-[0_12px_40px_rgba(0,0,0,0.4)] ring-1 ring-line sm:right-auto sm:left-0">
          <label className="flex cursor-pointer items-start gap-2.5 text-fg">
            <input type="checkbox" className="mt-0.5 h-4 w-4 accent-[rgb(var(--c-accent-dark))]" checked={includeGuessed} onChange={e => onIncludeGuessed(e.target.checked)} />
            <span>
              Show estimated positions
              <span className="mt-0.5 block text-[12.5px] leading-relaxed text-fg-1">
                Photos without GPS, placed by others taken within 15 minutes of them.
              </span>
            </span>
          </label>
          <div className="mt-3 flex items-center gap-4 pl-[26px]">
            <button type="button" className="text-accent hover:underline disabled:opacity-50" disabled={busy} onClick={() => run(applyLocationGuesses)}>
              {busy ? 'Working…' : has ? 'Estimate again' : 'Estimate now'}
            </button>
            {has && (
              <button
                type="button"
                className="text-fg-1 hover:text-fg hover:underline disabled:opacity-50"
                disabled={busy}
                onClick={() => {
                  if (window.confirm(`Remove all ${stats.total.toLocaleString()} estimated positions? GPS positions stay.`)) void run(clearLocationGuesses);
                }}
              >
                Remove
              </button>
            )}
          </div>
          {error && <p className="mt-2 mb-0 text-score-red">{error}</p>}
          {data && (
            <dl className="mt-4 mb-0 grid grid-cols-[1fr_auto] gap-y-1 border-t border-line pt-3 tabular-nums">
              <dt>Places</dt><dd className="m-0 text-fg">{data.cluster_count.toLocaleString()}</dd>
              <dt>Estimated positions</dt><dd className="m-0 text-fg">{data.guessed_photos.toLocaleString()}</dd>
              <dt>Photos without a location</dt><dd className="m-0 text-fg">{data.unlocated.toLocaleString()}</dd>
            </dl>
          )}
        </div>
      )}
    </div>
  );
}

/** One place (or several merged ones): right side on wide screens, bottom
 *  sheet on phones. */
function PlacePanel({ place, facets, guessed, showPlants, panelRef, onSeeAll, onClose }: {
  place: PlaceSelection;
  facets: Record<string, string | number | boolean | undefined>;
  guessed: 'include' | 'exclude';
  showPlants: boolean;
  panelRef: React.MutableRefObject<HTMLElement | null>;
  onSeeAll: () => void;
  onClose: () => void;
}) {
  const viewer = useViewer();
  const setFilters = useUrlFilters();
  const [rows, setRows] = useState<ResultRow[] | null>(null);
  const [total, setTotal] = useState(place.count);
  const [plants, setPlants] = useState<{ cluster_id: number; name: string; count: number }[]>([]);
  const [error, setError] = useState<string | null>(null);

  // The panel is keyed by place, so this runs once per place.
  useEffect(() => {
    let cancelled = false;
    const q = { place_id: place.ids.join(','), place_granularity: 'fine' as const, place_min_photos: 1, place_guessed: guessed };
    getResults({ page: 0, page_size: PREVIEW, sort: 'time', ...facets, ...q })
      .then(r => {
        if (cancelled) return;
        setRows(r.results);
        setTotal(r.pagination.total);
      })
      .catch((e: unknown) => {
        if (!cancelled) setError(e instanceof Error ? e.message : String(e));
      });
    if (showPlants) {
      getMapPlants(q)
        .then(r => { if (!cancelled) setPlants(r.plants); })
        .catch(() => { /* the photos are enough */ });
    }
    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const ids = rows?.map(r => r.asset_id) ?? [];
  const photos = `${total.toLocaleString()} photo${total === 1 ? '' : 's'}`;
  const facts = [
    place.visits && place.visits > 1 ? `${place.visits} visits` : '',
    place.guessed_count > 0 ? `${place.guessed_count.toLocaleString()} estimated` : '',
    fmtCoords(place.latitude, place.longitude),
  ].filter(Boolean);
  const tile = 'group relative h-[118px] w-[118px] shrink-0 snap-start overflow-hidden rounded-md bg-bg-2 focus:outline-none focus-visible:ring-2 focus-visible:ring-accent sm:aspect-square sm:h-auto sm:w-auto';

  return (
    <aside
      ref={panelRef}
      aria-label={`Photos at this place (${photos})`}
      className="absolute inset-x-0 bottom-0 z-[600] flex flex-col rounded-t-2xl bg-bg-1/97 pt-4 shadow-[0_0_40px_rgba(0,0,0,0.4)] backdrop-blur sm:inset-y-3 sm:right-3 sm:left-auto sm:w-[400px] sm:rounded-2xl sm:pt-5"
      style={{ backgroundColor: 'rgb(var(--c-bg-1) / 0.97)' }}
    >
      <div className="flex shrink-0 items-start gap-3 px-4 sm:px-5">
        <div className="min-w-0 flex-1">
          <h2 className="m-0 font-display text-[23px] font-semibold leading-tight text-fg sm:text-[27px]">{fmtRange(place.start, place.end) || photos}</h2>
          <p className="mt-1.5 mb-0 text-[12.5px] text-fg-1">{facts.join('  ·  ')}</p>
        </div>
        <button type="button" aria-label="Close place" title="Close (Esc)" onClick={onClose} className="-mt-1 -mr-1 flex h-9 w-9 shrink-0 items-center justify-center rounded-full text-fg-1 hover:bg-bg-2 hover:text-fg focus:outline-none focus-visible:ring-2 focus-visible:ring-accent">
          <svg viewBox="0 0 16 16" width="15" height="15" aria-hidden="true"><path d="M3.5 3.5l9 9M12.5 3.5l-9 9" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" /></svg>
        </button>
      </div>

      {plants.length > 0 && (
        <div className="no-scrollbar mt-3 flex shrink-0 gap-1.5 overflow-x-auto px-4 sm:flex-wrap sm:px-5" aria-label="Plants here">
          {plants.map((p, i) => (
            <button
              key={p.cluster_id}
              type="button"
              className={`chip shrink-0 ${i > 7 ? 'sm:hidden' : ''}`}
              title={`${p.count.toLocaleString()} of these photos. Open all photos of ${p.name}.`}
              onClick={() => {
                setFilters({ group_by: 'cluster', cluster_id: p.cluster_id, page: 0 }, 'browse-content');
              }}
            >
              {p.name} <span className="chip-count">{p.count.toLocaleString()}</span>
            </button>
          ))}
        </div>
      )}

      {error ? (
        <p className="m-0 px-5 py-4 text-[13px] text-score-red">Could not load these photos: {error}</p>
      ) : (
        <div className="no-scrollbar mt-3 min-h-0 snap-x scroll-px-4 overflow-x-auto px-4 sm:flex-1 sm:overflow-x-hidden sm:overflow-y-auto sm:px-5">
          <div className="flex w-max gap-1 sm:grid sm:w-auto sm:grid-cols-3">
          {rows
            ? rows.map(row => (
                <button
                  key={row.asset_id}
                  type="button"
                  className={tile}
                  title={row.location_guessed ? 'Position estimated from photos taken around the same time' : undefined}
                  aria-label={`Open ${row.original_file_name}`}
                  onClick={() => viewer.open(row.asset_id, ids)}
                >
                  <img src={thumbUrl(row.asset_id, 'thumbnail')} alt="" loading="lazy" className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-[1.04]" />
                </button>
              ))
            : Array.from({ length: Math.min(12, place.count) }, (_, k) => <div key={k} aria-hidden="true" className={`${tile} shimmer`} />)}
          </div>
        </div>
      )}

      <div className="shrink-0 p-4 sm:px-5">
        <button
          type="button"
          onClick={onSeeAll}
          className="flex h-11 w-full items-center justify-center rounded-full bg-accent-dark text-[14px] font-medium text-white transition-colors hover:bg-accent-hover focus:outline-none focus-visible:ring-2 focus-visible:ring-accent"
        >
          {total > 1 ? `See all ${photos}` : 'Open in the photo grid'}
        </button>
      </div>
    </aside>
  );
}
