// Where one plant was photographed. `PlantMiniMap` is a still preview for
// the plant page header; `PlantMap` is the full map in a dialog, where a
// marker opens its photos in the viewer.
import { useEffect, useMemo, useRef } from 'react';
import { CircleMarker, TileLayer, useMap } from 'react-leaflet';
import type { Map as LeafletMap } from 'leaflet';
import 'leaflet/dist/leaflet.css';
import type { MapCluster, PlantProfile } from '../api/types';
import { useApp } from '../state/AppContext';
import { selectPlaces, type Bubble } from '../lib/mapBubbles';
import { homePoints } from './LocationMapView';
import { PhotoMarkers } from './PhotoMarkers';
import SafeMapContainer from './SafeMapContainer';

type Point = PlantProfile['points'][number];

const TILES = 'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png';
const CREDIT = '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>';

function Fit({ points, pad, maxZoom }: { points: [number, number][]; pad: number; maxZoom: number }) {
  const map = useMap();
  useEffect(() => {
    const fit = () => {
      map.invalidateSize({ animate: false });
      if (points.length > 0) map.fitBounds(points, { padding: [pad, pad], maxZoom, animate: false });
    };
    fit();
    const ro = new ResizeObserver(fit);
    ro.observe(map.getContainer());
    return () => ro.disconnect();
  }, [map, points, pad, maxZoom]);
  return null;
}

export function PlantMiniMap({ points, onOpen }: { points: Point[]; onOpen: () => void }) {
  const at = useMemo(() => points.map(p => [p.lat, p.lng] as [number, number]), [points]);
  const home = useMemo(() => homePoints(at, at.map(() => 1)), [at]);
  return (
    <div className="group relative isolate h-full overflow-hidden rounded-xl bg-bg-2">
      <SafeMapContainer
        center={at[0]!}
        zoom={10}
        preferCanvas
        zoomControl={false}
        dragging={false}
        scrollWheelZoom={false}
        doubleClickZoom={false}
        touchZoom={false}
        keyboard={false}
        className="h-full w-full"
      >
        <TileLayer url={TILES} attribution={CREDIT} />
        <Fit points={home} pad={22} maxZoom={13} />
        {at.map((p, i) => (
          <CircleMarker key={i} center={p} radius={5} interactive={false} pathOptions={{ color: '#fff', weight: 1.5, fillColor: '#277e4a', fillOpacity: 1 }} />
        ))}
      </SafeMapContainer>
      <button
        type="button"
        onClick={onOpen}
        aria-label={`Open the map of ${points.length.toLocaleString()} photos`}
        className="absolute inset-0 z-[500] cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-inset"
      >
        <span className="absolute top-2.5 left-2.5 rounded-full bg-bg-1/95 px-3 py-1.5 text-[12.5px] text-fg shadow-[0_2px_10px_rgba(0,0,0,0.25)] transition-colors group-hover:bg-accent-dark group-hover:text-white">
          {points.length.toLocaleString()} on the map
        </span>
      </button>
    </div>
  );
}

export function PlantMap({ points }: { points: Point[] }) {
  const { dispatch } = useApp();
  const mapRef = useRef<LeafletMap | null>(null);
  const at = useMemo(() => points.map(p => [p.lat, p.lng] as [number, number]), [points]);
  const home = useMemo(() => homePoints(at, at.map(() => 1)), [at]);
  const places = useMemo<MapCluster[]>(
    () => points.map(p => ({
      id: p.asset_id, latitude: p.lat, longitude: p.lng, count: 1, radius_m: 0, sample_asset_id: p.asset_id,
      start: p.captured_at, end: p.captured_at, visits: 1, guessed_count: 0,
    })),
    [points],
  );
  const pick = (b: Bubble) => {
    const map = mapRef.current;
    if (map && selectPlaces(b.places).radius_m > 400 && map.getZoom() < 16) {
      map.flyToBounds(b.places.map(p => [p.latitude, p.longitude] as [number, number]), { padding: [70, 70], maxZoom: 16, duration: 0.6 });
      return;
    }
    const ids = [...b.places].sort((x, y) => (y.start ?? '').localeCompare(x.start ?? '')).map(p => p.id);
    dispatch({ type: 'OPEN_MODAL', assetId: b.places[0]!.id, siblings: ids });
  };
  return (
    <div className="relative isolate h-[min(74vh,780px)] overflow-hidden rounded-xl bg-bg-2">
      <SafeMapContainer ref={mapRef} center={at[0] ?? [25, 0]} zoom={10} minZoom={2} worldCopyJump scrollWheelZoom className="h-full w-full">
        <TileLayer url={TILES} attribution={CREDIT} />
        <Fit points={home} pad={50} maxZoom={15} />
        <PhotoMarkers places={places} onPick={pick} />
      </SafeMapContainer>
      {home.length < at.length && (
        <button
          type="button"
          onClick={() => mapRef.current?.flyToBounds(at, { padding: [60, 60], duration: 0.8 })}
          className="absolute top-3 left-14 z-[500] h-9 rounded-full bg-bg-1/95 px-3.5 text-[13px] text-fg shadow-[0_2px_10px_rgba(0,0,0,0.25)] hover:bg-bg-2"
        >
          Show all {at.length.toLocaleString()}
        </button>
      )}
    </div>
  );
}
