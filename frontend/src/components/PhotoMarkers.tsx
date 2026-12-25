// Places on the map as round photos with a count. Nearby places share one
// marker until the map is zoomed in far enough to tell them apart.
import { useEffect, useMemo, useState } from 'react';
import { Marker, useMap, useMapEvents } from 'react-leaflet';
import L from 'leaflet';
import type { MapCluster } from '../api/types';
import { groupPlaces, type Bubble } from '../lib/mapBubbles';
import { thumbUrl } from '../lib/thumb';

const MIN_PX = 42;
const MAX_PX = 74;
/** Centre distance under which two places share a marker. */
const MERGE_PX = 60;

function sizeFor(count: number, max: number): number {
  const t = max <= 1 ? 0 : Math.min(1, Math.log1p(count - 1) / Math.log1p(max));
  return Math.round(MIN_PX + t * (MAX_PX - MIN_PX));
}

function iconFor(b: Bubble, max: number, selected: boolean): L.DivIcon {
  const size = sizeFor(b.count, max);
  const el = document.createElement('div');
  const id = b.places[0]!.sample_asset_id;
  if (id) {
    const img = document.createElement('img');
    img.src = thumbUrl(id, 'thumbnail');
    img.alt = '';
    img.draggable = false;
    el.append(img);
  }
  if (b.count > 1) {
    const n = document.createElement('b');
    n.textContent = b.count.toLocaleString();
    el.append(n);
  }
  return L.divIcon({
    html: el,
    className: `photo-marker${selected ? ' is-selected' : ''}`,
    iconSize: [size, size],
  });
}

interface Props {
  places: MapCluster[];
  selectedIds?: ReadonlySet<string> | undefined;
  onPick: (bubble: Bubble) => void;
}

export function PhotoMarkers({ places, selectedIds, onPick }: Props) {
  const map = useMap();
  const [view, setView] = useState(() => ({ zoom: map.getZoom(), bounds: map.getBounds().pad(0.3) }));
  const update = () => setView({ zoom: map.getZoom(), bounds: map.getBounds().pad(0.3) });
  useMapEvents({ moveend: update, zoomend: update, resize: update });
  // The first fit may finish before the listeners are attached.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(update, [places]);

  const bubbles = useMemo(
    () => groupPlaces(places, p => map.project([p.latitude, p.longitude], view.zoom), MERGE_PX),
    [places, map, view.zoom],
  );
  const max = useMemo(() => bubbles.reduce((m, b) => Math.max(m, b.count), 1), [bubbles]);

  return (
    <>
      {bubbles
        .filter(b => view.bounds.contains([b.places[0]!.latitude, b.places[0]!.longitude]))
        .map(b => (
          <PhotoMarker
            key={b.places[0]!.id}
            bubble={b}
            max={max}
            selected={!!selectedIds && b.places.some(p => selectedIds.has(p.id))}
            onPick={onPick}
          />
        ))}
    </>
  );
}

function PhotoMarker({ bubble, max, selected, onPick }: { bubble: Bubble; max: number; selected: boolean; onPick: (b: Bubble) => void }) {
  const icon = useMemo(() => iconFor(bubble, max, selected), [bubble, max, selected]);
  const first = bubble.places[0]!;
  return (
    <Marker
      position={[first.latitude, first.longitude]}
      icon={icon}
      zIndexOffset={selected ? 5000 : bubble.count}
      title={`${bubble.count.toLocaleString()} photo${bubble.count === 1 ? '' : 's'}`}
      eventHandlers={{ click: () => onPick(bubble) }}
    />
  );
}
