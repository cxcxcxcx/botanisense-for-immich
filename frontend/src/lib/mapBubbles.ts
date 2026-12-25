// Map bubbles: places closer together on screen than one marker's width are
// drawn as one, and split again as the map zooms in. Positions are Leaflet
// world pixels at the current zoom, so panning never regroups anything.
import type { Filters } from '../state/AppContext';
import type { MapCluster } from '../api/types';

export interface Bubble {
  /** Biggest place first; it gives the bubble its position and photo. */
  places: MapCluster[];
  count: number;
}

export function groupPlaces(places: MapCluster[], at: (p: MapCluster) => { x: number; y: number }, radius: number): Bubble[] {
  const sorted = [...places].sort((a, b) => b.count - a.count || a.id.localeCompare(b.id));
  const cells = new Map<string, { x: number; y: number; bubble: Bubble }[]>();
  const out: Bubble[] = [];
  for (const place of sorted) {
    const { x, y } = at(place);
    const cx = Math.floor(x / radius);
    const cy = Math.floor(y / radius);
    let best: Bubble | null = null;
    let bestD = radius * radius;
    for (let i = cx - 1; i <= cx + 1; i++) {
      for (let j = cy - 1; j <= cy + 1; j++) {
        for (const s of cells.get(`${i}:${j}`) ?? []) {
          const d = (s.x - x) ** 2 + (s.y - y) ** 2;
          if (d < bestD) {
            best = s.bubble;
            bestD = d;
          }
        }
      }
    }
    if (best) {
      best.places.push(place);
      best.count += place.count;
      continue;
    }
    const bubble: Bubble = { places: [place], count: place.count };
    out.push(bubble);
    const key = `${cx}:${cy}`;
    const cell = cells.get(key);
    if (cell) cell.push({ x, y, bubble });
    else cells.set(key, [{ x, y, bubble }]);
  }
  return out;
}

const M_PER_DEG = 111_320;

function metres(a: { latitude: number; longitude: number }, b: { latitude: number; longitude: number }): number {
  const dy = (a.latitude - b.latitude) * M_PER_DEG;
  const dx = (a.longitude - b.longitude) * M_PER_DEG * Math.cos((a.latitude * Math.PI) / 180);
  return Math.hypot(dx, dy);
}

/** One or more places opened together. */
export interface PlaceSelection {
  ids: string[];
  latitude: number;
  longitude: number;
  /** Covers every photo of every place in the selection. */
  radius_m: number;
  count: number;
  start: string | null;
  end: string | null;
  guessed_count: number;
  /** Separate trips; only known for a single place. */
  visits: number | null;
}

export function selectPlaces(places: MapCluster[]): PlaceSelection {
  const first = places[0]!;
  const dates = (pick: 'start' | 'end') => places.map(p => p[pick]).filter((d): d is string => !!d).sort();
  return {
    ids: places.map(p => p.id),
    latitude: first.latitude,
    longitude: first.longitude,
    radius_m: Math.max(...places.map(p => metres(first, p) + p.radius_m)),
    count: places.reduce((n, p) => n + p.count, 0),
    start: dates('start')[0] ?? null,
    end: dates('end').at(-1) ?? null,
    guessed_count: places.reduce((n, p) => n + p.guessed_count, 0),
    visits: places.length === 1 ? first.visits : null,
  };
}

/** Browse filters for exactly the photos of a selection. The disk only gives
 *  the grid its title; membership comes from the place ids. */
export function selectionFilters(s: PlaceSelection, guessed: 'include' | 'exclude'): Partial<Filters> {
  return {
    near_lat: s.latitude,
    near_lng: s.longitude,
    near_radius: Math.min(50_000, Math.ceil(s.radius_m * 1.05) + 5),
    place_id: s.ids.join(','),
    place_granularity: 'fine',
    place_min_photos: 1,
    place_guessed: guessed === 'exclude' ? 'exclude' : undefined,
    page: 0,
  };
}
