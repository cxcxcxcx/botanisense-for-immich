// The Map tab's viewport: kept across tab switches (per browser tab), and
// settable from elsewhere ("Show on map" in the photo viewer).
export interface SavedView {
  lat: number;
  lng: number;
  zoom: number;
}

const KEY = 'botanisense:map-view';
const EVENT = 'botanisense:map-view';

export function readMapView(): SavedView | null {
  try {
    const raw = sessionStorage.getItem(KEY);
    return raw ? (JSON.parse(raw) as SavedView) : null;
  } catch {
    return null;
  }
}

export function saveMapView(v: SavedView): void {
  try {
    sessionStorage.setItem(KEY, JSON.stringify(v));
  } catch {
    /* private mode / quota: persistence is optional */
  }
}

/** Point the Map tab at a spot, whether or not it is on screen. */
export function showOnMap(lat: number, lng: number): void {
  const v = { lat, lng, zoom: 16 };
  saveMapView(v);
  window.dispatchEvent(new CustomEvent<SavedView>(EVENT, { detail: v }));
}

export function onShowOnMap(fn: (v: SavedView) => void): () => void {
  const h = (e: Event) => fn((e as CustomEvent<SavedView>).detail);
  window.addEventListener(EVENT, h);
  return () => window.removeEventListener(EVENT, h);
}
