// Minimal hash-route hook. We don't need a full router — three views
// (browse-list / browse-content / run) — and we want the back/forward
// buttons to work naturally. The history itself is written by lib/nav:
// one entry per user action, page and filters together.
//
//   #browse            → list of clusters / species / genus / family
//                        (filter cards, full-height)
//   #browse/content    → photo grid: one plant, one map place, or every
//                        photo when no filter is set (the Photos tab)
//   #map               → geotagged photos grouped into places on an
//                        OpenStreetMap view
//   #run               → params + status + logs (pipeline)

import { useEffect, useState } from 'react';
import { BOTANISENSE_ENABLED } from '../lib/features';
import { backIf, onUrlChange, pushUrl, withPhoto } from '../lib/nav';

export type View = 'browse-list' | 'browse-content' | 'map' | 'run' | 'botanisense';

/**
 * Parse the hash into a structured view.
 * `#browse`         → 'browse-list'
 * `#map`            → 'map'
 * `#run`            → 'run'
 * anything else     → 'browse-content' (default: the Photos tab)
 */
export function parseHashRoute(hash: string = window.location.hash): View {
  const h = hash.replace(/^#/, '').trim();
  if (h === 'run') return 'run';
  if (h === 'map') return 'map';
  // #botanisense = diary shelf, #botanisense/<tagId> = one diary,
  // #botanisense/all = every entry (the page reads the sub-path itself).
  if (BOTANISENSE_ENABLED && (h === 'botanisense' || h.startsWith('botanisense/'))) return 'botanisense';
  if (h === 'browse' || h === 'browse/') return 'browse-list';
  return 'browse-content';
}

export function useRoute(): View {
  const [view, setView] = useState<View>(() => parseHashRoute());
  useEffect(() => onUrlChange(() => setView(parseHashRoute())), []);
  return view;
}

export function hashFor(view: View): string {
  return view === 'browse-list' ? '#browse'
       : view === 'browse-content' ? '#browse/content'
       : `#${view}`;
}

/** Another page, filters unchanged. Closes an open photo. */
export function navigate(view: View): void {
  pushUrl(withPhoto(window.location.search, null), hashFor(view));
}

/** For "up" buttons: Back if the page was opened from `view`, else `fallback`. */
export function goUp(view: View, fallback: () => void): void {
  backIf(hash => parseHashRoute(hash) === view, fallback);
}
