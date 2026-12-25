// Keeps the photo viewer's prev/next going past the loaded part of a
// windowed grid: near either end of what is loaded, the grid loads another
// page and the viewer's list grows with it. When the viewer closes, the grid
// scrolls to the photo that was last on screen.
import { useEffect, useRef } from 'react';
import { useApp } from '../state/AppContext';

const NEAR_END = 24;

interface PagedList {
  hasNext: boolean;
  hasPrev: boolean;
  loadNext: () => void;
  loadPrev: () => void;
}

export function useViewerPaging(ids: string[], list: PagedList) {
  const { state, dispatch } = useApp();
  const { open, assetId, siblings } = state.modal;
  const ours = useRef(false);
  const last = useRef<string | null>(null);

  // Was the viewer opened from this grid (and not, say, its map)?
  if (!open) ours.current = false;
  else if (siblings === ids) ours.current = true;

  useEffect(() => {
    if (!open || !ours.current || !assetId) return;
    if (siblings !== ids && ids.includes(assetId)) {
      dispatch({ type: 'SET_SIBLINGS', siblings: ids });
      return;
    }
    const i = ids.indexOf(assetId);
    if (i < 0) return;
    if (i >= ids.length - NEAR_END && list.hasNext) list.loadNext();
    else if (i < NEAR_END && list.hasPrev) list.loadPrev();
  }, [open, assetId, siblings, ids, list, dispatch]);

  const wasOurs = useRef(false);
  useEffect(() => {
    if (open) {
      wasOurs.current = ours.current;
      if (ours.current) last.current = assetId;
      return;
    }
    if (!wasOurs.current || !last.current) return;
    wasOurs.current = false;
    const el = document.getElementById(`card-${last.current}`);
    if (!el) return;
    const r = el.getBoundingClientRect();
    if (r.top < 120 || r.bottom > window.innerHeight - 40) el.scrollIntoView({ block: 'center' });
  }, [open, assetId]);
}
