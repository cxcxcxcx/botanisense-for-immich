// Keeps the photo viewer's prev/next going past the loaded part of a
// windowed grid: near either end of what is loaded, the grid loads another
// page and the viewer's list grows with it. When the viewer closes, the grid
// scrolls to the photo that was last on screen.
import { useEffect, useRef } from 'react';
import { useApp } from '../state/AppContext';
import { setPhotoList } from '../lib/nav';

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
  // The version of `ids` the viewer was given: it is ours while it steps
  // through that one (not a list of similar photos, or of a map).
  const given = useRef<string[] | null>(null);
  const last = useRef<string | null>(null);
  if (!open) given.current = null;
  else if (siblings === ids) given.current = ids;
  // No list at all: a reload with a photo open. Adopt it if it is in here.
  const ours = open && (siblings ? siblings === given.current : !!assetId && ids.includes(assetId));

  useEffect(() => {
    if (!ours || !assetId) return;
    if (siblings !== ids && ids.includes(assetId)) {
      setPhotoList(ids);
      dispatch({ type: 'SET_SIBLINGS', siblings: ids });
      return;
    }
    const i = ids.indexOf(assetId);
    if (i < 0) return;
    if (i >= ids.length - NEAR_END && list.hasNext) list.loadNext();
    else if (i < NEAR_END && list.hasPrev) list.loadPrev();
  }, [ours, assetId, siblings, ids, list, dispatch]);

  useEffect(() => {
    if (open) {
      if (ours) last.current = assetId;
      return;
    }
    const id = last.current;
    last.current = null;
    const el = id && document.getElementById(`card-${id}`);
    if (!el) return;
    const r = el.getBoundingClientRect();
    if (r.top < 120 || r.bottom > window.innerHeight - 40) el.scrollIntoView({ block: 'center' });
  }, [open, ours, assetId]);
}
