// Opening, stepping and closing the photo viewer, each with its place in the
// browser history (see lib/nav).
import { useMemo } from 'react';
import { useApp } from '../state/AppContext';
import { leavePhoto, photoInUrl, pushPhoto, replacePhoto } from '../lib/nav';

export function useViewer() {
  const { dispatch } = useApp();
  return useMemo(
    () => ({
      /** Open a photo; `ids` is the list to step through (grid order). */
      open(assetId: string, ids?: string[] | null) {
        if (photoInUrl() === assetId) return;
        const list = ids?.includes(assetId) ? ids : null;
        pushPhoto(assetId, list);
        dispatch({ type: 'OPEN_MODAL', assetId, siblings: list });
      },
      /** Another photo of the same list. */
      step(assetId: string) {
        replacePhoto(assetId);
        dispatch({ type: 'OPEN_MODAL', assetId });
      },
      close() {
        dispatch({ type: 'CLOSE_MODAL' });
        leavePhoto();
      },
    }),
    [dispatch],
  );
}
