// Lets Android's Back gesture (and Escape) close an overlay that is not a
// native <dialog>, instead of leaving the page. Where the browser has no
// CloseWatcher, the overlay's own close button and Escape handling remain.
import { useEffect, useRef } from 'react';

interface Watcher { onclose: (() => void) | null; destroy: () => void }

export function useCloseWatcher(open: boolean, onClose: () => void): void {
  const cb = useRef(onClose);
  cb.current = onClose;
  useEffect(() => {
    const Ctor = (window as unknown as { CloseWatcher?: new () => Watcher }).CloseWatcher;
    if (!open || !Ctor) return;
    const w = new Ctor();
    w.onclose = () => cb.current();
    return () => w.destroy();
  }, [open]);
}
