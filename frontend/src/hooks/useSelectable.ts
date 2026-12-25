// Multi-select gestures shared by every photo grid:
//   mouse  — the check mark on hover; Shift+click extends from the last pick
//   touch  — long-press to start, then tap to add or remove
// With nothing selected, a plain click/tap opens the photo.
import { useEffect, useRef, type MouseEvent, type PointerEvent } from 'react';
import { useApp, useSelection } from '../state/AppContext';

const LONG_PRESS_MS = 450;
let lastPicked: string | null = null;

export function useSelectable(assetId: string, order: string[] | undefined, onOpen: () => void) {
  const { dispatch } = useApp();
  const selection = useSelection();
  const selected = selection.has(assetId);
  const selecting = selection.size > 0;
  const timer = useRef<number | undefined>(undefined);
  const start = useRef<{ x: number; y: number } | null>(null);
  const longPressed = useRef(false);

  const cancel = () => {
    window.clearTimeout(timer.current);
    start.current = null;
  };
  useEffect(() => () => window.clearTimeout(timer.current), []);

  const toggle = (range = false) => {
    const from = range && lastPicked && order ? order.indexOf(lastPicked) : -1;
    const to = order?.indexOf(assetId) ?? -1;
    if (from >= 0 && to >= 0) {
      dispatch({ type: 'SELECT_RANGE', assetIds: order!.slice(Math.min(from, to), Math.max(from, to) + 1), selected: true });
    } else {
      dispatch({ type: 'TOGGLE_SELECT', assetId });
    }
    lastPicked = assetId;
  };

  return {
    selected,
    selecting,
    toggle,
    handlers: {
      onPointerDown: (e: PointerEvent) => {
        longPressed.current = false;
        if (e.pointerType === 'mouse') return;
        start.current = { x: e.clientX, y: e.clientY };
        timer.current = window.setTimeout(() => {
          longPressed.current = true;
          toggle();
          navigator.vibrate?.(15);
        }, LONG_PRESS_MS);
      },
      onPointerMove: (e: PointerEvent) => {
        const s = start.current;
        if (s && Math.hypot(e.clientX - s.x, e.clientY - s.y) > 10) cancel();
      },
      onPointerUp: cancel,
      onPointerCancel: cancel,
      // The long-press menu ("save image") would cover the selection.
      onContextMenu: (e: MouseEvent) => {
        if (longPressed.current || start.current) e.preventDefault();
      },
      onClick: (e: MouseEvent) => {
        if (longPressed.current) {
          longPressed.current = false;
          return;
        }
        if (selecting || e.shiftKey) toggle(e.shiftKey);
        else onOpen();
      },
    },
  };
}
