// A window of pages over a long server-sorted list, so a grid can jump to
// any position (the scroll bar) instead of only appending from the top.
//
// The window is [firstPage, lastPage]. Scrolling near the bottom appends the
// next page; near the top, prepends the previous one while keeping the
// visible cards where they were. jumpTo(offset) loads the page holding
// `offset` (dropping the old window when it's outside it) and scrolls the
// card at `offset` to the top.
//
// Cards must carry `data-pos={global index}` and be direct children of the
// element given to `containerRef`.
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import type { Pagination, ScrollIndex } from '../api/types';
import { pageKey } from '../lib/nav';

/** First visible card and its top edge, per history entry and list, so Back
 *  returns to where the list was left. */
const places = new Map<string, { pos: number; top: number }>();
const HOLD_MS = 1500;

export interface WindowPage<T, M> {
  items: T[];
  pagination: Pagination;
  scroll_index?: ScrollIndex;
  /** The raw response (the first one is kept as `meta`). */
  raw: M;
}

interface Options<T, M> {
  /** Fetch one page; `withIndex` is true for the first request of a list. */
  fetchPage: (page: number, withIndex: boolean) => Promise<WindowPage<T, M>>;
  pageSize: number;
  /** Changes whenever the list itself changes (filters, sort) → restart. */
  listKey: string;
  enabled?: boolean;
  startPage?: number;
  /** Height covered by sticky bars at the top of the viewport. */
  topInset?: () => number;
  onError?: (e: unknown) => void;
}

export function stickyBottom(): number {
  let bottom = 0;
  document.querySelectorAll<HTMLElement>('.back-bar, .sticky-toolbar, header.sticky').forEach(el => {
    const r = el.getBoundingClientRect();
    // Sticky bars sit at the top; a bar scrolled far down the page is not one.
    if (r.top < 300 && r.bottom > bottom) bottom = r.bottom;
  });
  return bottom;
}

/** Index of the first child whose bottom is below `y` (children in order). */
function firstBelow(children: HTMLCollection, y: number): number {
  let lo = 0;
  let hi = children.length - 1;
  let ans = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if ((children[mid] as HTMLElement).getBoundingClientRect().bottom > y) {
      ans = mid;
      hi = mid - 1;
    } else {
      lo = mid + 1;
    }
  }
  return ans;
}

export function useWindowedPages<T, M>({
  fetchPage,
  pageSize,
  listKey,
  enabled = true,
  startPage = 0,
  topInset = stickyBottom,
  onError,
}: Options<T, M>) {
  const [items, setItems] = useState<T[]>([]);
  const [firstPage, setFirstPage] = useState(startPage);
  const [lastPage, setLastPage] = useState(startPage);
  const [totalPages, setTotalPages] = useState(0);
  const [index, setIndex] = useState<ScrollIndex | null>(null);
  const [meta, setMeta] = useState<M | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<Error | null>(null);
  const [busy, setBusy] = useState<'prev' | 'next' | 'jump' | null>(null);
  const [position, setPosition] = useState(0);
  const containerRef = useRef<HTMLDivElement | null>(null);
  // Bumped on every restart / jump; late responses of an older window drop.
  const gen = useRef(0);
  const busyRef = useRef(false);
  // After a prepend: keep this card where it was. After a jump: bring it up.
  const anchor = useRef<{ pos: number; top: number } | null>(null);
  const scrollTarget = useRef<number | null>(null);
  const fetchRef = useRef(fetchPage);
  fetchRef.current = fetchPage;
  const onErrorRef = useRef(onError);
  onErrorRef.current = onError;
  const insetRef = useRef(topInset);
  insetRef.current = topInset;
  const listRef = useRef(listKey);
  listRef.current = listKey;
  const hold = useRef<(() => void) | null>(null);
  const state = useRef({ firstPage, lastPage, totalPages });
  state.current = { firstPage, lastPage, totalPages };

  const cardAt = (pos: number) =>
    containerRef.current?.querySelector<HTMLElement>(`:scope > [data-pos="${pos}"]`) ?? null;

  const scrollCardToTop = (pos: number, behavior: ScrollBehavior = 'auto') => {
    const el = cardAt(pos);
    if (!el) return false;
    const top = el.getBoundingClientRect().top + window.scrollY - insetRef.current() - 8;
    window.scrollTo({ top: Math.max(0, top), behavior });
    return true;
  };

  // What sits above the list (a plant's header) loads on its own time: keep
  // the restored card in place until that settles or the user scrolls.
  const holdAt = (a: { pos: number; top: number }) => {
    hold.current?.();
    const fix = () => {
      const el = cardAt(a.pos);
      const off = el ? el.getBoundingClientRect().top - a.top : 0;
      if (Math.abs(off) > 1) window.scrollBy(0, off);
    };
    const ro = new ResizeObserver(fix);
    ro.observe(document.body);
    const inputs = ['wheel', 'touchstart', 'pointerdown', 'keydown'];
    const stop = () => {
      ro.disconnect();
      window.clearTimeout(timer);
      inputs.forEach(n => window.removeEventListener(n, stop));
      hold.current = null;
    };
    const timer = window.setTimeout(stop, HOLD_MS);
    inputs.forEach(n => window.addEventListener(n, stop, { passive: true }));
    hold.current = stop;
  };
  useEffect(() => () => hold.current?.(), []);

  const restart = useCallback(() => {
    const g = ++gen.current;
    busyRef.current = false;
    setBusy(null);
    setLoading(true);
    setError(null);
    setItems([]);
    setIndex(null);
    const back = places.get(`${pageKey()}|${listRef.current}`);
    const first = back ? Math.floor(back.pos / pageSize) : startPage;
    setFirstPage(first);
    setLastPage(first);
    fetchRef.current(first, true)
      .then(r => {
        if (g !== gen.current) return;
        if (back) {
          anchor.current = back;
          holdAt(back);
        }
        setMeta(r.raw);
        setItems(r.items);
        setTotalPages(r.pagination.total_pages);
        setIndex(r.scroll_index ?? null);
        setPosition(back?.pos ?? first * pageSize);
      })
      .catch(e => {
        if (g !== gen.current) return;
        setError(e instanceof Error ? e : new Error(String(e)));
        onErrorRef.current?.(e);
      })
      .finally(() => {
        if (g === gen.current) setLoading(false);
      });
  }, [startPage, pageSize]);

  // Another list starts at its top, wherever the page before it was left.
  useLayoutEffect(() => {
    if (enabled) window.scrollTo(0, 0);
  }, [listKey, enabled]);

  useEffect(() => {
    if (enabled) restart();
    // listKey is the restart trigger.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [listKey, enabled, restart]);

  const load = (page: number, kind: 'prev' | 'next') => {
    if (busyRef.current) return;
    busyRef.current = true;
    setBusy(kind);
    const g = gen.current;
    fetchRef.current(page, false)
      .then(r => {
        if (g !== gen.current) return;
        setTotalPages(r.pagination.total_pages);
        if (kind === 'next') {
          setItems(prev => [...prev, ...r.items]);
          setLastPage(page);
        } else {
          // Remember the first visible card (now, not at request time — the
          // user may have scrolled meanwhile) so the prepend doesn't move it.
          const kids = containerRef.current?.children;
          const i = kids ? firstBelow(kids, insetRef.current()) : -1;
          const el = i >= 0 ? (kids![i] as HTMLElement) : null;
          anchor.current = el ? { pos: Number(el.dataset.pos), top: el.getBoundingClientRect().top } : null;
          setItems(prev => [...r.items, ...prev]);
          setFirstPage(page);
        }
      })
      .catch(e => {
        if (g === gen.current) onErrorRef.current?.(e);
      })
      .finally(() => {
        if (g !== gen.current) return;
        busyRef.current = false;
        setBusy(null);
      });
  };

  const loadNext = useCallback(() => {
    const s = state.current;
    if (s.lastPage + 1 < s.totalPages) load(s.lastPage + 1, 'next');
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  const loadPrev = useCallback(() => {
    const s = state.current;
    if (s.firstPage > 0) load(s.firstPage - 1, 'prev');
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const jumpTo = useCallback(
    (offset: number) => {
      const page = Math.floor(offset / pageSize);
      const s = state.current;
      if (page >= s.firstPage && page <= s.lastPage && scrollCardToTop(offset)) return;
      const g = ++gen.current;
      busyRef.current = true;
      setBusy('jump');
      setPosition(offset);
      fetchRef.current(page, false)
        .then(r => {
          if (g !== gen.current) return;
          scrollTarget.current = offset;
          anchor.current = null;
          setItems(r.items);
          setFirstPage(page);
          setLastPage(page);
          setTotalPages(r.pagination.total_pages);
        })
        .catch(e => {
          if (g === gen.current) onErrorRef.current?.(e);
        })
        .finally(() => {
          if (g !== gen.current) return;
          busyRef.current = false;
          setBusy(null);
        });
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [pageSize],
  );

  // Apply the pending scroll after the new cards are in the DOM.
  useLayoutEffect(() => {
    if (scrollTarget.current != null) {
      const target = scrollTarget.current;
      scrollTarget.current = null;
      scrollCardToTop(target);
      return;
    }
    const a = anchor.current;
    if (!a) return;
    anchor.current = null;
    const el = cardAt(a.pos);
    if (el) window.scrollBy(0, el.getBoundingClientRect().top - a.top);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [items]);

  // The browser's own scroll anchoring would fight the manual correction.
  useEffect(() => {
    const html = document.documentElement;
    const prev = html.style.overflowAnchor;
    html.style.overflowAnchor = 'none';
    return () => {
      html.style.overflowAnchor = prev;
    };
  }, []);

  // Track the first visible card's position (for the scroll bar).
  useEffect(() => {
    let frame = 0;
    const onScroll = () => {
      if (frame) return;
      frame = requestAnimationFrame(() => {
        frame = 0;
        const kids = containerRef.current?.children;
        if (!kids || kids.length === 0) return;
        const i = firstBelow(kids, insetRef.current());
        const pos = i >= 0 ? Number((kids[i] as HTMLElement).dataset.pos) : NaN;
        if (!Number.isFinite(pos)) return;
        setPosition(pos);
        places.set(`${pageKey()}|${listRef.current}`, { pos, top: kids[i]!.getBoundingClientRect().top });
      });
    };
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => {
      window.removeEventListener('scroll', onScroll);
      if (frame) cancelAnimationFrame(frame);
    };
  }, []);

  return {
    items,
    /** Global index of items[0]. */
    baseOffset: firstPage * pageSize,
    firstPage,
    lastPage,
    totalPages,
    hasPrev: firstPage > 0,
    hasNext: lastPage + 1 < totalPages,
    index,
    meta,
    loading,
    error,
    busy,
    position,
    containerRef,
    loadNext,
    loadPrev,
    jumpTo,
    restart,
  };
}
