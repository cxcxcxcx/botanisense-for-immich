// The photo in the viewer: wheel / double-click / pinch to zoom, drag to
// pan, swipe to step or (down) to close. Plant boxes stay out of the way
// until the pointer is over the photo, then can be clicked.
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type PointerEvent } from 'react';
import type { Detection } from '../api/types';
import { mergeDetectionsForDisplay } from '../lib/bbox';
import { thumbUrl } from '../lib/thumb';
import { clampView, contain, FIT, zoomAt, type Size, type View } from '../lib/zoom';

export type BoxMode = 'auto' | 'all' | 'off';

interface Props {
  assetId: string;
  alt: string;
  detections: Detection[];
  /** Boxes that named a plant: shown whatever their detector score. */
  highlightIds: number[];
  boxMode: BoxMode;
  /** Box to point out (its row in the panel is hovered). */
  activeId: number | null;
  onBoxClick?: ((id: number) => void) | undefined;
  onPrev?: (() => void) | undefined;
  onNext?: (() => void) | undefined;
  onClose: () => void;
}

const TAP_PX = 6;
const SWIPE_PX = 60;
const EASE = 'transform 220ms cubic-bezier(0.2, 0.8, 0.2, 1)';

export function PhotoStage({ assetId, alt, detections, highlightIds, boxMode, activeId, onBoxClick, onPrev, onNext, onClose }: Props) {
  const stageRef = useRef<HTMLDivElement>(null);
  const [stage, setStage] = useState<Size>({ w: 0, h: 0 });
  const [natural, setNatural] = useState<Size | null>(null);
  const [sharp, setSharp] = useState(false);
  const [failed, setFailed] = useState(false);
  const [view, setView] = useState<View>(FIT);
  const [drag, setDrag] = useState<{ x: number; y: number } | null>(null);
  const [animate, setAnimate] = useState(false);
  const [tapped, setTapped] = useState(false);
  const pointers = useRef(new Map<number, { x: number; y: number }>());
  const start = useRef<{ x: number; y: number; view: View; dist: number } | null>(null);
  const moved = useRef(false);

  useLayoutEffect(() => {
    const el = stageRef.current!;
    const update = () => setStage({ w: el.clientWidth, h: el.clientHeight });
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const photo = useMemo(() => (natural && stage.w > 0 ? contain(natural, stage) : null), [natural, stage]);
  const fit = useRef({ photo, stage });
  fit.current = { photo, stage };
  useEffect(() => {
    if (photo) setView(v => clampView(v, photo, stage));
  }, [photo, stage]);

  const fromCentre = (e: { clientX: number; clientY: number }) => {
    const r = stageRef.current!.getBoundingClientRect();
    return { x: e.clientX - r.left - r.width / 2, y: e.clientY - r.top - r.height / 2 };
  };

  // React's wheel listener is passive; this one must stop the page.
  useEffect(() => {
    const el = stageRef.current!;
    const onWheel = (e: WheelEvent) => {
      const { photo: p, stage: st } = fit.current;
      if (!p) return;
      e.preventDefault();
      const at = fromCentre(e);
      const step = Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0022));
      setAnimate(false);
      setView(v => zoomAt(v, v.s * step, at.x, at.y, p, st));
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, []);

  const pinch = () => {
    const [a, b] = [...pointers.current.values()];
    return a && b ? { dist: Math.hypot(a.x - b.x, a.y - b.y), x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 } : null;
  };

  const onDown = (e: PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    const at = fromCentre(e);
    pointers.current.set(e.pointerId, at);
    const two = pinch();
    if (pointers.current.size === 1) moved.current = false;
    start.current = { ...(two ?? at), view, dist: two?.dist ?? 0 };
    setAnimate(false);
  };

  const onMove = (e: PointerEvent<HTMLDivElement>) => {
    if (!pointers.current.has(e.pointerId) || !start.current || !photo) return;
    const at = fromCentre(e);
    pointers.current.set(e.pointerId, at);
    const s = start.current;
    const two = pinch();
    if (two && s.dist > 0) {
      moved.current = true;
      const z = zoomAt(s.view, (s.view.s * two.dist) / s.dist, s.x, s.y, photo, stage);
      setView(clampView({ ...z, x: z.x + two.x - s.x, y: z.y + two.y - s.y }, photo, stage));
      return;
    }
    const dx = at.x - s.x;
    const dy = at.y - s.y;
    if (!moved.current) {
      if (Math.hypot(dx, dy) < TAP_PX) return;
      moved.current = true;
      // Captured only now: capturing on press would steal clicks on boxes.
      try {
        stageRef.current!.setPointerCapture(e.pointerId);
      } catch { /* pointer already gone */ }
    }
    if (s.view.s > 1) setView(clampView({ ...s.view, x: s.view.x + dx, y: s.view.y + dy }, photo, stage));
    else if (e.pointerType !== 'mouse') setDrag(Math.abs(dx) > Math.abs(dy) ? { x: dx, y: 0 } : { x: 0, y: Math.max(0, dy) });
  };

  const onUp = (e: PointerEvent<HTMLDivElement>) => {
    if (!pointers.current.delete(e.pointerId)) return;
    const rest = [...pointers.current.values()][0];
    if (rest) {
      // One finger of a pinch lifted: carry on as a pan.
      start.current = { ...rest, view, dist: 0 };
      return;
    }
    start.current = null;
    if (!drag) return;
    setAnimate(true);
    setDrag(null);
    if (e.type === 'pointercancel') return;
    if (drag.x > SWIPE_PX) onPrev?.();
    else if (drag.x < -SWIPE_PX) onNext?.();
    else if (drag.y > SWIPE_PX * 1.5) onClose();
  };

  const onDouble = (e: React.MouseEvent) => {
    if (!photo) return;
    const at = fromCentre(e);
    setAnimate(true);
    setView(v => (v.s > 1 ? FIT : zoomAt(v, 2.5, at.x, at.y, photo, stage)));
  };

  const boxes = useMemo(() => {
    const always = new Set(highlightIds);
    const min = boxMode === 'all' ? 0.25 : 0.5;
    // Big ones first, so small boxes inside them stay clickable.
    return mergeDetectionsForDisplay(detections.filter(d => always.has(d.id) || d.score >= min)).sort((a, b) => b.w * b.h - a.w * a.h);
  }, [detections, highlightIds, boxMode]);

  const x = view.x + (drag?.x ?? 0);
  const y = view.y + (drag?.y ?? 0);

  return (
    <div
      ref={stageRef}
      className="group/stage absolute inset-0 touch-none select-none overflow-hidden"
      style={{ cursor: view.s > 1 ? 'grab' : undefined }}
      onPointerDown={onDown}
      onPointerMove={onMove}
      onPointerUp={onUp}
      onPointerCancel={onUp}
      onDoubleClick={onDouble}
      onClick={e => {
        if (!moved.current && (e.nativeEvent as unknown as { pointerType?: string }).pointerType === 'touch') setTapped(t => !t);
      }}
    >
      <div
        className="absolute top-1/2 left-1/2"
        style={{
          width: photo?.w ?? 0,
          height: photo?.h ?? 0,
          transform: `translate(-50%, -50%) translate(${x}px, ${y}px) scale(${view.s})`,
          transition: animate ? EASE : undefined,
          opacity: drag?.y ? Math.max(0.3, 1 - drag.y / 400) : undefined,
        }}
      >
        {/* The grid's thumbnail is already cached: show it at once, under
            the sharp one. Whichever loads first gives the aspect. */}
        <img
          src={thumbUrl(assetId, 'thumbnail')}
          alt=""
          draggable={false}
          onLoad={e => {
            const { naturalWidth: w, naturalHeight: h } = e.currentTarget;
            if (w && h) setNatural(n => n ?? { w, h });
          }}
          className={`absolute inset-0 h-full w-full ${sharp ? 'opacity-0' : ''}`}
        />
        <img
          src={thumbUrl(assetId, 'preview')}
          alt={alt}
          draggable={false}
          onLoad={e => {
            const { naturalWidth: w, naturalHeight: h } = e.currentTarget;
            if (w && h) setNatural({ w, h });
            setSharp(true);
          }}
          onError={() => setFailed(true)}
          className={`absolute inset-0 h-full w-full ${sharp ? '' : 'opacity-0'}`}
        />
        {photo && boxMode !== 'off' && boxes.map(d => {
          const active = activeId != null && d.member_ids.includes(activeId);
          const shown = boxMode === 'all' || tapped || active;
          return (
            <button
              key={d.id}
              type="button"
              tabIndex={-1}
              disabled={!onBoxClick}
              title={onBoxClick ? `Find this ${d.label} in other photos` : undefined}
              onClick={() => {
                if (!moved.current) onBoxClick?.(d.id);
              }}
              className={`absolute rounded-[3px] border-solid p-0 transition-[opacity,background-color,border-color] duration-150 enabled:cursor-pointer enabled:hover:border-white enabled:hover:bg-white/10 ${
                active ? 'border-white bg-white/10' : 'border-white/60 bg-transparent'
              } ${shown ? 'opacity-100' : 'opacity-0 [@media(hover:hover)]:group-hover/stage:opacity-100'}`}
              style={{
                left: `${d.x * 100}%`,
                top: `${d.y * 100}%`,
                width: `${d.w * 100}%`,
                height: `${d.h * 100}%`,
                borderWidth: (active ? 2.5 : 1.5) / view.s,
                boxShadow: `0 0 ${3 / view.s}px rgba(0,0,0,0.5)`,
              }}
            />
          );
        })}
      </div>
      {failed && !natural && (
        <p className="absolute inset-0 m-0 flex items-center justify-center px-6 text-center text-[13.5px] text-white/70">Could not load this photo from Immich.</p>
      )}
      {view.s > 1 && (
        <button
          type="button"
          onPointerDown={e => e.stopPropagation()}
          onClick={() => {
            setAnimate(true);
            setView(FIT);
          }}
          className="absolute bottom-4 left-1/2 -translate-x-1/2 rounded-full bg-black/60 px-3.5 py-1.5 text-[12.5px] tabular-nums text-white/90 backdrop-blur hover:bg-black/80"
        >
          {Math.round(view.s * 100)}%, reset
        </button>
      )}
    </div>
  );
}
