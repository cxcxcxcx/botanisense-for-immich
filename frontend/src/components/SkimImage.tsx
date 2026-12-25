// A cover you can skim: moving the mouse across it flips through a few more
// photos of the same thing. Extra photos load on the first hover only.
import { useRef, useState } from 'react';

export interface SkimPhoto {
  src: string;
  position?: string | undefined;
}

interface Props {
  cover: SkimPhoto;
  /** The photos to flip through; called once, on the first real hover. */
  load?: (() => SkimPhoto[] | Promise<SkimPhoto[]>) | undefined;
  /** Single glyph when the cover fails to load. */
  fallback: string;
}

const HOVER_MS = 120;

export function SkimImage({ cover, load, fallback }: Props) {
  const [photos, setPhotos] = useState<SkimPhoto[] | null>(null);
  const [index, setIndex] = useState<number | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [failed, setFailed] = useState(false);
  const timer = useRef<number | undefined>(undefined);
  const asked = useRef(false);

  const enter = () => {
    if (!load || asked.current) return;
    timer.current = window.setTimeout(() => {
      asked.current = true;
      Promise.resolve(load())
        .then(list => setPhotos(list.length > 1 ? list : null))
        .catch(() => { /* the cover stays */ });
    }, HOVER_MS);
  };

  return (
    <span
      className="absolute inset-0 block"
      onPointerEnter={e => e.pointerType === 'mouse' && enter()}
      onPointerMove={e => {
        if (e.pointerType !== 'mouse' || !photos) return;
        const r = e.currentTarget.getBoundingClientRect();
        const i = Math.floor(((e.clientX - r.left) / r.width) * photos.length);
        setIndex(Math.min(photos.length - 1, Math.max(0, i)));
      }}
      onPointerLeave={() => {
        window.clearTimeout(timer.current);
        setIndex(null);
      }}
    >
      {!loaded && !failed && <span className="shimmer absolute inset-0" aria-hidden="true" />}
      {failed ? (
        <span className="absolute inset-0 flex items-center justify-center font-display text-4xl text-fg-3">{fallback}</span>
      ) : (
        <img
          src={cover.src}
          alt=""
          loading="lazy"
          decoding="async"
          draggable={false}
          onLoad={() => setLoaded(true)}
          onError={() => setFailed(true)}
          style={cover.position ? { objectPosition: cover.position } : undefined}
          className={`h-full w-full object-cover transition-opacity duration-300 ${loaded ? 'opacity-100' : 'opacity-0'}`}
        />
      )}
      {photos?.map((p, i) => (
        <img
          key={p.src}
          src={p.src}
          alt=""
          draggable={false}
          style={p.position ? { objectPosition: p.position } : undefined}
          className={`absolute inset-0 h-full w-full object-cover ${i === index ? 'opacity-100' : 'opacity-0'}`}
        />
      ))}
      {photos && index != null && (
        <span className="absolute inset-x-2 top-2 flex gap-1" aria-hidden="true">
          {photos.map((p, i) => (
            <span key={p.src} className={`h-[3px] flex-1 rounded-full ${i === index ? 'bg-white' : 'bg-white/40'}`} />
          ))}
        </span>
      )}
    </span>
  );
}
