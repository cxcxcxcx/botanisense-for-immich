// One photo in a grid. At rest it is just the picture; the caption (name,
// date, score) fades in on hover. Used by the photo grid and plant pages.
import { useState, type ReactNode } from 'react';
import { useApp } from '../state/AppContext';
import { useSelectable } from '../hooks/useSelectable';

interface Props {
  assetId: string;
  src: string;
  position?: string | undefined;
  alt: string;
  /** Grid order, for Shift+click ranges (and prev/next in the viewer). */
  siblings?: string[] | undefined;
  /** Viewer order when it differs from the grid's (near-duplicates are
   *  stacked in the grid but stepped through in the viewer). */
  viewerIds?: string[] | undefined;
  /** Near-duplicates stacked under this photo. */
  stack?: number | undefined;
  /** Global position in the list (windowed grids find tiles by it). */
  pos?: number | undefined;
  /** Always visible, bottom left (a confident name). */
  label?: ReactNode;
  /** Shown on hover instead of `label`. */
  caption?: ReactNode;
  /** Top-right chip, e.g. the month where a new one starts. */
  marker?: string | null | undefined;
}

export function PhotoTile({ assetId, src, position, alt, siblings, viewerIds, stack, pos, label, caption, marker }: Props) {
  const { dispatch } = useApp();
  const [loaded, setLoaded] = useState(false);
  const list = viewerIds ?? siblings;
  const open = () => dispatch({ type: 'OPEN_MODAL', assetId, ...(list ? { siblings: list } : {}) });
  const { selected, selecting, toggle, handlers } = useSelectable(assetId, siblings, open);

  return (
    <div
      id={`card-${assetId}`}
      data-pos={pos}
      className="group relative aspect-square select-none overflow-hidden rounded-[3px] bg-bg-2 sm:rounded-md"
      style={{ WebkitTouchCallout: 'none' }}
    >
      <button
        type="button"
        {...handlers}
        aria-label={selecting ? `${selected ? 'Unselect' : 'Select'} ${alt}` : `Open ${alt}`}
        className="absolute inset-0 h-full w-full cursor-pointer overflow-hidden p-0 focus:outline-none"
      >
        {!loaded && <span className="shimmer absolute inset-0" aria-hidden="true" />}
        <img
          src={src}
          alt=""
          loading="lazy"
          decoding="async"
          draggable={false}
          onLoad={() => setLoaded(true)}
          onError={() => setLoaded(true)}
          style={position ? { objectPosition: position } : undefined}
          className={`h-full w-full object-cover transition-[transform,opacity] duration-300 ease-out motion-reduce:transition-none ${
            loaded ? 'opacity-100' : 'opacity-0'
          } ${selected ? 'scale-[0.86] rounded-md' : 'group-hover:scale-[1.04]'}`}
        />
        {label && !selected && (
          <span className="transition-opacity duration-200 group-hover:opacity-0">
            <span className="tile-scrim" />
            <span className="absolute inset-x-0 bottom-0 px-2.5 pb-2 text-left text-white">{label}</span>
          </span>
        )}
        {caption && !selected && (
          <span className="pointer-events-none opacity-0 transition-opacity duration-200 group-hover:opacity-100 group-focus-within:opacity-100">
            <span className="tile-scrim" />
            <span className="absolute inset-x-0 bottom-0 px-2.5 pb-2 text-left text-white">{caption}</span>
          </span>
        )}
      </button>
      {marker && !selecting && (
        <span className="pointer-events-none absolute top-2 left-2 rounded-full bg-black/55 px-2.5 py-0.5 text-[11.5px] font-medium text-white backdrop-blur-sm transition-opacity group-hover:opacity-0">
          {marker}
        </span>
      )}
      {!!stack && (
        <span className="pointer-events-none absolute top-2 right-2 flex items-center gap-1 text-[11.5px] font-medium text-white drop-shadow-[0_1px_2px_rgba(0,0,0,0.8)]" title={`${stack} near-duplicate${stack === 1 ? '' : 's'}`}>
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <rect x="3" y="8" width="13" height="13" rx="2" />
            <path d="M8 4h11a2 2 0 0 1 2 2v11" />
          </svg>
          {stack + 1}
        </span>
      )}
      <button
        type="button"
        onClick={e => toggle(e.shiftKey)}
        aria-label={`${selected ? 'Unselect' : 'Select'} ${alt}`}
        aria-pressed={selected}
        title="Select (Shift+click for a range)"
        className={`absolute top-2 left-2 flex h-6 w-6 items-center justify-center rounded-full border-2 transition-opacity focus-visible:opacity-100 ${
          selected
            ? 'border-accent bg-accent text-bg opacity-100'
            : `border-white bg-black/25 text-transparent hover:bg-black/45 ${selecting ? 'opacity-100' : 'pointer-events-none opacity-0 group-hover:pointer-events-auto group-hover:opacity-100'}`
        }`}
      >
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <polyline points="20 6 9 17 4 12" />
        </svg>
      </button>
    </div>
  );
}
