import { useEffect, useRef, useState, type ReactNode } from 'react';

interface Props {
  open: boolean;
  onClose: () => void;
  title?: string;
  children: ReactNode;
  /** Wider dialog for content like the scoped map. */
  wide?: boolean;
}

export function Modal({ open, onClose, title, children, wide = false }: Props) {
  const ref = useRef<HTMLDialogElement>(null);
  // Children are mounted one commit *after* showModal(). Anything that
  // measures its container on mount (Leaflet, in the scoped map dialog)
  // otherwise initialises against a display:none dialog at 0×0 and draws
  // zero-radius markers that never recover.
  const [ready, setReady] = useState(false);

  useEffect(() => {
    const d = ref.current;
    if (!d) return;
    if (open && !d.open) d.showModal();
    if (!open && d.open) d.close();
    setReady(open);
  }, [open]);

  return (
    <dialog
      ref={ref}
      className={`${wide ? 'w-[min(96vw,1200px)] max-w-[min(96vw,1200px)]' : 'max-w-[min(92vw,900px)]'} max-h-[92vh] bg-bg-1 text-fg rounded-2xl border border-line p-0 shadow-2xl`}
      // A late event of an earlier close must not shut a reopened dialog.
      onClose={e => {
        if (!e.currentTarget.open) onClose();
      }}
      onClick={e => {
        if (e.target === ref.current) onClose();
      }}
    >
      <article className="m-0">
        <header className={`flex items-center justify-between px-6 ${wide ? 'pt-4 pb-3' : 'mb-2 border-b border-line py-4'}`}>
          <h3 className="m-0 flex-1 font-display text-[21px] font-semibold">{title || 'Asset detail'}</h3>
          <button
            className="-mr-2 flex h-9 w-9 items-center justify-center rounded-full text-[22px] leading-none text-fg-1 outline-none hover:bg-bg-2 hover:text-fg focus-visible:ring-2 focus-visible:ring-accent"
            aria-label="Close"
            onClick={onClose}
          >×</button>
        </header>
        <div className={`overflow-auto ${wide ? 'max-h-[80vh] px-3 pb-3' : 'max-h-[70vh] px-6 py-4'}`}>
          {ready ? children : null}
        </div>
      </article>
    </dialog>
  );
}