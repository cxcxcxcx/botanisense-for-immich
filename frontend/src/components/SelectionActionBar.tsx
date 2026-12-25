import { lazy, Suspense, useState } from 'react';
import { useApp, useSelection } from '../state/AppContext';
import { batchSetPlantaeOverride } from '../api/endpoints';
import { BOTANISENSE_ENABLED } from '../lib/features';
import { useToasts } from './ToastProvider';

// Upload / add-to-diary dialog; compiled out with firebase unless enabled.
const DiaryPickerDialog = BOTANISENSE_ENABLED
  ? lazy(() => import('./DiaryAddBlock').then(m => ({ default: m.DiaryPickerDialog })))
  : null;

interface Props {
  // Called after a successful batch action so the parent can refetch
  // the current page (the cached payload's plantae_score / cluster
  // counts are now stale until the server's results cache invalidates).
  onApply?: () => void;
}

function Icon({ d, className = '' }: { d: string; className?: string }) {
  return (
    <svg width="14" height="14" className={`shrink-0 ${className}`} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d={d} />
    </svg>
  );
}

const btn =
  'flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full px-2 sm:px-3 text-[12.5px] text-fg-1 hover:bg-bg-2 hover:text-fg disabled:opacity-40';

// Floating pill at the bottom of the viewport while photos are selected:
// plant / not-a-plant overrides (the common triage), and — in BotaniSense
// builds — the add-to-diary dialog.
export function SelectionActionBar({ onApply }: Props) {
  const { dispatch } = useApp();
  const selection = useSelection();
  const push = useToasts();
  const [busy, setBusy] = useState(false);
  const [picker, setPicker] = useState(false);
  const [pickerUsed, setPickerUsed] = useState(false);
  if (selection.size === 0) return null;
  const n = selection.size;

  const apply = async (value: 0 | 1 | null, label: string) => {
    if (busy) return;
    setBusy(true);
    try {
      const r = await batchSetPlantaeOverride(Array.from(selection), value);
      push({ kind: 'success', message: `${label}: ${r.updated} photo${r.updated === 1 ? '' : 's'}.` }, 2500);
      dispatch({ type: 'CLEAR_SELECTION' });
      onApply?.();
    } catch (e) {
      push({ kind: 'error', message: `${label} failed: ${e instanceof Error ? e.message : String(e)}` }, 4000);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      role="region"
      aria-label={`${n} photo${n === 1 ? '' : 's'} selected`}
      className="fixed bottom-[calc(1.25rem+var(--nav-h))] left-1/2 z-40 flex max-w-[96vw] -translate-x-1/2 items-center gap-1 overflow-x-auto rounded-full border border-line2 bg-bg-1/95 py-1 pr-1.5 pl-1 shadow-[0_10px_30px_rgba(0,0,0,0.45)] backdrop-blur"
    >
      <button
        type="button"
        className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full text-fg-1 hover:bg-bg-2 hover:text-fg"
        onClick={() => dispatch({ type: 'CLEAR_SELECTION' })}
        aria-label="Clear selection"
        title="Clear selection"
      >
        <Icon d="M18 6 6 18M6 6l12 12" />
      </button>
      <span className="shrink-0 pr-2 text-[13px] text-fg">
        <strong className="tabular-nums">{n}</strong><span className="hidden sm:inline"> selected</span>
      </span>
      <span aria-hidden="true" className="h-5 w-px shrink-0 bg-line2" />
      <button type="button" disabled={busy} className={btn} onClick={() => apply(1, 'Marked as plant')} title="Always count these as plants (included in Plantae albums)">
        <Icon className="hidden sm:block" d="M20 6 9 17l-5-5" />
        Plant
      </button>
      <button type="button" disabled={busy} className={btn} onClick={() => apply(0, 'Marked as non-plant')} title="Never count these as plants (excluded from Plantae albums)">
        <Icon className="hidden sm:block" d="M4.9 4.9l14.2 14.2M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20Z" />
        Not a plant
      </button>
      <button type="button" disabled={busy} className={`${btn} hidden sm:flex`} onClick={() => apply(null, 'Cleared plant override')} title="Remove a manual plant / not-a-plant mark">
        <Icon d="M3 12a9 9 0 1 0 3-6.7L3 8M3 3v5h5" />
        Reset
      </button>
      {DiaryPickerDialog && (
        <>
          <span aria-hidden="true" className="h-5 w-px shrink-0 bg-line2" />
          <button
            type="button"
            disabled={busy}
            className="ml-0.5 flex h-8 shrink-0 items-center gap-1.5 rounded-full bg-accent-dark px-3.5 text-[12.5px] font-medium text-white hover:bg-accent-hover disabled:opacity-40"
            onClick={() => {
              setPickerUsed(true);
              setPicker(true);
            }}
            title="Upload the selected photos to BotaniSense, or add them to plant diaries"
          >
            <Icon d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10ZM2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12" />
            Add to diary
          </button>
          {/* Stays mounted once opened: unmounting an open <dialog> without
              close() leaves the toast stack portalled into a dead node. */}
          {pickerUsed && (
            <Suspense fallback={null}>
              <DiaryPickerDialog
                open={picker}
                assetIds={Array.from(selection)}
                onClose={() => setPicker(false)}
                onDone={text => push({ kind: 'success', message: `BotaniSense: ${text}.` }, 5000)}
              />
            </Suspense>
          )}
        </>
      )}
    </div>
  );
}
