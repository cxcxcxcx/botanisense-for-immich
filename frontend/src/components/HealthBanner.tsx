import { useEffect, useState } from 'react';
import { getHealth } from '../api/endpoints';
import type { Health } from '../api/types';
import { useApp, useConnectionModal } from '../state/AppContext';
import { useRoute } from '../hooks/useRoute';

// Top-of-page banner that surfaces blocking misconfigurations before
// the user starts a 5-minute pipeline run. Fetched once on mount (not
// via SSE — health is slow-changing and a one-shot is cheap), and
// re-fetched when the "Fix connection" modal closes so a saved
// connection clears the banner without a reload.
//
// Tone:
//   - red:    Immich unreachable OR API key invalid (blockers — pipeline
//             cannot run). Carries a "Fix connection" action opening the
//             connection modal (same form as the Welcome wizard).
//   - neutral: never connected yet. That is a first step, not a problem:
//             nothing on the pages with the Welcome form, one line elsewhere.
//   - neutral, Run page only: the plant model will be downloaded.

const NOTE = 'm-3 rounded-xl bg-bg-2 px-4 py-3 text-[13.5px] text-fg';

interface Blocker {
  text: string;
  fixConnection?: boolean;
}

export function HealthBanner() {
  const [health, setHealth] = useState<Health | null>(null);
  const [dismissed, setDismissed] = useState(false);
  const { dispatch } = useApp();
  const connectionModalOpen = useConnectionModal();
  const view = useRoute();

  useEffect(() => {
    let cancelled = false;
    getHealth()
      .then(h => { if (!cancelled) setHealth(h); })
      .catch(() => { /* silently null — no banner */ });
    return () => { cancelled = true; };
  }, [connectionModalOpen]);

  if (!health || dismissed) return null;

  if (health.immich?.error === 'not configured') {
    if (view === 'browse-content' || view === 'browse-list') return null;
    return (
      <div role="status" className={`${NOTE} flex flex-wrap items-center gap-x-3 gap-y-2`}>
        <span>Connect your Immich library first.</span>
        <button type="button" className="rounded-full bg-accent px-3.5 py-1.5 text-[13px] font-medium text-bg" onClick={() => dispatch({ type: 'OPEN_CONNECTION_MODAL' })}>
          Connect Immich
        </button>
      </div>
    );
  }

  // Categorise findings.
  const blockers: Blocker[] = [];
  const warnings: string[] = [];

  if (health.immich?.ok === false) {
    blockers.push({
      text:
        `Immich unreachable${health.immich.error ? ` — ${health.immich.error}` : ''}. ` +
        'Check that Immich is up and the URL is right.',
      fixConnection: true,
    });
  }
  if (health.api_key?.ok === false) {
    blockers.push({
      text:
        `Immich API key invalid${health.api_key.error ? ` (${health.api_key.error})` : ''}. ` +
        (health.api_key.error === 'not configured'
          ? ''
          : 'Generate a new one in Immich → Administration → API Keys.'),
      fixConnection: true,
    });
  }
  if (health.bioclip?.weights_present === false && view === 'run') {
    warnings.push('The first scan downloads the plant model (BioCLIP-2, about 4.3 GB). It is kept for later scans.');
  }

  if (blockers.length === 0 && warnings.length === 0) return null;

  const isRed = blockers.length > 0;

  return (
    <div
      role={isRed ? 'alert' : 'status'}
      className={
        isRed
          ? 'm-3 p-3 rounded-md border border-score-red/60 bg-score-red/10 text-score-red text-[13px]'
          : NOTE
      }
    >
      <div className="flex items-start gap-2">
        <span aria-hidden="true" className="font-mono text-[14px] mt-[1px]">
          {isRed ? '⚠' : 'ⓘ'}
        </span>
        <div className="flex-1 min-w-0">
          {isRed && <strong className="block mb-1">Configuration problem</strong>}
          <ul className="m-0 p-0 list-none space-y-1">
            {blockers.map((b, i) => (
              <li key={i} className="flex items-center gap-2 flex-wrap">
                <span>{b.text}</span>
                {b.fixConnection && (
                  <button
                    type="button"
                    className="px-2 py-0.5 rounded border border-score-red/60 text-score-red text-[11px] hover:bg-score-red/15"
                    onClick={() => dispatch({ type: 'OPEN_CONNECTION_MODAL' })}
                  >
                    Fix connection
                  </button>
                )}
              </li>
            ))}
            {warnings.map((w, i) => (
              <li key={`w${i}`}>{w}</li>
            ))}
          </ul>
        </div>
        <button
          type="button"
          aria-label="Dismiss health banner"
          className="text-fg-1 hover:text-fg text-sm leading-none px-1"
          onClick={() => setDismissed(true)}
        >
          ×
        </button>
      </div>
    </div>
  );
}
