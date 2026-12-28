import { lazy, Suspense, useEffect, useLayoutEffect, useState } from 'react';
import { Header } from './components/Header';
import { Home } from './components/Home';
import { RunIntro } from './components/RunIntro';
import { Grid } from './components/Grid';
import { BboxClusterGrid } from './components/BboxClusterGrid';
import { LocationMapView } from './components/LocationMapView';
import { AssetViewer } from './components/AssetDetail';
import { ParamsForm } from './components/ParamsForm';
import { LogTail } from './components/LogTail';
import { JobPanel } from './components/JobPanel';
import { ImmichSync } from './components/ImmichSync';
import { LegendBar } from './components/LegendBar';
import { StatusPanel } from './components/StatusPanel';
import { ErrorBoundary } from './components/ErrorBoundary';
import { Welcome } from './components/Welcome';
import { HealthBanner } from './components/HealthBanner';
import { ShortcutsHelpModal } from './components/ShortcutsHelpModal';
import { SelectionActionBar } from './components/SelectionActionBar';
import { ConnectionModal } from './components/ConnectionModal';
import { useKeyboardShortcuts } from './hooks/useKeyboardShortcuts';
import { useApp, useFilters } from './state/AppContext';
import { buildUrl, initialFilters, NO_SUBSET, parseUrlFilters } from './hooks/useUrlFilters';
import { hashFor, useRoute, navigate, parseHashRoute } from './hooks/useRoute';
import { onUrlChange, photoInUrl, photoList, savedScroll, startHistory } from './lib/nav';
import { usePageNav } from './hooks/usePageNav';
import { getConfig } from './api/endpoints';
import { BOTANISENSE_ENABLED } from './lib/features';

// Lazy so a build with the switch off never bundles firebase.
const BotanisensePage = BOTANISENSE_ENABLED
  ? lazy(() => import('./components/BotanisensePage').then(m => ({ default: m.BotanisensePage })))
  : null;

export function App() {
  const { dispatch } = useApp();
  const filters = useFilters();
  const view = useRoute();
  const { page, goPlants, goPhotos } = usePageNav(view);
  // Hoisted to the App so the "Edit params" toggle sits in the
  // Pipeline card header (per the mock) instead of inside the form.
  // Default to open on first visit so the most consequential knob
  // (`query`) is visible without an extra click; remember the user's
  // preference in localStorage so it survives reloads.
  const [showShortcuts, setShowShortcuts] = useState(false);

  // Keyboard shortcuts — single keys for the two main views + help.
  // Disabled while typing in an input (handled by the hook itself).
  useKeyboardShortcuts([
    { key: 'b', label: 'b', action: goPlants },
    { key: 'p', label: 'p', action: goPhotos },
    { key: 'm', label: 'm', action: () => navigate('map') },
    { key: 'r', label: 'r', action: () => navigate('run') },
    ...(BOTANISENSE_ENABLED
      ? [{ key: 't', label: 't', action: () => navigate('botanisense') }]
      : []),
    { key: '?', label: '?', action: () => setShowShortcuts(s => !s) },
  ]);

  const [paramsOpen, setParamsOpen] = useState<boolean>(() => {
    if (typeof window === 'undefined') return true;
    const stored = localStorage.getItem('botanisense:params-open');
    return stored === null ? true : stored === '1';
  });

  // The URL is the source of truth: every change of it (our own, Back,
  // Forward) is copied into the state, filters and open photo alike.
  useEffect(() => {
    const sync = () => {
      // The URL leaves out filters that are off, so switch them off here.
      const off = { ...NO_SUBSET, has_person: undefined, plantae: undefined, include_non_plants: undefined };
      dispatch({ type: 'SET_FILTERS', patch: { ...off, ...parseUrlFilters() } });
      const photo = photoInUrl();
      if (photo) dispatch({ type: 'OPEN_MODAL', assetId: photo, siblings: photoList() });
      else dispatch({ type: 'CLOSE_MODAL' });
    };
    const off = onUrlChange(sync);
    // First load: saved filters fill in for a bare address, and a link to a
    // plant always shows its photos.
    const first = initialFilters();
    const picked = first.cluster_id ?? first.supergroup ?? first.species ?? first.genus ?? first.family ?? first.near_lat;
    const view = parseHashRoute();
    const keep = view === 'botanisense';
    const hash = keep ? window.location.hash : hashFor(view === 'browse-list' && picked != null ? 'browse-content' : view);
    startHistory(buildUrl(first) + hash);
    sync();
    return off;
  }, [dispatch]);

  useLayoutEffect(() => {
    if (view === 'run' || view === 'botanisense') window.scrollTo(0, savedScroll());
  }, [view]);

  // Fetch the non-secret config once (connection form prefill + the
  // env-pinned notice); refreshed after the connection form saves.
  useEffect(() => {
    let cancelled = false;
    getConfig()
      .then(cfg => { if (!cancelled) dispatch({ type: 'SET_CONFIG', config: cfg }); })
      .catch(() => { /* form falls back to an empty prefill */ });
    return () => { cancelled = true; };
  }, [dispatch]);

  return (
    <>
      <Header view={view} />
      {/* ErrorBoundary wraps the page body so a render exception in
          Grid / Modal / etc. doesn't take the whole SPA down. The
          Header above stays rendered so the user can still navigate. */}
      <ErrorBoundary>
      <HealthBanner />
      <main className={`${view === 'map' ? '' : 'pb-[calc(2rem+var(--nav-h))]'} ${view === 'run' ? 'max-w-[1240px] mx-auto pt-4 px-3 sm:px-6' : ''}`}>
        {view === 'run' ? (
          <>
          <RunIntro />
          <div className="run-section">
            <div className="flex min-w-0 flex-col gap-5">
            <section className="run-card" aria-label="Pipeline">
              <header className="run-card-header">
                <h3 className="run-card-title">
                  <PipelineIcon />
                  Scan for plants
                </h3>
                <button
                  type="button"
                  className="run-card-edit-btn"
                  onClick={() => setParamsOpen(o => {
                    const next = !o;
                    localStorage.setItem('botanisense:params-open', next ? '1' : '0');
                    return next;
                  })}
                  aria-expanded={paramsOpen}
                >
                  {paramsOpen ? 'Hide settings' : 'Settings'}
                </button>
              </header>
              <ParamsForm paramsOpen={paramsOpen} />
              <div className="mt-3">
                <StatusPanel />
              </div>
            </section>
            <section className="pipeline-log-card" aria-label="Scan log">
              <header className="pipeline-log-header">
                <span className="pipeline-log-title">Log of the last scan</span>
              </header>
              <div className="pipeline-log-body">
                <LogTail active={true} />
              </div>
            </section>
            </div>
            <div className="flex min-w-0 flex-col gap-5">
              <ImmichSync />
              <LegendBar />
            </div>
          </div>
          </>
        ) : view === 'map' ? (
          <LocationMapView />
        ) : view === 'botanisense' && BotanisensePage ? (
          <Suspense fallback={null}>
            <BotanisensePage />
          </Suspense>
        ) : view === 'browse-content' ? (
          (filters.group_by === 'cluster' && filters.cluster_id != null) ||
          (filters.group_by === 'supergroup' && filters.supergroup != null) ? (
            <BboxClusterGrid />
          ) : (
            <>
              {page === 'photos' && <Welcome />}
              <Grid />
            </>
          )
        ) : (
          <>
            <Welcome />
            <Home />
          </>
        )}
      </main>
      <AssetViewer />
      <JobPanel />
      <SelectionActionBar />
      <ShortcutsHelpModal open={showShortcuts} onClose={() => setShowShortcuts(false)} />
      <ConnectionModal />
      </ErrorBoundary>
    </>
  );
}

function PipelineIcon() {
  return (
    <svg className="run-card-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />
    </svg>
  );
}
