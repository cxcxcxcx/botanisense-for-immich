// Full-screen photo viewer: the photo fills the left with a filmstrip of its
// neighbours below, an info panel sits on the right (below the photo on
// phones; "i" hides it). Opened from any grid; ←/→ or a swipe step through
// the list it was opened from.
//
// The panel reads top to bottom by how often each part is wanted:
//   name + date → its plant groups, map → BotaniSense (only in builds with it) → plants in the photo
//   → similar box (after clicking a box) → similar photos → details → debug.
import { lazy, Suspense, useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import { getAsset, reclassifyBbox, reclassify, getConfig, getKnnStatus } from '../api/endpoints';
import type { KnnStatus, AssetDetail as AssetDetailType, PlantAttributionRow } from '../api/types';
import { thumbUrl } from '../lib/thumb';
import { Predictions } from './Predictions';
import { KnnRefNeighbors } from './KnnRefNeighbors';
import { DetectionBlock } from './DetectionBlock';
import { Filmstrip } from './Filmstrip';
import { PhotoStage, type BoxMode } from './PhotoStage';
import { BboxNeighbors } from './BboxNeighbors';
import { useApp, useModal } from '../state/AppContext';
import { useToasts } from './ToastProvider';
import { formatPct } from '../lib/format';
import { copyTextOrSelect } from '../lib/clipboard';
import { usePersistedState } from '../hooks/usePersistedState';
import { useUrlFilters } from '../hooks/useUrlFilters';
import { navigate } from '../hooks/useRoute';
import { showOnMap } from '../lib/mapView';
import { BOTANISENSE_ENABLED } from '../lib/features';

// Compiled out (with firebase) unless the BotaniSense build switch is on.
const BotanisenseAssetActions = BOTANISENSE_ENABLED ? lazy(() => import('./DiaryAddBlock')) : null;

// ---------- icons (inline, lucide geometry) ----------

function Svg({ size = 16, children }: { size?: number; children: ReactNode }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {children}
    </svg>
  );
}
const IconX = () => <Svg size={20}><line x1="18" y1="6" x2="6" y2="18" /><line x1="6" y1="6" x2="18" y2="18" /></Svg>;
const IconLeft = () => <Svg size={26}><polyline points="15 18 9 12 15 6" /></Svg>;
const IconRight = () => <Svg size={26}><polyline points="9 18 15 12 9 6" /></Svg>;
const IconExternal = () => <Svg size={14}><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6" /><polyline points="15 3 21 3 21 9" /><line x1="10" y1="14" x2="21" y2="3" /></Svg>;
const IconCopy = () => <Svg size={13}><rect x="9" y="9" width="13" height="13" rx="2" /><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" /></Svg>;
const IconCheck = () => <Svg size={13}><polyline points="20 6 9 17 4 12" /></Svg>;
const IconBoxes = () => <Svg size={15}><rect x="3" y="3" width="11" height="11" rx="1.5" /><rect x="10" y="10" width="11" height="11" rx="1.5" /></Svg>;
const IconChevron = () => <Svg size={12}><polyline points="9 18 15 12 9 6" /></Svg>;

// Quoted exact phrase + a hint word so "Rose" doesn't return recipes.
function googleSearchUrl(term: string, hint?: string): string {
  const q = hint ? `"${term}" ${hint}` : `"${term}"`;
  return `https://www.google.com/search?q=${encodeURIComponent(q)}`;
}

/** A titled block of the info panel. */
function Section({ title, aside, children }: { title: string; aside?: ReactNode; children: ReactNode }) {
  return (
    <section className="border-t border-line px-5 py-4">
      <div className="mb-2.5 flex items-baseline justify-between gap-2">
        <h3 className="m-0 text-[14px] font-semibold text-fg">{title}</h3>
        {aside}
      </div>
      {children}
    </section>
  );
}

const BOX_MODES: BoxMode[] = ['auto', 'all', 'off'];
const BOX_LABEL: Record<BoxMode, string> = { auto: 'Boxes on hover', all: 'All boxes', off: 'No boxes' };
const isBoxMode = (v: unknown): v is BoxMode => v === 'auto' || v === 'all' || v === 'off';
const isBool = (v: unknown): v is boolean => typeof v === 'boolean';

function formatWhen(iso: string | null): string {
  if (!iso) return '';
  const d = new Date(iso);
  return d.toLocaleString('en-US', { year: 'numeric', month: 'long', day: 'numeric', hour: '2-digit', minute: '2-digit' });
}

/** Headline for the photo: the biggest-scoring plant's common name, else its
 *  latin name, else the whole-photo top-1, else when it was taken. */
function headline(data: AssetDetailType): { title: string; latin: string | null } {
  const r = data.plant_attribution?.rows?.[0];
  const top = data.top_predictions[0];
  const species = r?.species ?? top?.species ?? '';
  const common = r ? r.common_name : top?.common_name;
  if (common) return { title: common, latin: species || null };
  if (species) return { title: species, latin: null };
  const taken = data.captured_at
    ? new Date(data.captured_at).toLocaleDateString('en-US', { year: 'numeric', month: 'long', day: 'numeric' })
    : data.original_file_name;
  return { title: taken, latin: null };
}

function PlantRow({
  r,
  onSimilar,
  onHover,
}: {
  r: PlantAttributionRow;
  onSimilar?: () => void;
  onHover: (on: boolean) => void;
}) {
  const impliedGenus = !!(r.genus && r.species && r.species.toLowerCase().split(/\s+/)[0] === r.genus.toLowerCase());
  const query = r.genus && !impliedGenus ? `${r.genus} ${r.species}` : r.species;
  return (
    <li className="group flex items-center gap-2 rounded-lg px-2 py-1.5 hover:bg-bg-2" onPointerEnter={() => onHover(true)} onPointerLeave={() => onHover(false)}>
      <div className="min-w-0 flex-1">
        <a
          href={googleSearchUrl(query, 'plant')}
          target="_blank"
          rel="noopener noreferrer"
          title={`Search the web for "${r.species}"`}
          className="block truncate font-display text-[15px] italic text-fg no-underline hover:text-accent"
        >
          {r.species}
        </a>
        {r.common_name && <div className="truncate text-[12.5px] text-fg-1">{r.common_name}</div>}
      </div>
      {onSimilar && (
        <button
          type="button"
          onClick={onSimilar}
          className="shrink-0 rounded border border-line2 px-2 py-0.5 text-[12px] text-fg-1 transition-opacity hover:border-accent hover:text-fg focus:opacity-100 group-hover:opacity-100 [@media(hover:hover)]:opacity-0"
          title="Find this plant's box in other photos"
        >
          Similar
        </button>
      )}
      <span className="plants-score shrink-0 text-[12.5px] font-medium tabular-nums">{formatPct(r.score, 0)}</span>
    </li>
  );
}

const PLANTS_SHOWN = 6;
const NO_BOXES: AssetDetailType['detections'] = [];
const NO_IDS: number[] = [];

export function AssetViewer() {
  const modal = useModal();
  const { dispatch } = useApp();
  const ref = useRef<HTMLDialogElement>(null);
  const open = modal.open && modal.kind === 'asset' && !!modal.assetId;

  useEffect(() => {
    const d = ref.current;
    if (!d) return;
    if (open && !d.open) {
      d.showModal();
      // showModal focuses the first button (close) and draws its ring;
      // keep focus on the dialog itself instead.
      d.focus();
    }
    if (!open && d.open) d.close();
    document.documentElement.style.overflow = open ? 'hidden' : '';
  }, [open]);

  return (
    <dialog
      ref={ref}
      aria-label="Photo"
      tabIndex={-1}
      className="asset-viewer m-0 outline-none h-[100dvh] max-h-none w-screen max-w-none border-0 bg-bg-0 p-0 text-fg"
      // React re-dispatches a nested dialog's (the diary picker's) close
      // event up the component tree: only this dialog's own close counts.
      onClose={e => {
        if (e.target === e.currentTarget) dispatch({ type: 'CLOSE_MODAL' });
      }}
    >
      {open && <AssetDetail assetId={modal.assetId!} siblings={modal.siblings} />}
    </dialog>
  );
}

export function AssetDetail({ assetId, siblings }: { assetId: string; siblings: string[] | null }) {
  const [data, setData] = useState<AssetDetailType | null>(null);
  const [error, setError] = useState<Error | null>(null);
  const [copied, setCopied] = useState(false);
  const [boxMode, setBoxMode] = usePersistedState<BoxMode>('botanisense:viewer-box-mode', 'auto', isBoxMode);
  const [panel, setPanel] = usePersistedState<boolean>('botanisense:viewer-info', true, isBool);
  const [activeBox, setActiveBox] = useState<number | null>(null);
  const [similarDetectionId, setSimilarDetectionId] = useState<number | null>(null);
  const [showAllPlants, setShowAllPlants] = useState(false);
  const [immichPublicUrl, setImmichPublicUrl] = useState<string | null>(null);
  // Box search needs the bbox backfill; /api/config reports the row count.
  const [bboxCount, setBboxCount] = useState(0);
  // KNN only shows when its reference index is built (debug-only feature).
  const [knnStatus, setKnnStatus] = useState<KnnStatus | null>(null);
  const [knnBusy, setKnnBusy] = useState(false);
  const assetIdRef = useRef<HTMLElement | null>(null);
  const panelRef = useRef<HTMLDivElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const lastStep = useRef(0);
  const setFilters = useUrlFilters();
  const { dispatch } = useApp();
  const push = useToasts();

  const index = siblings ? siblings.indexOf(assetId) : -1;
  const prevId = index > 0 ? siblings![index - 1] : null;
  const nextId = index >= 0 && siblings && index < siblings.length - 1 ? siblings[index + 1] : null;
  const go = useCallback(
    (id: string | null) => {
      if (id) dispatch({ type: 'OPEN_MODAL', assetId: id });
    },
    [dispatch],
  );
  const openOther = useCallback((id: string) => dispatch({ type: 'OPEN_MODAL', assetId: id }), [dispatch]);

  useEffect(() => {
    let cancelled = false;
    setData(null);
    setError(null);
    setCopied(false);
    setActiveBox(null);
    setSimilarDetectionId(null);
    setShowAllPlants(false);
    panelRef.current?.scrollTo({ top: 0 });
    // Flicking through: only ask for the photo that is stopped on.
    const now = Date.now();
    const wait = now - lastStep.current < 500 ? 300 : 0;
    lastStep.current = now;
    const timer = window.setTimeout(() => {
      getAsset(assetId)
        .then(d => { if (!cancelled) setData(d); })
        .catch(e => { if (!cancelled) setError(e); });
    }, wait);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [assetId]);

  // Warm the neighbours' previews so stepping feels instant.
  useEffect(() => {
    const timer = window.setTimeout(() => {
      for (const id of [nextId, prevId]) {
        if (id) new Image().src = thumbUrl(id, 'preview');
      }
    }, 250);
    return () => window.clearTimeout(timer);
  }, [nextId, prevId]);

  useEffect(() => {
    let cancelled = false;
    getConfig()
      .then(c => {
        if (cancelled) return;
        setImmichPublicUrl(c.immich_public_url);
        setBboxCount(c.bbox_embeddings ?? 0);
      })
      .catch(() => { /* no Immich link */ });
    getKnnStatus()
      .then(s => { if (!cancelled) setKnnStatus(s); })
      .catch(() => { /* KNN section stays hidden */ });
    return () => { cancelled = true; };
  }, []);

  // ←/→ step through the list; ignored while typing or when another dialog
  // (the diary picker) is on top. Escape is the dialog's own cancel.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey) return;
      const t = e.target as HTMLElement | null;
      if (t?.closest('input, textarea, select, [contenteditable="true"]')) return;
      const dialogs = document.querySelectorAll('dialog[open]');
      if (dialogs[dialogs.length - 1] !== stageRef.current?.closest('dialog')) return;
      if (e.key === 'ArrowLeft' && prevId) { e.preventDefault(); go(prevId); }
      if (e.key === 'ArrowRight' && nextId) { e.preventDefault(); go(nextId); }
      if (e.key === 'i') setPanel(!panel);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [prevId, nextId, go, panel, setPanel]);

  const handleReclassifyAll = async () => {
    if (knnBusy) return;
    setKnnBusy(true);
    try {
      // force: an explicit click must always recompute.
      const r = await reclassify([assetId], undefined, true);
      const row = r.results?.[assetId] ?? null;
      setData(d => (d ? { ...d, knn: row } : d));
      push({ kind: 'success', message: row?.top_species ? `KNN → ${row.top_species}` : 'KNN found no match for this asset' }, 3000);
    } catch (e) {
      push({ kind: 'error', message: e instanceof Error ? e.message : String(e) }, 4000);
    } finally {
      setKnnBusy(false);
    }
  };

  const handleReclassifyBbox = async (detectionId: number) => {
    if (!knnStatus?.index_built) {
      push({ kind: 'info', message: 'Build the KNN index first (Run page → Build KNN index)' }, 3500);
      return;
    }
    try {
      const r = await reclassifyBbox({ asset_id: assetId, detection_id: detectionId });
      push({ kind: 'success', message: `Crop KNN → ${r.result.top_species ?? '(no match)'} (${(r.result.score * 100).toFixed(1)}%)` }, 3500);
    } catch (e) {
      push({ kind: 'error', message: e instanceof Error ? e.message : String(e) }, 4000);
    }
  };

  const handleCopy = async () => {
    const result = await copyTextOrSelect(assetId, assetIdRef.current);
    if (result === 'copied') {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } else if (result === 'selected') {
      push({ kind: 'info', message: 'Clipboard is blocked on HTTP. The asset ID is selected — press Ctrl+C or long-press to copy.' }, 6000);
    } else {
      push({ kind: 'error', message: 'Copy failed — select the ID manually.' }, 3000);
    }
  };

  const close = () => dispatch({ type: 'CLOSE_MODAL' });
  const immichHref = immichPublicUrl ? `${immichPublicUrl.replace(/\/$/, '')}/photos/${assetId}` : null;
  const fullTop1 = data?.top_predictions[0];
  const attribution = data?.plant_attribution;
  const rows = attribution?.rows ?? [];
  // The breadcrumb follows the headline plant, not the whole-photo top-1
  // (on a table of pots those disagree).
  const taxon = rows[0] ?? fullTop1;
  const head = data ? headline(data) : null;
  const plantaeScore = data?.taxon_scores?.Plantae;
  const debugDetections = (data?.detections ?? []).filter(d => d.score >= 0.2);
  const findSimilar = (id: number) => {
    setPanel(true);
    setSimilarDetectionId(id);
    window.setTimeout(() => document.getElementById('viewer-similar')?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 60);
  };

  // Leave the viewer for a page of the app.
  const leaveTo = (go: () => void) => {
    close();
    go();
  };
  const film = !!siblings && index >= 0 && siblings.length > 1;

  const chromeBtn =
    'flex h-9 items-center gap-1.5 rounded-full bg-black/45 text-[12.5px] text-white/90 backdrop-blur outline-none hover:bg-black/70 hover:text-white focus-visible:ring-2 focus-visible:ring-white/60';
  const arrow =
    'absolute top-1/2 hidden h-12 w-12 -translate-y-1/2 items-center justify-center rounded-full bg-black/40 text-white/85 backdrop-blur transition-opacity hover:bg-black/70 hover:text-white [@media(hover:hover)]:flex';

  return (
    <div className="flex h-full flex-col lg:flex-row">
      <div ref={stageRef} className={`relative flex flex-col bg-black lg:h-full lg:min-w-0 lg:flex-1 ${panel ? 'h-[52dvh] shrink-0' : 'min-h-0 flex-1'}`}>
        <div className="relative min-h-0 flex-1">
          <PhotoStage
            key={assetId}
            assetId={assetId}
            alt={data?.original_file_name ?? ''}
            detections={data?.detections ?? NO_BOXES}
            highlightIds={attribution?.highlight_detection_ids ?? NO_IDS}
            boxMode={boxMode}
            activeId={activeBox}
            onBoxClick={bboxCount > 0 ? findSimilar : undefined}
            onPrev={prevId ? () => go(prevId) : undefined}
            onNext={nextId ? () => go(nextId) : undefined}
            onClose={close}
          />
          {error && <div className="absolute inset-x-0 bottom-6 px-6 text-center text-[13px] text-red-300">Could not load the details of this photo: {error.message}</div>}

          <div className="pointer-events-none absolute inset-x-0 top-0 flex items-center justify-between gap-2 p-3">
            <button type="button" className={`${chromeBtn} pointer-events-auto w-9 justify-center`} onClick={close} aria-label="Close" title="Close (Esc)">
              <IconX />
            </button>
            <div className="pointer-events-auto flex items-center gap-2">
              {(data?.detections?.length ?? 0) > 0 && (
                <button
                  type="button"
                  className={`${chromeBtn} px-3`}
                  onClick={() => setBoxMode(BOX_MODES[(BOX_MODES.indexOf(boxMode) + 1) % BOX_MODES.length]!)}
                  aria-label={`Plant boxes: ${BOX_LABEL[boxMode]}`}
                  title="Plant boxes: on hover, always, or never"
                >
                  <IconBoxes />
                  <span className="hidden sm:inline">{BOX_LABEL[boxMode]}</span>
                </button>
              )}
              {immichHref && (
                <a href={immichHref} target="_blank" rel="noopener noreferrer" className={`${chromeBtn} px-3 no-underline`} title="Open this photo in Immich">
                  Immich
                  <IconExternal />
                </a>
              )}
              <button type="button" className={`${chromeBtn} w-9 justify-center ${panel ? 'bg-white/25' : ''}`} onClick={() => setPanel(!panel)} aria-pressed={panel} aria-label="Photo details" title="Details (i)">
                <Svg size={18}><circle cx="12" cy="12" r="9" /><line x1="12" y1="11" x2="12" y2="16" /><line x1="12" y1="8" x2="12" y2="8" /></Svg>
              </button>
            </div>
          </div>

          {prevId && (
            <button type="button" onClick={() => go(prevId)} aria-label="Previous photo" title="Previous (←)" className={`${arrow} left-3`}>
              <IconLeft />
            </button>
          )}
          {nextId && (
            <button type="button" onClick={() => go(nextId)} aria-label="Next photo" title="Next (→)" className={`${arrow} right-3`}>
              <IconRight />
            </button>
          )}
        </div>
        {film && (
          <div className={`h-[74px] shrink-0 ${panel ? 'hidden lg:block' : ''}`}>
            <Filmstrip ids={siblings} index={index} onPick={go} />
          </div>
        )}
      </div>

      {/* ---------- info panel ---------- */}
      <div
        ref={panelRef}
        className={`min-h-0 flex-1 overflow-y-auto bg-bg-1 text-[13px] lg:w-[400px] lg:flex-none xl:w-[430px] ${panel ? '' : 'hidden'}`}
      >
        {data && head && (
          <>
            <header className="px-5 pt-6 pb-5">
              <h2 className="m-0 font-display text-[28px] font-semibold leading-tight text-fg">{head.title}</h2>
              {head.latin && <div className="mt-1 font-display text-[15px] italic text-fg-1">{head.latin}</div>}
              <div className="mt-2.5 flex flex-wrap items-center gap-x-4 gap-y-1 text-[13px] text-fg-1">
                <span>{formatWhen(data.captured_at) || data.original_file_name}</span>
                {data.latitude != null && data.longitude != null && (
                  <button
                    type="button"
                    className="text-accent hover:underline"
                    onClick={() => leaveTo(() => {
                      showOnMap(data.latitude!, data.longitude!);
                      navigate('map');
                    })}
                  >
                    Show on map
                  </button>
                )}
              </div>
              {(data.plant_groups?.length ?? 0) > 0 && (
                <div className="mt-4 flex flex-col gap-1.5">
                  {data.plant_groups!.slice(0, 4).map(g => (
                    <button
                      key={g.cluster_id}
                      type="button"
                      onClick={() => leaveTo(() => {
                        setFilters({ group_by: 'cluster', cluster_id: g.cluster_id, page: 0 });
                        navigate('browse-content');
                      })}
                      className="flex items-center gap-3 rounded-xl bg-bg-2 px-3.5 py-2.5 text-left transition-colors hover:bg-line2 focus:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                    >
                      <span className="min-w-0 flex-1 truncate font-display text-[16px] font-semibold text-fg">{g.name === 'Mixed' ? 'Unnamed look-alikes' : g.name}</span>
                      <span className="shrink-0 text-[12.5px] tabular-nums text-fg-1">{g.n_assets.toLocaleString()} photos</span>
                      <span className="text-fg-1"><IconChevron /></span>
                    </button>
                  ))}
                </div>
              )}
              {BotanisenseAssetActions && (
                <div className="mt-3.5">
                  <Suspense fallback={null}>
                    <BotanisenseAssetActions assetId={data.asset_id} detail={data} />
                  </Suspense>
                </div>
              )}
            </header>

            <Section
              title="Plants in this photo"
              aside={rows.length > 0 ? <span className="text-[11px] text-fg-2">{rows.length} found</span> : null}
            >
              {(taxon?.family || taxon?.genus) && (
                <div className="mb-2 flex flex-wrap items-center gap-1.5 text-[13px] text-fg-1">
                  {taxon?.family && (
                    <a href={googleSearchUrl(taxon.family, 'plant family')} target="_blank" rel="noopener noreferrer" className="text-fg-1 no-underline hover:text-accent" title={`Search the web for family ${taxon.family}`}>
                      {taxon.family}
                    </a>
                  )}
                  {taxon?.family && taxon?.genus && <IconChevron />}
                  {taxon?.genus && (
                    <a href={googleSearchUrl(taxon.genus, 'plant genus')} target="_blank" rel="noopener noreferrer" className="italic text-fg-1 no-underline hover:text-accent" title={`Search the web for genus ${taxon.genus}`}>
                      {taxon.genus}
                    </a>
                  )}
                </div>
              )}
              {rows.length === 0 ? (
                <p className="m-0 text-[12.5px] italic text-fg-1">
                  No plants confidently identified in this photo.
                  {attribution?.plantae_score != null && <> Plant score {formatPct(attribution.plantae_score)}.</>}
                </p>
              ) : (
                <ul className="-mx-2 m-0 list-none p-0">
                  {(showAllPlants ? rows : rows.slice(0, PLANTS_SHOWN)).map((r, i) => (
                    <PlantRow
                      key={`${r.species}-${i}`}
                      r={r}
                      onHover={on => setActiveBox(on ? r.detection_id : null)}
                      onSimilar={bboxCount > 0 && r.detection_id != null ? () => findSimilar(r.detection_id!) : undefined}
                    />
                  ))}
                </ul>
              )}
              {rows.length > PLANTS_SHOWN && (
                <button type="button" className="mt-1.5 text-[12px] text-accent hover:underline" onClick={() => setShowAllPlants(v => !v)}>
                  {showAllPlants ? 'Show fewer' : `Show all ${rows.length}`}
                </button>
              )}
              {bboxCount > 0 && boxMode !== 'off' && (data.detections?.length ?? 0) > 0 && (
                <p className="mt-2.5 mb-0 text-[12.5px] text-fg-2">Click a box on the photo to find that plant in other photos.</p>
              )}
            </Section>

            {similarDetectionId != null && (
              <div id="viewer-similar" className="border-t border-line px-5 py-4">
                <BboxNeighbors
                  detectionId={similarDetectionId}
                  onClose={() => setSimilarDetectionId(null)}
                  onOpenAsset={openOther}
                />
              </div>
            )}

            {data.library_neighbors.length > 0 && (
              <Section title="Similar photos">
                <div className="grid grid-cols-4 gap-1.5">
                  {data.library_neighbors.map(n => (
                    <button
                      key={n.asset_id}
                      type="button"
                      onClick={() => openOther(n.asset_id)}
                      title={`${n.original_file_name ?? n.asset_id} · ${formatPct(n.similarity, 1)}`}
                      className="group relative overflow-hidden rounded-md bg-bg-0 p-0"
                    >
                      <img src={thumbUrl(n.asset_id)} alt="" loading="lazy" className="aspect-square w-full object-cover transition-transform group-hover:scale-[1.03]" />
                    </button>
                  ))}
                </div>
              </Section>
            )}

            {knnStatus?.index_built && (
              <Section
                title="KNN match (debug)"
                aside={
                  <button type="button" className="text-[11px] text-fg-1 underline hover:text-fg disabled:opacity-50" onClick={handleReclassifyAll} disabled={knnBusy}>
                    {knnBusy ? 'Running…' : 'Re-run'}
                  </button>
                }
              >
                {data.knn?.top_species ? (
                  <>
                    <div className="text-[13px]">
                      {data.knn.top_species}
                      {data.knn.common_name ? ` (${data.knn.common_name})` : ''}
                      <span className="text-fg-1"> · vote {formatPct(data.knn.score)}</span>
                    </div>
                    <KnnRefNeighbors neighbors={data.knn.neighbors ?? []} />
                  </>
                ) : (
                  <p className="m-0 text-[12px] text-fg-1">{data.knn ? 'KNN ran but found no confident match.' : 'No KNN result for this photo yet.'}</p>
                )}
              </Section>
            )}

            <Section title="Details">
              <dl className="m-0 grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-[12.5px]">
                <dt className="text-fg-2">File</dt>
                <dd className="m-0 truncate text-fg" title={data.original_file_name}>{data.original_file_name}</dd>
                {data.captured_at && (
                  <>
                    <dt className="text-fg-2">Taken</dt>
                    <dd className="m-0 text-fg">{new Date(data.captured_at).toLocaleString('en-US')}</dd>
                  </>
                )}
                {plantaeScore != null && (
                  <>
                    <dt className="text-fg-2">Plant score</dt>
                    <dd className="m-0 text-fg">{formatPct(plantaeScore)}</dd>
                  </>
                )}
                <dt className="text-fg-2">Asset ID</dt>
                <dd className="m-0 flex min-w-0 items-center gap-2">
                  <code ref={assetIdRef} className="truncate font-mono text-[11px] text-fg-1" title={data.asset_id}>{data.asset_id}</code>
                  <button type="button" onClick={handleCopy} className="flex shrink-0 items-center gap-1 text-[11px] text-fg-1 hover:text-fg" aria-label="Copy asset ID">
                    {copied ? <><span className="text-accent"><IconCheck /></span><span className="text-accent">Copied</span></> : <IconCopy />}
                  </button>
                </dd>
              </dl>
            </Section>

            <Section title="Debug">
              <details>
                <summary className="cursor-pointer text-[12px] text-fg-1 hover:text-fg">
                  Top-{Math.min(5, data.top_predictions.length)} whole-photo predictions
                </summary>
                <div className="pt-1 pb-2">
                  <Predictions items={(data.top_predictions ?? []).slice(0, 5)} />
                </div>
              </details>
              {debugDetections.length > 0 && (
                <details className="mt-1.5">
                  <summary className="cursor-pointer text-[12px] text-fg-1 hover:text-fg">
                    Detections ({debugDetections.length}, per crop)
                  </summary>
                  {debugDetections.map(d => (
                    <div key={d.id}>
                      <DetectionBlock det={d} fullTop1={fullTop1} />
                      <div className="flex items-center gap-3">
                        {bboxCount > 0 && (
                          <button type="button" className="text-[11px] text-accent underline hover:text-fg" onClick={() => findSimilar(d.id)}>
                            Similar
                          </button>
                        )}
                        <button type="button" className="text-[11px] text-fg-1 underline hover:text-fg" onClick={() => handleReclassifyBbox(d.id)}>
                          Reclassify crop
                        </button>
                      </div>
                    </div>
                  ))}
                </details>
              )}
            </Section>
          </>
        )}
      </div>
    </div>
  );
}
