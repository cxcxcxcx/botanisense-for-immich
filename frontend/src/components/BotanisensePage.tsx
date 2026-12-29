// The Diary tab: the user's BotaniSense plant diaries, live from Firestore,
// with every diary photo linked to its original in the Immich library and a
// "more of this plant in your library" search per plant diary.
//
// Routes: #botanisense (shelf), #botanisense/<tagId> (one diary),
// #botanisense/all (every entry). Only in BotaniSense-enabled builds.
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { onAuthStateChanged, type User } from 'firebase/auth';
import { collection, doc, limit, onSnapshot, orderBy, query } from 'firebase/firestore';
import { botanisenseAuth, botanisenseDb, botanisenseImageUrl } from '../lib/botanisense';
import { getConfig } from '../api/endpoints';
import {
  findSamePlant,
  matchCloudPhotos,
  readCloudPhotos,
  type DiaryBox,
  type DiaryLink,
  type DiarySimilarResponse,
} from '../api/botanisenseLocal';
import { useViewer } from '../hooks/useViewer';
import { onUrlChange, pushUrl, savedScroll, withPhoto } from '../lib/nav';
import { usePersistedState } from '../hooks/usePersistedState';
import {
  addPhotosToPlantDiary,
  buildPlantEntryTag,
  importAssetToBotanisense,
  requestCloudAnalysis,
  type DiaryPhoto,
  type PlantEntryTag,
} from '../lib/botanisenseDiary';
import { BotanisenseAccountMenu, BotanisenseConnect } from './BotanisenseConnect';

interface DiaryTag {
  type: 'plant' | 'container' | 'location';
  id: string;
  name: string;
  plantName?: string;
  instanceName?: string;
  // diaryTags/data fields (the "diary books"); absent on entry-embedded tags.
  speciesName?: string;
  nickname?: string;
  entryCount?: number;
  lastEntryAt?: unknown;
  coverPhotoUrl?: string;
  coverPhotoDocId?: string;
  coverPhotoBox?: number[];
  imageUrl?: string;
  status?: string;
}

interface DiaryEntry {
  id: string;
  notes?: string;
  tags?: DiaryTag[];
  photoDocIds?: string[];
  photoDownloadURLs?: string[];
  timestamp?: unknown;
  kind?: string;
  photoBoxes?: Record<string, DiaryBox>;
}

interface PlantRef {
  id: string;
  label: string;
  tag: PlantEntryTag;
}

const TAG_ICON: Record<DiaryTag['type'], string> = { plant: '🌱', container: '🪴', location: '📍' };
const KIND_LABEL: Record<DiaryTag['type'], string> = { plant: 'Plants', container: 'Containers', location: 'Places' };

const isBool = (v: unknown): v is boolean => typeof v === 'boolean';

// S0 (cloud vector) matches at/above this show directly; calibrated on the
// user's diary (scripts/diary_s0_probe.py).
const S0_STRONG = 0.88;

/** #botanisense → null (shelf), #botanisense/all → 'all', #botanisense/<id> → id. */
function readDiaryRoute(): string | null {
  const h = window.location.hash.replace(/^#/, '');
  if (!h.startsWith('botanisense/')) return null;
  return decodeURIComponent(h.slice('botanisense/'.length)) || null;
}

function goDiary(id: string | null): void {
  pushUrl(withPhoto(window.location.search, null), id ? `#botanisense/${encodeURIComponent(id)}` : '#botanisense');
}

/** Focus a cover on the plant: object-position at the box centre. */
function coverPosition(box: number[] | undefined): string | undefined {
  if (!box || box.length !== 4) return undefined;
  const [y0, x0, y1, x1] = box.map(Number) as [number, number, number, number];
  return `${((x0 + x1) / 20).toFixed(1)}% ${((y0 + y1) / 20).toFixed(1)}%`;
}

function tagCover(tag: DiaryTag): string | null {
  const path = tag.coverPhotoUrl || tag.imageUrl;
  return path ? botanisenseImageUrl(path) : null;
}

function toDate(value: unknown): Date | null {
  if (!value) return null;
  if (typeof value === 'object') {
    const maybe = value as { toDate?: () => Date; seconds?: number };
    if (typeof maybe.toDate === 'function') return maybe.toDate();
    if (typeof maybe.seconds === 'number') return new Date(maybe.seconds * 1000);
  }
  if (typeof value === 'string' || typeof value === 'number') {
    const parsed = new Date(value);
    return Number.isNaN(parsed.getTime()) ? null : parsed;
  }
  return null;
}

function tagLabel(tag: DiaryTag): string {
  if (tag.type === 'plant') return tag.instanceName || tag.plantName || tag.name;
  return tag.name;
}

function plural(n: number, one: string, many = `${one}s`): string {
  return `${n.toLocaleString()} ${n === 1 ? one : many}`;
}

// ---------------------------------------------------------------------------
// Shelf

function DiaryShelf({
  tags,
  entries,
  links,
}: {
  tags: DiaryTag[];
  entries: DiaryEntry[];
  links: Record<string, DiaryLink>;
}) {
  const [kind, setKind] = usePersistedState<DiaryTag['type']>(
    'botanisense.shelfKind',
    'plant',
    (v): v is DiaryTag['type'] => v === 'plant' || v === 'container' || v === 'location',
  );
  const [q, setQ] = useState('');
  const counts = useMemo(() => {
    const byType = { plant: 0, container: 0, location: 0 };
    for (const t of tags) byType[t.type] = (byType[t.type] ?? 0) + 1;
    return byType;
  }, [tags]);
  // Photos per diary that have an original in the library.
  const inLibrary = useMemo(() => {
    const out = new Map<string, number>();
    for (const e of entries) {
      const n = (e.photoDocIds ?? []).filter(pid => links[pid]?.status === 'matched').length;
      if (!n) continue;
      for (const t of e.tags ?? []) out.set(t.id, (out.get(t.id) ?? 0) + n);
    }
    return out;
  }, [entries, links]);
  const needle = q.trim().toLowerCase();
  const list = tags
    .filter(t => t.type === kind)
    .filter(t => !needle || [t.name, t.nickname, t.speciesName].some(v => v?.toLowerCase().includes(needle)))
    .sort((a, b) => {
      const la = toDate(a.lastEntryAt)?.getTime() ?? 0;
      const lb = toDate(b.lastEntryAt)?.getTime() ?? 0;
      return lb - la || (b.entryCount ?? 0) - (a.entryCount ?? 0) || a.name.localeCompare(b.name);
    });

  return (
    <div>
      <div className="mb-4 flex flex-wrap items-center gap-2">
        <div className="flex rounded-lg border border-line2 bg-bg-1 p-0.5" role="tablist" aria-label="Diary kind">
          {(['plant', 'container', 'location'] as const).map(k => (
            <button
              key={k}
              type="button"
              role="tab"
              aria-selected={kind === k}
              onClick={() => setKind(k)}
              className={`rounded-md px-3 py-1 text-[12.5px] ${kind === k ? 'bg-bg-2 text-fg' : 'text-fg-2 hover:text-fg'}`}
            >
              {KIND_LABEL[k]} <span className="tabular-nums text-fg-2">{counts[k]}</span>
            </button>
          ))}
        </div>
        <a href="#botanisense/all" className="rounded-lg px-2 py-1 text-[12.5px] text-fg-1 no-underline hover:text-fg">
          All entries <span className="tabular-nums text-fg-2">{entries.length}</span>
        </a>
        <input
          type="search"
          value={q}
          onChange={e => setQ(e.target.value)}
          placeholder="Search diaries"
          className="ml-auto w-full rounded-lg border border-line2 bg-bg-1 px-3 py-1.5 text-[12.5px] text-fg sm:w-56"
        />
      </div>
      {list.length === 0 && <p className="text-[13px] text-fg-1">{needle ? 'No diary matches.' : 'No diaries here yet.'}</p>}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6">
        {list.map(t => {
          const cover = tagCover(t);
          const last = toDate(t.lastEntryAt);
          const lib = inLibrary.get(t.id) ?? 0;
          return (
            <a
              key={t.id}
              href={`#botanisense/${encodeURIComponent(t.id)}`}
              className={`group overflow-hidden rounded-xl border border-line2 bg-bg-1 no-underline transition-colors hover:border-accent ${
                t.status === 'gone' ? 'opacity-55' : ''
              }`}
            >
              <div className="aspect-square w-full overflow-hidden bg-bg-2">
                {cover ? (
                  <img
                    src={cover}
                    alt=""
                    loading="lazy"
                    className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-[1.03]"
                    style={{ objectPosition: coverPosition(t.coverPhotoBox) }}
                  />
                ) : (
                  <div className="flex h-full w-full items-center justify-center text-3xl">{TAG_ICON[t.type]}</div>
                )}
              </div>
              <div className="px-3 py-2.5">
                <div className="truncate text-[13.5px] font-medium text-fg">{t.nickname || t.name}</div>
                {t.speciesName && (
                  <div className="truncate text-[11.5px] text-fg-2" title={t.speciesName}>
                    {t.speciesName}
                  </div>
                )}
                <div className="mt-1.5 flex items-center gap-1.5 text-[11px] text-fg-2">
                  <span>{plural(t.entryCount ?? 0, 'entry', 'entries')}</span>
                  {last && <span>· {last.toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' })}</span>}
                </div>
                {lib > 0 && (
                  <div className="mt-0.5 flex items-center gap-1 text-[11px] text-fg-1" title="Diary photos whose original is in your Immich library">
                    <span className="h-1.5 w-1.5 rounded-full bg-accent" aria-hidden="true" />
                    {plural(lib, 'photo')} in library
                  </div>
                )}
              </div>
            </a>
          );
        })}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Library link under a diary photo

/** Where this diary photo is in the library. Scanned assets open in the
 *  viewer; the rest in Immich. The file name is shown so a match can be
 *  checked at a glance. */
function LocalOriginal({
  link,
  immichUrl,
  onOpen,
}: {
  link: DiaryLink | undefined;
  immichUrl: string | null;
  onOpen: (assetId: string) => void;
}) {
  if (!link) return <div className="mt-1 h-4" aria-hidden="true" />;
  const cloudFile = [
    link.cloud_name ? `phone file: ${link.cloud_name}` : null,
    link.cloud_captured_at ? `taken ${new Date(link.cloud_captured_at).toLocaleString()}` : null,
  ]
    .filter(Boolean)
    .join(' · ');
  if (link.status !== 'matched' || !link.asset_id) {
    const near = link.candidates.map(c => c.name).filter(Boolean).slice(0, 3);
    return (
      <div
        className="mt-1 flex items-center gap-1 text-[10.5px] leading-tight text-fg-2"
        title={`No original found in your Immich library.${near.length ? ` Closest: ${near.join(', ')}` : ''}${cloudFile ? `\n${cloudFile}` : ''}`}
      >
        <span className="h-1.5 w-1.5 shrink-0 rounded-full border border-fg-2" aria-hidden="true" />
        not in library
      </div>
    );
  }
  const assetId = link.asset_id;
  const fileName = link.candidates.find(c => c.asset_id === assetId)?.name ?? '';
  const copies = link.asset_ids.length;
  const how =
    link.method === 'import'
      ? 'Uploaded from this library'
      : link.method === 'heuristic'
        ? 'Matched by capture time / file name'
        : `Same picture (image match ${Math.round((link.score ?? 0) * 100)}%)`;
  const title = [
    `In your library: ${fileName || assetId}`,
    how,
    copies > 1 ? `${copies} copies` : '',
    link.scanned ? 'Opens here' : 'Not scanned here yet — opens in Immich',
    cloudFile,
  ]
    .filter(Boolean)
    .join('\n');
  const body = (
    <>
      <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${link.scanned ? 'bg-accent' : 'border border-accent'}`} aria-hidden="true" />
      <span className="truncate">{fileName || 'in library'}</span>
      {link.method === 'heuristic' && <span className="text-fg-2" aria-label="unconfirmed">?</span>}
      {!link.scanned && immichUrl && <span aria-hidden="true">↗</span>}
    </>
  );
  const cls = 'mt-1 flex w-full min-w-0 items-center gap-1 p-0 text-left text-[10.5px] leading-tight text-fg-1 no-underline hover:text-fg';
  if (link.scanned) {
    return (
      <button type="button" className={cls} title={title} onClick={() => onOpen(assetId)}>
        {body}
      </button>
    );
  }
  return immichUrl ? (
    <a className={cls} title={title} href={`${immichUrl}/photos/${assetId}`} target="_blank" rel="noreferrer">
      {body}
    </a>
  ) : (
    <div className={cls} title={title}>
      {body}
    </div>
  );
}

// ---------------------------------------------------------------------------
// "More of this plant in your library"

function PlantPanel({
  user,
  plant,
  entries,
  links,
  allDiaryPhotoIds,
  coverPhoto,
  matching,
  onOpen,
}: {
  user: User;
  plant: PlantRef;
  entries: DiaryEntry[];
  links: Record<string, DiaryLink>;
  allDiaryPhotoIds: string[];
  /** The diary's cover photo (+ its plant box): a seed even with no entries. */
  coverPhoto: { id: string; box: DiaryBox | null } | null;
  /** Diary photos are still being matched to the library. */
  matching: boolean;
  onOpen: (assetId: string, siblings: string[]) => void;
}) {
  const seeds = useMemo(() => {
    const out = new Map<string, DiaryBox | null>();
    for (const e of entries) {
      if (!(e.tags ?? []).some(t => t.type === 'plant' && t.id === plant.id)) continue;
      for (const pid of e.photoDocIds ?? []) {
        if (!out.has(pid)) out.set(pid, e.photoBoxes?.[pid] ?? null);
      }
    }
    if (coverPhoto && !out.has(coverPhoto.id)) out.set(coverPhoto.id, coverPhoto.box);
    return out;
  }, [entries, plant.id, coverPhoto]);
  // A seed works if its library copy is scanned (BioCLIP-2 box + photo), or
  // through the cloud photo's own BioCLIP-Mobile vector.
  const usable = [...seeds.keys()].filter(
    pid => (links[pid]?.status === 'matched' && links[pid]?.scanned) || links[pid]?.has_cloud_vector,
  );
  const scannedSeeds = usable.filter(pid => links[pid]?.scanned).length;
  const [result, setResult] = useState<DiarySimilarResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const seedKey = usable.join(',');

  useEffect(() => {
    if (!seedKey) {
      setResult(null);
      return;
    }
    let cancelled = false;
    setBusy(true);
    setErr(null);
    findSamePlant(
      seedKey.split(',').map(pid => ({ cloud_photo_id: pid, box: seeds.get(pid) ?? null })),
      allDiaryPhotoIds,
      40,
    )
      .then(r => !cancelled && setResult(r))
      .catch(e => !cancelled && setErr(e instanceof Error ? e.message : String(e)))
      .finally(() => !cancelled && setBusy(false));
    return () => {
      cancelled = true;
    };
    // Keyed on the seed set only: allDiaryPhotoIds / seeds change identity on
    // every Firestore snapshot and would refire the search for nothing.
  }, [seedKey]);

  // The two spaces score differently: S0 whole-photo cosines run higher for
  // unrelated photos, so its "strong" bar is higher.
  const isStrong = (n: { similarity: number; space: string }) => n.similarity >= (n.space === 's0' ? S0_STRONG : 0.85);
  const strong = (result?.neighbors ?? []).filter(isStrong);
  const more = (result?.neighbors ?? []).filter(n => !isStrong(n));
  const [showMore, setShowMore] = useState(false);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [cloudAnalysis, setCloudAnalysis] = usePersistedState('botanisense.diaryCloudAnalysis', false, isBool);
  const [adding, setAdding] = useState<string | null>(null);
  const [addResult, setAddResult] = useState<{ ok: boolean; text: string } | null>(null);
  const shown = showMore ? [...strong, ...more] : strong;

  const toggle = (assetId: string) =>
    setSelected(prev => {
      const next = new Set(prev);
      if (next.has(assetId)) next.delete(assetId);
      else next.add(assetId);
      return next;
    });

  const addToDiary = async () => {
    const picks = (result?.neighbors ?? []).filter(n => selected.has(n.asset_id));
    if (picks.length === 0 || adding) return;
    setAddResult(null);
    const photos: DiaryPhoto[] = [];
    let people = 0;
    let failed = 0;
    let analysisFailed = 0;
    let firstError = '';
    for (const [i, n] of picks.entries()) {
      setAdding(`Uploading ${i + 1}/${picks.length}…`);
      try {
        const r = await importAssetToBotanisense(user, n.asset_id);
        if (r.kind === 'skipped-person') {
          people += 1;
          continue;
        }
        photos.push({ photoId: r.photoId, imagePath: r.imagePath, capturedAt: r.capturedAt, box: n.box_2d });
        if (cloudAnalysis) {
          try {
            await requestCloudAnalysis(user, r.photoId);
          } catch (e) {
            analysisFailed += 1;
            console.warn('[botanisense] cloud analysis request failed', r.photoId, e);
          }
        }
      } catch (e) {
        failed += 1;
        if (!firstError) firstError = e instanceof Error ? e.message : String(e);
        console.warn('[botanisense] import failed', n.asset_id, e);
      }
    }
    try {
      if (photos.length > 0) {
        setAdding('Writing diary entries…');
        const r = await addPhotosToPlantDiary(user.uid, plant.tag, photos, entries);
        const parts = [`${plural(photos.length, 'photo')} added`];
        if (r.created) parts.push(`${r.created} new entr${r.created === 1 ? 'y' : 'ies'}`);
        if (r.appended) parts.push(`${r.appended} existing entr${r.appended === 1 ? 'y' : 'ies'} updated`);
        if (cloudAnalysis) parts.push(analysisFailed ? `${analysisFailed} cloud analysis requests failed` : 'sent for cloud analysis');
        if (people) parts.push(`${people} with people skipped`);
        if (failed) parts.push(`${failed} failed${firstError ? ` (${firstError})` : ''}`);
        setAddResult({ ok: failed === 0, text: parts.join(' · ') });
        setSelected(new Set());
      } else {
        const parts = [];
        if (people) parts.push(`${people} with people skipped`);
        if (failed) parts.push(`${failed} failed${firstError ? ` (${firstError})` : ''}`);
        setAddResult({ ok: false, text: parts.join(' · ') || 'Nothing added.' });
      }
    } catch (e) {
      setAddResult({ ok: false, text: `Diary write failed: ${e instanceof Error ? e.message : String(e)}` });
    } finally {
      setAdding(null);
    }
  };

  return (
    <section aria-label={`More photos of ${plant.label}`}>
      <p className="m-0 mb-4 text-[12.5px] text-fg-1">
        Photos in your library that are probably <span className="font-medium text-fg">{plant.label}</span> too — pick
        the right ones to add them to the diary.{' '}
        <span className="text-fg-2">
          Searched from {usable.length} of {plural(seeds.size, 'diary photo')}
          {usable.length > scannedSeeds ? ` (${usable.length - scannedSeeds} by their BotaniSense image vector)` : ''}.
        </span>
      </p>
      {!seedKey && matching && <p className="m-0 text-[13px] text-fg-1">Matching this diary's photos to your library…</p>}
      {!seedKey && !matching && (
        <p className="m-0 text-[13px] text-fg-1">
          {seeds.size === 0
            ? 'This diary has no photos yet, so there is nothing to search from.'
            : "None of this diary's photos can be searched from: they are neither in the scanned part of your library nor carry a BotaniSense image vector."}
        </p>
      )}
      {busy && <p className="m-0 text-[13px] text-fg-1">Searching your library…</p>}
      {err && <p role="alert" className="m-0 text-[13px] text-red-300">{err}</p>}
      {result && !busy && (
        <>
          {result.neighbors.length === 0 && <p className="m-0 text-[13px] text-fg-1">No similar photos found.</p>}
          {result.neighbors.length > 0 && strong.length === 0 && !showMore && (
            <p className="m-0 mb-2 text-[13px] text-fg-1">No close matches — only weaker ones.</p>
          )}
          <div className="grid grid-cols-3 gap-2 sm:grid-cols-5 lg:grid-cols-7 xl:grid-cols-8">
            {shown.map(n => {
              const on = selected.has(n.asset_id);
              return (
                <div
                  key={n.asset_id}
                  className={`group relative overflow-hidden rounded-lg ${on ? 'ring-2 ring-accent ring-offset-2 ring-offset-bg' : ''}`}
                >
                  <button
                    type="button"
                    onClick={() => onOpen(n.asset_id, shown.map(x => x.asset_id))}
                    className="block w-full p-0"
                    title={[n.original_file_name, n.common_name || n.species, n.captured_at?.slice(0, 10)].filter(Boolean).join(' · ')}
                  >
                    <img src={n.thumb_url} alt="" loading="lazy" className="aspect-square w-full object-cover" />
                  </button>
                  <button
                    type="button"
                    onClick={() => toggle(n.asset_id)}
                    aria-pressed={on}
                    aria-label={`${on ? 'Unselect' : 'Select'} ${n.original_file_name ?? n.asset_id}`}
                    className={`absolute top-1.5 left-1.5 flex h-6 w-6 items-center justify-center rounded-md border-2 text-[12px] transition-opacity ${
                      on
                        ? 'border-accent bg-accent text-bg opacity-100'
                        : 'border-white/80 bg-black/35 text-transparent opacity-0 group-hover:opacity-100 focus:opacity-100'
                    } ${selected.size > 0 ? 'opacity-100' : ''}`}
                  >
                    ✓
                  </button>
                  <span
                    className="pointer-events-none absolute right-1 bottom-1 rounded bg-black/65 px-1 text-[10px] tabular-nums text-white"
                    title={n.space === 's0' ? 'Matched with the BotaniSense image vector (whole photo)' : undefined}
                  >
                    {n.space === 's0' ? '≈' : ''}
                    {Math.round(n.similarity * 100)}%
                  </span>
                </div>
              );
            })}
          </div>
          {more.length > 0 && (
            <button type="button" className="mt-3 text-[12.5px] text-accent hover:underline" onClick={() => setShowMore(v => !v)}>
              {showMore ? 'Show only close matches' : `Show ${more.length} weaker matches`}
            </button>
          )}
          {addResult && (
            <p role="status" className={`mt-3 mb-0 text-[12.5px] ${addResult.ok ? 'text-fg-1' : 'text-red-300'}`}>
              {addResult.text}
            </p>
          )}
          {(selected.size > 0 || adding) && (
            <div className="sticky bottom-4 z-10 mt-4 flex flex-wrap items-center gap-3 rounded-full border border-line2 bg-bg-1/95 py-1.5 pr-1.5 pl-4 text-[12.5px] shadow-[0_10px_30px_rgba(0,0,0,0.45)] backdrop-blur">
              <span className="text-fg">
                <strong className="tabular-nums">{selected.size}</strong> selected
              </span>
              <label className="flex items-center gap-1.5 text-fg-1" title="Off: the photos keep this library's identification. On: BotaniSense also analyzes them in the cloud.">
                <input type="checkbox" checked={cloudAnalysis} onChange={e => setCloudAnalysis(e.target.checked)} disabled={adding !== null} />
                Also analyze in the cloud
              </label>
              <span className="hidden text-[11.5px] text-fg-2 md:inline">Same-day photos join one entry.</span>
              <button type="button" className="ml-auto text-fg-2 hover:text-fg" onClick={() => setSelected(new Set())} disabled={adding !== null}>
                Clear
              </button>
              <button
                type="button"
                disabled={selected.size === 0 || adding !== null}
                onClick={addToDiary}
                className="rounded-full bg-accent-dark px-4 py-1.5 font-medium text-white hover:bg-accent-hover disabled:opacity-40"
              >
                {adding ?? `Add to ${plant.label}`}
              </button>
            </div>
          )}
        </>
      )}
    </section>
  );
}

// ---------------------------------------------------------------------------
// Entries

function EntryList({
  entries,
  tagIndex,
  currentId,
  links,
  immichUrl,
  onOpen,
}: {
  entries: DiaryEntry[];
  tagIndex: Map<string, DiaryTag>;
  currentId: string | null;
  links: Record<string, DiaryLink>;
  immichUrl: string | null;
  onOpen: (assetId: string, siblings: string[]) => void;
}) {
  return (
    <div>
      {entries.map(entry => {
        const date = toDate(entry.timestamp);
        // The diary being viewed is implied; show only the other tags.
        const entryTags = (entry.tags ?? [])
          .map(tag => tagIndex.get(`${tag.type}:${tag.id}`) ?? tag)
          .filter(tag => tag.id !== currentId);
        const photos = entry.photoDownloadURLs ?? [];
        // addDiaryEntry builds both arrays from the same loop, so they line
        // up — unless a photo doc lacked a URL; then don't guess.
        const ids = entry.photoDocIds ?? [];
        const aligned = ids.length === photos.length;
        const openable = aligned
          ? ids.map(id => links[id]).filter(l => l?.status === 'matched' && l.scanned && l.asset_id).map(l => l!.asset_id!)
          : [];
        return (
          <article key={entry.id} className="grid gap-x-6 gap-y-2 border-t border-line py-5 sm:grid-cols-[8rem_1fr]">
            <time className="block" dateTime={date?.toISOString()}>
              {date ? (
                <>
                  <span className="block text-[14px] font-semibold text-fg">
                    {date.toLocaleDateString(undefined, { month: 'short', day: 'numeric' })}
                  </span>
                  <span className="block text-[11.5px] text-fg-2">
                    {date.toLocaleDateString(undefined, { year: 'numeric' })} ·{' '}
                    {date.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' })}
                  </span>
                </>
              ) : (
                <span className="text-[12px] text-fg-2">No date</span>
              )}
            </time>
            <div className="min-w-0">
              {entryTags.length > 0 && (
                <div className="mb-2 flex flex-wrap gap-1.5">
                  {entryTags.map(tag => (
                    <button
                      type="button"
                      key={`${tag.type}:${tag.id}`}
                      className="rounded-full border border-line2 px-2.5 py-[2px] text-[11.5px] text-fg-1 hover:border-accent hover:text-fg"
                      title={`${tag.plantName || tag.name} — open this diary`}
                      onClick={() => goDiary(tag.id)}
                    >
                      {TAG_ICON[tag.type] ?? ''} {tagLabel(tag)}
                    </button>
                  ))}
                </div>
              )}
              {entry.notes && (
                <p className="m-0 mb-3 max-w-[48rem] whitespace-pre-wrap text-[13.5px] leading-relaxed text-fg">{entry.notes}</p>
              )}
              {photos.length > 0 && (
                <div className="grid grid-cols-3 gap-2.5 sm:grid-cols-4 lg:grid-cols-6">
                  {photos.map((path, index) => (
                    <figure key={`${entry.id}:${index}`} className="m-0 min-w-0">
                      <img
                        src={botanisenseImageUrl(path)}
                        alt=""
                        loading="lazy"
                        className="aspect-square w-full rounded-lg bg-bg-2 object-cover"
                      />
                      {aligned && (
                        <LocalOriginal
                          link={links[ids[index] ?? '']}
                          immichUrl={immichUrl}
                          onOpen={assetId => onOpen(assetId, openable)}
                        />
                      )}
                    </figure>
                  ))}
                </div>
              )}
              {!entry.notes && photos.length === 0 && <p className="m-0 text-[12.5px] text-fg-2">Empty entry</p>}
            </div>
          </article>
        );
      })}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Page

export function BotanisensePage() {
  const [user, setUser] = useState<User | null>(botanisenseAuth.currentUser);
  // Firebase restores a saved session asynchronously; don't flash the
  // connect screen at a signed-in user.
  const [authReady, setAuthReady] = useState(!!botanisenseAuth.currentUser);
  const [entries, setEntries] = useState<DiaryEntry[]>([]);
  const [tags, setTags] = useState<DiaryTag[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const viewer = useViewer();
  const [links, setLinks] = useState<Record<string, DiaryLink>>({});
  const [matchState, setMatchState] = useState<{ busy: boolean; error: string | null; verifier: string | null }>({
    busy: false,
    error: null,
    verifier: null,
  });
  const [diaryId, setDiaryId] = useState<string | null>(readDiaryRoute);
  const [tab, setTab] = useState<'entries' | 'library'>('entries');
  const [immichUrl, setImmichUrl] = useState<string | null>(null);
  // Photo ids already sent to /match this session (the server caches; this
  // only avoids re-reading Firestore on every snapshot).
  const requested = useRef(new Set<string>());

  useEffect(() => {
    let alive = true;
    botanisenseAuth.authStateReady().then(() => alive && setAuthReady(true));
    const off = onAuthStateChanged(botanisenseAuth, next => {
      setUser(next);
      if (!next) {
        setEntries([]);
        setTags([]);
        setError(null);
        setLinks({});
        requested.current = new Set();
      }
    });
    return () => {
      alive = false;
      off();
    };
  }, []);

  // Braces matter: newer Chrome returns a Promise from scrollTo, and React
  // would call it as this effect's cleanup and crash the page.
  useLayoutEffect(() => {
    window.scrollTo(0, savedScroll());
  }, [diaryId]);

  useEffect(() => {
    let last = readDiaryRoute();
    const onHash = () => {
      const id = readDiaryRoute();
      if (id === last) return; // a photo opened or closed
      last = id;
      setDiaryId(id);
      setTab('entries');
    };
    return onUrlChange(onHash);
  }, []);

  useEffect(() => {
    getConfig()
      .then(c => setImmichUrl(c.immich_public_url ? c.immich_public_url.replace(/\/$/, '') : null))
      .catch(() => setImmichUrl(null));
  }, []);

  const allDiaryPhotoIds = useMemo(() => [...new Set(entries.flatMap(e => e.photoDocIds ?? []))], [entries]);
  // Diary covers can seed a search too (a diary with no entries still has one).
  const coverPhotoIds = useMemo(
    () => [...new Set(tags.map(t => t.coverPhotoDocId).filter((x): x is string => !!x))],
    [tags],
  );
  const photosToMatch = useMemo(
    () => [...new Set([...allDiaryPhotoIds, ...coverPhotoIds])],
    [allDiaryPhotoIds, coverPhotoIds],
  );

  // Match every diary photo to its Immich original (cached server-side).
  useEffect(() => {
    if (!user) return;
    const todo = photosToMatch.filter(id => !requested.current.has(id));
    if (todo.length === 0) return;
    todo.forEach(id => requested.current.add(id));
    let cancelled = false;
    setMatchState(s => ({ ...s, busy: true, error: null }));
    readCloudPhotos(user.uid, todo)
      .then(matchCloudPhotos)
      .then(r => {
        if (cancelled) return;
        setLinks(prev => ({ ...prev, ...r.links }));
        setMatchState({ busy: false, error: null, verifier: r.verifier });
      })
      .catch(e => {
        todo.forEach(id => requested.current.delete(id));
        if (!cancelled) {
          setMatchState(s => ({ ...s, busy: false, error: e instanceof Error ? e.message : String(e) }));
        }
      });
    return () => {
      cancelled = true;
    };
  }, [user, photosToMatch]);

  const openAsset = (assetId: string, siblings?: string[]) => viewer.open(assetId, siblings);
  const linkedCount = allDiaryPhotoIds.filter(id => links[id]?.status === 'matched').length;

  useEffect(() => {
    if (!user) return;
    setLoading(true);
    setError(null);

    const unsubscribeEntries = onSnapshot(
      query(
        collection(botanisenseDb, 'users', user.uid, 'plantDiaryEntries'),
        orderBy('timestamp', 'desc'),
        // A plant's library search seeds from ALL its diary photos, so read
        // the whole diary (entries are small; ~180 on a heavy account).
        limit(1000),
      ),
      snapshot => {
        setEntries(snapshot.docs.map(item => ({ id: item.id, ...(item.data() as Omit<DiaryEntry, 'id'>) })));
        setLoading(false);
      },
      err => {
        setError(err.message);
        setLoading(false);
      },
    );

    const unsubscribeTags = onSnapshot(
      doc(botanisenseDb, 'users', user.uid, 'diaryTags', 'data'),
      snapshot => {
        const list = (snapshot.data()?.tags ?? []) as DiaryTag[];
        setTags(Array.isArray(list) ? list : []);
      },
      () => {
        // A missing tags doc is normal for a fresh account.
        setTags([]);
      },
    );

    return () => {
      unsubscribeEntries();
      unsubscribeTags();
    };
  }, [user]);

  const tagIndex = useMemo(() => {
    const map = new Map<string, DiaryTag>();
    for (const tag of tags) map.set(`${tag.type}:${tag.id}`, tag);
    return map;
  }, [tags]);

  const selectedTag = diaryId && diaryId !== 'all' ? (tags.find(t => t.id === diaryId) ?? null) : null;
  const visibleEntries =
    diaryId === 'all' ? entries : diaryId ? entries.filter(e => (e.tags ?? []).some(t => t.id === diaryId)) : [];
  const diaryPhotoCount = visibleEntries.reduce((n, e) => n + (e.photoDocIds?.length ?? 0), 0);
  const diaryInLibrary = visibleEntries.reduce(
    (n, e) => n + (e.photoDocIds ?? []).filter(pid => links[pid]?.status === 'matched').length,
    0,
  );
  // Tag object written into new entries: the official buildPlantDiaryEntryTag.
  const plant: PlantRef | null = useMemo(() => {
    if (!selectedTag || selectedTag.type !== 'plant') return null;
    return {
      id: selectedTag.id,
      label: selectedTag.nickname || selectedTag.name,
      tag: buildPlantEntryTag({
        id: selectedTag.id,
        type: 'plant',
        name: selectedTag.name,
        nickname: selectedTag.nickname,
        speciesName: selectedTag.speciesName,
      }),
    };
  }, [selectedTag]);

  const status = matchState.busy
    ? 'Finding diary photos in your library…'
    : allDiaryPhotoIds.length > 0
      ? `${linkedCount.toLocaleString()} of ${plural(allDiaryPhotoIds.length, 'diary photo')} found in your library`
      : '';

  return (
    <section className="mx-auto max-w-[1240px] px-3 py-5 sm:px-6">
      {user && (
        // No wrapping: the account menu opens leftwards from the right edge.
        <header className="mb-5 flex items-start justify-between gap-3 sm:items-center">
          <div className="min-w-0 flex-1">
            <nav aria-label="Breadcrumb" className="flex min-w-0 items-center gap-2 text-[20px] font-semibold text-fg">
              {diaryId ? (
                <>
                  <button type="button" className="shrink-0 p-0 font-semibold text-fg-2 hover:text-fg" onClick={() => goDiary(null)}>
                    Plant diary
                  </button>
                  <span className="text-fg-2" aria-hidden="true">/</span>
                  <span className="truncate">
                    {diaryId === 'all' ? 'All entries' : selectedTag ? selectedTag.nickname || selectedTag.name : '…'}
                  </span>
                </>
              ) : (
                <h2 className="m-0 text-[20px] font-semibold">Plant diary</h2>
              )}
            </nav>
            <p className="m-0 mt-0.5 text-[12px] text-fg-2" title={matchState.verifier ? `Matches confirmed with ${matchState.verifier}` : undefined}>
              {loading ? 'Loading…' : [plural(tags.length, 'diary', 'diaries'), plural(entries.length, 'entry', 'entries'), status].filter(Boolean).join(' · ')}
            </p>
          </div>
          <BotanisenseAccountMenu user={user} />
        </header>
      )}

      {!authReady ? null : !user ? (
        <BotanisenseConnect />
      ) : (
        <>
          {matchState.error && (
            <div role="alert" className="mb-4 rounded-lg border border-line2 px-3 py-2 text-[12.5px] text-fg-1">
              Could not match diary photos to your library: {matchState.error}
            </div>
          )}
          {error && (
            <div role="alert" className="mb-4 rounded-lg border border-score-red/60 bg-score-red/10 px-3 py-2 text-[12.5px] text-score-red">
              {error}
            </div>
          )}

          {!diaryId && !loading && <DiaryShelf tags={tags} entries={entries} links={links} />}
          {!diaryId && !loading && entries.length === 0 && tags.length === 0 && !error && (
            <p className="text-[13px] text-fg-1">
              No diaries yet. Start one in BotaniSense, or open a photo here and choose “Add to diary”.
            </p>
          )}

          {diaryId && diaryId !== 'all' && !selectedTag && !loading && (
            <p className="text-[13px] text-fg-1">This diary no longer exists.</p>
          )}

          {selectedTag && (
            <div className="mb-5 flex items-center gap-4">
              {tagCover(selectedTag) ? (
                <img
                  src={tagCover(selectedTag)!}
                  alt=""
                  className="h-20 w-20 shrink-0 rounded-xl object-cover sm:h-24 sm:w-24"
                  style={{ objectPosition: coverPosition(selectedTag.coverPhotoBox) }}
                />
              ) : (
                <div className="flex h-20 w-20 shrink-0 items-center justify-center rounded-xl bg-bg-2 text-3xl">{TAG_ICON[selectedTag.type]}</div>
              )}
              <div className="min-w-0">
                {selectedTag.speciesName && <div className="text-[14px] text-fg-1">{selectedTag.speciesName}</div>}
                <div className="mt-1 text-[12px] text-fg-2">
                  {[
                    plural(visibleEntries.length, 'entry', 'entries'),
                    diaryPhotoCount ? plural(diaryPhotoCount, 'photo') : '',
                    diaryInLibrary ? `${diaryInLibrary} in your library` : '',
                    selectedTag.status === 'gone' ? 'gone' : '',
                  ]
                    .filter(Boolean)
                    .join(' · ')}
                </div>
              </div>
            </div>
          )}

          {plant && (
            <div className="mb-1 flex gap-1 border-b border-line" role="tablist">
              {(
                [
                  ['entries', `Entries`],
                  ['library', 'More in your library'],
                ] as const
              ).map(([k, label]) => (
                <button
                  key={k}
                  type="button"
                  role="tab"
                  aria-selected={tab === k}
                  onClick={() => setTab(k)}
                  className={`-mb-px border-b-2 px-3 py-2 text-[13px] ${
                    tab === k ? 'border-accent text-fg' : 'border-transparent text-fg-2 hover:text-fg'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          )}

          {plant && tab === 'library' && user ? (
            <div className="pt-4">
              <PlantPanel
                key={plant.id}
                user={user}
                plant={plant}
                entries={entries}
                links={links}
                allDiaryPhotoIds={allDiaryPhotoIds}
                coverPhoto={
                  selectedTag?.coverPhotoDocId
                    ? { id: selectedTag.coverPhotoDocId, box: (selectedTag.coverPhotoBox as DiaryBox | undefined) ?? null }
                    : null
                }
                matching={matchState.busy}
                onOpen={openAsset}
              />
            </div>
          ) : (
            diaryId && (
              <>
                {!loading && visibleEntries.length === 0 && (selectedTag || diaryId === 'all') && (
                  <p className="py-4 text-[13px] text-fg-1">No entries yet.</p>
                )}
                <EntryList
                  entries={visibleEntries}
                  tagIndex={tagIndex}
                  currentId={selectedTag?.id ?? null}
                  links={links}
                  immichUrl={immichUrl}
                  onOpen={openAsset}
                />
              </>
            )
          )}
        </>
      )}
    </section>
  );
}
