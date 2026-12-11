import { useEffect, useMemo, useRef, useState } from 'react';
import { onAuthStateChanged, type User } from 'firebase/auth';
import {
  collection,
  doc,
  limit,
  onSnapshot,
  orderBy,
  query,
} from 'firebase/firestore';
import {
  botanisenseAuth,
  botanisenseDb,
  botanisenseImageUrl,
  BOTANISENSE_WEB_URL,
} from '../lib/botanisense';
import { getConfig } from '../api/endpoints';
import {
  findSamePlant,
  matchCloudPhotos,
  readCloudPhotos,
  type DiaryBox,
  type DiaryLink,
  type DiarySimilarResponse,
} from '../api/botanisenseLocal';
import { useApp } from '../state/AppContext';
import { usePersistedState } from '../hooks/usePersistedState';
import {
  addPhotosToPlantDiary,
  buildPlantEntryTag,
  importAssetToBotanisense,
  requestCloudAnalysis,
  type DiaryPhoto,
  type PlantEntryTag,
} from '../lib/botanisenseDiary';
import { BotanisenseConnect } from './BotanisenseConnect';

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

const TAG_ICON: Record<DiaryTag['type'], string> = { plant: '🌱', container: '🪴', location: '📍' };

/** #botanisense → null (shelf), #botanisense/all → 'all', #botanisense/<id> → id. */
function readDiaryRoute(): string | null {
  const h = window.location.hash.replace(/^#/, '');
  if (!h.startsWith('botanisense/')) return null;
  return decodeURIComponent(h.slice('botanisense/'.length)) || null;
}

function goDiary(id: string | null): void {
  window.location.hash = id ? `botanisense/${encodeURIComponent(id)}` : 'botanisense';
  window.scrollTo({ top: 0 });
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
    .filter(t =>
      !needle ||
      [t.name, t.nickname, t.speciesName].some(v => v?.toLowerCase().includes(needle)),
    )
    .sort((a, b) => {
      const la = toDate(a.lastEntryAt)?.getTime() ?? 0;
      const lb = toDate(b.lastEntryAt)?.getTime() ?? 0;
      return lb - la || (b.entryCount ?? 0) - (a.entryCount ?? 0) || a.name.localeCompare(b.name);
    });
  const labels: Record<DiaryTag['type'], string> = { plant: 'Plants', container: 'Containers', location: 'Locations' };

  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center gap-2">
        {(['plant', 'container', 'location'] as const).map(k => (
          <button
            key={k}
            type="button"
            onClick={() => setKind(k)}
            className={`rounded-full border px-3 py-[2px] text-[0.8rem] ${
              kind === k ? 'border-accent text-fg' : 'border-line2 text-fg-1'
            }`}
          >
            {TAG_ICON[k]} {labels[k]} ({counts[k]})
          </button>
        ))}
        <input
          type="search"
          value={q}
          onChange={e => setQ(e.target.value)}
          placeholder="Search diaries"
          className="ml-auto min-w-[10rem] rounded border border-line2 bg-bg px-2 py-[2px] text-[0.8rem] text-fg"
        />
        <a href="#botanisense/all" className="text-[0.8rem] text-accent underline">
          All entries ({entries.length})
        </a>
      </div>
      {list.length === 0 && <p className="text-[0.85rem] text-fg-1">No diaries here.</p>}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-6">
        {list.map(t => {
          const cover = tagCover(t);
          const last = toDate(t.lastEntryAt);
          const lib = inLibrary.get(t.id) ?? 0;
          return (
            <a
              key={t.id}
              href={`#botanisense/${encodeURIComponent(t.id)}`}
              className={`overflow-hidden rounded-lg border border-line2 bg-bg-1 no-underline hover:border-accent ${
                t.status === 'gone' ? 'opacity-60' : ''
              }`}
            >
              {cover ? (
                <img
                  src={cover}
                  alt=""
                  loading="lazy"
                  className="aspect-square w-full object-cover"
                  style={{ objectPosition: coverPosition(t.coverPhotoBox) }}
                />
              ) : (
                <div className="flex aspect-square w-full items-center justify-center text-3xl">
                  {TAG_ICON[t.type]}
                </div>
              )}
              <div className="p-2">
                <div className="truncate text-[0.85rem] font-medium text-fg">{t.nickname || t.name}</div>
                {t.speciesName && (
                  <div className="truncate text-[0.7rem] text-fg-2" title={t.speciesName}>
                    {t.speciesName}
                  </div>
                )}
                <div className="mt-1 text-[0.7rem] text-fg-1">
                  {t.entryCount ?? 0} entr{(t.entryCount ?? 0) === 1 ? 'y' : 'ies'}
                  {last ? ` · ${last.toLocaleDateString()}` : ''}
                  {lib > 0 ? ` · ${lib} in library` : ''}
                </div>
              </div>
            </a>
          );
        })}
      </div>
    </div>
  );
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

const isBool = (v: unknown): v is boolean => typeof v === 'boolean';

// S0 (cloud vector) matches at/above this show directly; calibrated on the
// user's diary (scripts/diary_s0_probe.py).
const S0_STRONG = 0.88;

/** The library copy of one diary photo: a small thumbnail under the cloud
 *  photo. Scanned assets open in the asset detail; the rest in Immich. */
function LocalOriginal({
  link,
  immichUrl,
  onOpen,
}: {
  link: DiaryLink | undefined;
  immichUrl: string | null;
  onOpen: (assetId: string) => void;
}) {
  if (!link) return null;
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
        className="mt-1 text-[0.65rem] leading-tight text-fg-2"
        title={`No original found in your Immich library.${near.length ? ` Closest: ${near.join(', ')}` : ''}`}
      >
        not in library
        {cloudFile && <div className="truncate">{cloudFile}</div>}
      </div>
    );
  }
  const assetId = link.asset_id;
  const fileName = link.candidates.find(c => c.asset_id === assetId)?.name ?? '';
  const copies = link.asset_ids.length;
  const how =
    link.method === 's0'
      ? `Confirmed by image match (${Math.round((link.score ?? 0) * 100)}%)`
      : 'Matched by capture time / filename';
  const label = fileName || `In library${copies > 1 ? ` · ${copies} copies` : ''}`;
  const title = `${how}${copies > 1 ? ` · ${copies} copies` : ''}${link.scanned ? '' : ' · not scanned here yet'}${
    cloudFile ? `\n${cloudFile}` : ''
  }`;
  const body = (
    <>
      {link.thumb_url && (
        <img src={link.thumb_url} alt="" loading="lazy" className="h-6 w-6 rounded object-cover" />
      )}
      <span className="truncate">{label}</span>
      {link.method !== 's0' && <span aria-hidden>?</span>}
    </>
  );
  const cls =
    'mt-1 flex w-full items-center gap-1 rounded border border-line2 px-1 py-[2px] text-left text-[0.65rem] text-fg-1 hover:border-accent';
  if (link.scanned) {
    return (
      <button type="button" className={cls} title={title} onClick={() => onOpen(assetId)}>
        {body}
      </button>
    );
  }
  return immichUrl ? (
    <a className={cls} title={`${title}\nOpens in Immich`} href={`${immichUrl}/photos/${assetId}`} target="_blank" rel="noreferrer">
      {body}
    </a>
  ) : (
    <div className={cls} title={title}>{body}</div>
  );
}

/** "More photos of this plant" from the library, seeded by the plant's
 *  diary photos (their plant box + whole photo). */
function PlantPanel({
  user,
  plant,
  entries,
  links,
  allDiaryPhotoIds,
  coverPhoto,
  matching,
  onOpen,
  onClose,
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
  onOpen: (assetId: string) => void;
  onClose: () => void;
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
  const isStrong = (n: { similarity: number; space: string }) =>
    n.similarity >= (n.space === 's0' ? S0_STRONG : 0.85);
  const strong = (result?.neighbors ?? []).filter(isStrong);
  const more = (result?.neighbors ?? []).filter(n => !isStrong(n));
  const [showMore, setShowMore] = useState(false);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [cloudAnalysis, setCloudAnalysis] = usePersistedState('botanisense.diaryCloudAnalysis', false, isBool);
  const [adding, setAdding] = useState<string | null>(null);
  const [addResult, setAddResult] = useState<{ ok: boolean; text: string } | null>(null);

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
        const parts = [`${photos.length} photo${photos.length === 1 ? '' : 's'} added`];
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
    <section className="mb-4 rounded-lg border border-accent/60 bg-bg-1 p-3 sm:p-4">
      <header className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="m-0 text-[0.95rem] font-semibold text-fg">🌱 {plant.label}</h3>
          <p className="m-0 text-[0.75rem] text-fg-2">
            Searching from {usable.length} of {seeds.size} diary photo{seeds.size === 1 ? '' : 's'}
            {usable.length > scannedSeeds ? ` (${usable.length - scannedSeeds} by their BotaniSense image vector)` : ''}
            {' '}· probably the same plant in your other photos:
          </p>
        </div>
        <button type="button" className="text-[0.8rem] text-fg-1 underline" onClick={onClose}>
          Close
        </button>
      </header>
      {!seedKey && matching && (
        <p className="m-0 text-[0.8rem] text-fg-1">Matching this diary's photos to your library…</p>
      )}
      {!seedKey && !matching && (
        <p className="m-0 text-[0.8rem] text-fg-1">
          {seeds.size === 0
            ? 'This diary has no photos yet, so there is nothing to search from.'
            : "None of this diary's photos could be used: they are neither in the scanned part of your library nor carry a BotaniSense image vector."}
        </p>
      )}
      {busy && <p className="m-0 text-[0.8rem] text-fg-1">Searching your library…</p>}
      {err && <p role="alert" className="m-0 text-[0.8rem] text-red-300">{err}</p>}
      {result && !busy && (
        <>
          {result.neighbors.length === 0 && (
            <p className="m-0 text-[0.8rem] text-fg-1">No similar photos found.</p>
          )}
          <div className="grid grid-cols-4 gap-2 sm:grid-cols-6 lg:grid-cols-8">
            {(showMore ? [...strong, ...more] : strong).map(n => (
              <div
                key={n.asset_id}
                className={`group relative overflow-hidden rounded border ${
                  selected.has(n.asset_id) ? 'border-accent ring-2 ring-accent' : 'border-line2 hover:border-accent'
                }`}
              >
                <button
                  type="button"
                  onClick={() => onOpen(n.asset_id)}
                  className="block w-full p-0"
                  title={[n.original_file_name, n.common_name || n.species, n.captured_at?.slice(0, 10)]
                    .filter(Boolean)
                    .join(' · ')}
                >
                  <img src={n.thumb_url} alt="" loading="lazy" className="aspect-square w-full object-cover" />
                </button>
                <label
                  className="absolute top-0 left-0 cursor-pointer rounded-br bg-black/60 px-1 py-[1px]"
                  title="Select to add to the diary"
                >
                  <input
                    type="checkbox"
                    checked={selected.has(n.asset_id)}
                    onChange={() => toggle(n.asset_id)}
                    aria-label={`Select ${n.original_file_name ?? n.asset_id}`}
                  />
                </label>
                <span
                  className="pointer-events-none absolute right-0 bottom-0 rounded-tl bg-black/70 px-1 text-[0.6rem] text-white"
                  title={n.space === 's0' ? 'Matched with the BotaniSense image vector (whole photo)' : undefined}
                >
                  {n.space === 's0' ? '≈' : ''}
                  {Math.round(n.similarity * 100)}%
                </span>
              </div>
            ))}
          </div>
          {more.length > 0 && (
            <button
              type="button"
              className="mt-2 text-[0.75rem] text-accent underline"
              onClick={() => setShowMore(v => !v)}
            >
              {showMore ? 'Show fewer' : `Show ${more.length} weaker matches`}
            </button>
          )}
          {result.neighbors.length > 0 && (
            <div className="mt-3 flex flex-wrap items-center gap-3 border-t border-line2 pt-3 text-[0.8rem]">
              <button
                type="button"
                disabled={selected.size === 0 || adding !== null}
                onClick={addToDiary}
                className="rounded border border-accent px-3 py-1 text-fg disabled:opacity-40"
              >
                {adding ?? `Add ${selected.size || ''} to ${plant.label}'s diary`.replace('  ', ' ')}
              </button>
              <label className="flex items-center gap-1 text-fg-1" title="Off: the photos keep this library's identification and BotaniSense does not analyze them. On: BotaniSense also analyzes them in the cloud.">
                <input
                  type="checkbox"
                  checked={cloudAnalysis}
                  onChange={e => setCloudAnalysis(e.target.checked)}
                  disabled={adding !== null}
                />
                Also analyze in BotaniSense cloud
              </label>
              <span className="text-[0.7rem] text-fg-2">Photos from the same day go into one entry.</span>
            </div>
          )}
          {addResult && (
            <p role="status" className={`mt-2 mb-0 text-[0.8rem] ${addResult.ok ? 'text-fg-1' : 'text-red-300'}`}>
              {addResult.text}
            </p>
          )}
        </>
      )}
    </section>
  );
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

function formatDate(date: Date | null): string {
  if (!date) return 'No date';
  return new Intl.DateTimeFormat(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  }).format(date);
}

function tagLabel(tag: DiaryTag): string {
  if (tag.type === 'plant') return tag.instanceName || tag.plantName || tag.name;
  return tag.name;
}

export function BotanisensePage() {
  const [user, setUser] = useState<User | null>(botanisenseAuth.currentUser);
  const [entries, setEntries] = useState<DiaryEntry[]>([]);
  const [tags, setTags] = useState<DiaryTag[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { dispatch } = useApp();
  const [links, setLinks] = useState<Record<string, DiaryLink>>({});
  const [matchState, setMatchState] = useState<{ busy: boolean; error: string | null; verifier: string | null }>({
    busy: false,
    error: null,
    verifier: null,
  });
  const [diaryId, setDiaryId] = useState<string | null>(readDiaryRoute);
  const [showSimilar, setShowSimilar] = useState(true);
  const [immichUrl, setImmichUrl] = useState<string | null>(null);
  // Photo ids already sent to /match this session (the server caches; this
  // only avoids re-reading Firestore on every snapshot).
  const requested = useRef(new Set<string>());

  useEffect(() => {
    return onAuthStateChanged(botanisenseAuth, next => {
      setUser(next);
      if (!next) {
        setEntries([]);
        setTags([]);
        setError(null);
        setLinks({});
        requested.current = new Set();
      }
    });
  }, []);

  useEffect(() => {
    const onHash = () => {
      setDiaryId(readDiaryRoute());
      setShowSimilar(true);
    };
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  useEffect(() => {
    getConfig()
      .then(c => setImmichUrl(c.immich_public_url ? c.immich_public_url.replace(/\/$/, '') : null))
      .catch(() => setImmichUrl(null));
  }, []);

  const allDiaryPhotoIds = useMemo(
    () => [...new Set(entries.flatMap(e => e.photoDocIds ?? []))],
    [entries],
  );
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

  const openAsset = (assetId: string) => dispatch({ type: 'OPEN_MODAL', assetId });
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
        setEntries(
          snapshot.docs.map(item => ({ id: item.id, ...(item.data() as Omit<DiaryEntry, 'id'>) })),
        );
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

  const selectedTag =
    diaryId && diaryId !== 'all' ? (tags.find(t => t.id === diaryId) ?? null) : null;
  const visibleEntries =
    diaryId === 'all'
      ? entries
      : diaryId
        ? entries.filter(e => (e.tags ?? []).some(t => t.id === diaryId))
        : [];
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

  return (
    <section className="mx-auto max-w-[1100px] px-3 py-4 sm:px-6">
      <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2 className="m-0 text-lg font-semibold text-fg">BotaniSense diary</h2>
          <p className="mt-1 mb-0 text-[0.8rem] text-fg-1">
            Live from your BotaniSense account. Edits made in the app appear here
            automatically.
          </p>
        </div>
        <a
          className="text-[0.8rem] text-accent underline"
          href={`${BOTANISENSE_WEB_URL}/tabs`}
          target="_blank"
          rel="noreferrer"
        >
          Open in BotaniSense
        </a>
      </div>

      <BotanisenseConnect />

      {!user ? (
        <div className="mt-4 rounded-lg border border-line2 bg-bg-1 p-4 text-[0.85rem] text-fg-1">
          Connect your account above to see your plant diary here.
        </div>
      ) : (
        <div className="mt-4">
          <div className="mb-2 flex items-center justify-between text-[0.75rem] uppercase tracking-wider text-fg-2">
            <span>{loading ? 'Loading…' : `${tags.length} diaries · ${entries.length} entries`}</span>
            <span
              title={
                matchState.verifier
                  ? `Matches confirmed with ${matchState.verifier}`
                  : 'Matched by capture time and filename'
              }
            >
              {matchState.busy
                ? 'Finding originals in your library…'
                : allDiaryPhotoIds.length > 0
                  ? `${linkedCount}/${allDiaryPhotoIds.length} photos in your library`
                  : 'Live'}
            </span>
          </div>

          {matchState.error && (
            <div role="alert" className="mb-3 rounded border border-line2 px-3 py-2 text-[0.8rem] text-fg-1">
              Could not match diary photos to your library: {matchState.error}
            </div>
          )}

          {diaryId && (
            <div className="mb-3 flex flex-wrap items-center gap-3">
              <button type="button" className="text-[0.8rem] text-accent underline" onClick={() => goDiary(null)}>
                ← All diaries
              </button>
              {diaryId === 'all' && <span className="text-[0.85rem] font-medium text-fg">All entries</span>}
            </div>
          )}

          {selectedTag && (
            <div className="mb-4 flex items-start gap-3">
              {tagCover(selectedTag) && (
                <img
                  src={tagCover(selectedTag)!}
                  alt=""
                  className="h-20 w-20 shrink-0 rounded-lg object-cover"
                  style={{ objectPosition: coverPosition(selectedTag.coverPhotoBox) }}
                />
              )}
              <div className="min-w-0">
                <h3 className="m-0 text-[1.05rem] font-semibold text-fg">
                  {TAG_ICON[selectedTag.type]} {selectedTag.nickname || selectedTag.name}
                </h3>
                {selectedTag.speciesName && (
                  <div className="text-[0.8rem] text-fg-1">{selectedTag.speciesName}</div>
                )}
                <div className="text-[0.75rem] text-fg-2">
                  {visibleEntries.length} entr{visibleEntries.length === 1 ? 'y' : 'ies'}
                  {selectedTag.status === 'gone' ? ' · gone' : ''}
                </div>
                {plant && !showSimilar && (
                  <button
                    type="button"
                    className="mt-1 text-[0.75rem] text-accent underline"
                    onClick={() => setShowSimilar(true)}
                  >
                    Find more photos of this plant in your library
                  </button>
                )}
              </div>
            </div>
          )}

          {diaryId && diaryId !== 'all' && !selectedTag && !loading && (
            <p className="text-[0.85rem] text-fg-1">This diary no longer exists.</p>
          )}

          {plant && showSimilar && user && (
            <PlantPanel
              key={plant.id}
              user={user}
              plant={plant}
              entries={entries}
              links={links}
              allDiaryPhotoIds={allDiaryPhotoIds}
              coverPhoto={
                selectedTag?.coverPhotoDocId
                  ? {
                      id: selectedTag.coverPhotoDocId,
                      box: (selectedTag.coverPhotoBox as DiaryBox | undefined) ?? null,
                    }
                  : null
              }
              matching={matchState.busy}
              onOpen={openAsset}
              onClose={() => setShowSimilar(false)}
            />
          )}

          {!diaryId && !loading && <DiaryShelf tags={tags} entries={entries} links={links} />}

          {error && (
            <div
              role="alert"
              className="mb-3 rounded border border-[#a44] bg-[#3a1414] px-3 py-2 text-[0.8rem] text-red-200"
            >
              {error}
            </div>
          )}

          {!loading && entries.length === 0 && !error && (
            <div className="rounded-lg border border-line2 bg-bg-1 p-4 text-[0.85rem] text-fg-1">
              No diary entries yet. Add one in BotaniSense, or send photos from the
              Browse tab.
            </div>
          )}

          <div className="grid gap-3">
            {visibleEntries.map(entry => {
              const date = toDate(entry.timestamp);
              const entryTags = (entry.tags ?? []).map(tag => {
                const resolved = tagIndex.get(`${tag.type}:${tag.id}`) ?? tag;
                return resolved;
              });
              const photos = entry.photoDownloadURLs ?? [];
              // addDiaryEntry builds both arrays from the same loop, so they
              // line up — unless a photo doc lacked a URL; then don't guess.
              const ids = entry.photoDocIds ?? [];
              const aligned = ids.length === photos.length;
              return (
                <article
                  key={entry.id}
                  className="rounded-lg border border-line2 bg-bg-1 p-3 sm:p-4"
                >
                  <header className="flex flex-wrap items-center gap-2">
                    <time className="text-[0.8rem] font-medium text-fg">
                      {formatDate(date)}
                    </time>
                    {entryTags.map(tag => (
                      <button
                        type="button"
                        key={`${tag.type}:${tag.id}`}
                        className={`rounded-full border px-2 py-[1px] text-[0.7rem] text-fg-1 hover:border-accent ${
                          diaryId === tag.id ? 'border-accent' : 'border-line2'
                        }`}
                        title={`${tag.plantName || tag.name} — open this diary`}
                        onClick={() => goDiary(tag.id)}
                      >
                        {TAG_ICON[tag.type] ?? ''} {tagLabel(tag)}
                      </button>
                    ))}
                  </header>

                  {entry.notes && (
                    <p className="mt-2 mb-0 whitespace-pre-wrap text-[0.85rem] leading-relaxed text-fg-1">
                      {entry.notes}
                    </p>
                  )}

                  {photos.length > 0 && (
                    <div className="mt-3 grid grid-cols-3 gap-2 sm:grid-cols-4">
                      {photos.map((path, index) => (
                        <div key={`${entry.id}:${index}`}>
                          <img
                            src={botanisenseImageUrl(path)}
                            alt=""
                            loading="lazy"
                            className="aspect-square w-full rounded object-cover"
                          />
                          {aligned && (
                            <LocalOriginal
                              link={links[ids[index] ?? '']}
                              immichUrl={immichUrl}
                              onOpen={openAsset}
                            />
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </article>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
}
