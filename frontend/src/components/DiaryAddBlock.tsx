// BotaniSense actions for library photos. Lazily loaded only in
// BotaniSense-enabled builds, so the default bundle carries no firebase.
//
//   default export  BotanisenseAssetActions — one line in the photo viewer:
//                   which diaries hold the photo + "Add to diary".
//   DiaryPickerDialog — the one place photos are uploaded / added to plant
//                   diaries, shared by the viewer and the Browse selection bar.
//
// Signed out, both degrade to a quiet pointer to the Diary page, where the
// account is connected.
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { User } from 'firebase/auth';
import { onAuthStateChanged } from 'firebase/auth';
import { doc, getDoc } from 'firebase/firestore';
import type { AssetDetail } from '../api/types';
import { getAsset } from '../api/endpoints';
import { cloudPhotosForAsset } from '../api/botanisenseLocal';
import { botanisenseAuth, botanisenseDb, botanisenseImageUrl } from '../lib/botanisense';
import {
  addPhotosToPlantDiary,
  buildPlantEntryTag,
  createPlantDiary,
  entriesOfDiary,
  entriesWithPhotos,
  importAssetToBotanisense,
  requestCloudAnalysis,
  type DiaryPhoto,
  type PlantDiaryTag,
} from '../lib/botanisenseDiary';
import { usePersistedState } from '../hooks/usePersistedState';
import { useApp } from '../state/AppContext';
import { navigate } from '../hooks/useRoute';
import { useToasts } from './ToastProvider';

interface ShelfTag extends PlantDiaryTag {
  lastEntryAt?: { toMillis?: () => number };
  coverPhotoUrl?: string;
  coverPhotoBox?: number[];
  status?: string;
}

const isBool = (v: unknown): v is boolean => typeof v === 'boolean';
const NEW = '__new__';

/** The main plant in the photo: the largest box with a species, else the
 *  whole-photo top-1. Box in diary format [y0, x0, y1, x1] 0..1000. */
export function mainPlant(detail: AssetDetail): { species: string; common: string; box: number[] | null } | null {
  const rows = detail.plant_attribution?.rows ?? [];
  let best: { species: string; common: string; box: number[]; area: number } | null = null;
  for (const r of rows) {
    if (r.detection_id == null || !r.species) continue;
    const d = detail.detections?.find(x => x.id === r.detection_id);
    if (!d) continue;
    const area = d.w * d.h;
    if (!best || area > best.area) {
      best = {
        species: r.species,
        common: r.common_name ?? '',
        box: [Math.round(d.y * 1000), Math.round(d.x * 1000), Math.round((d.y + d.h) * 1000), Math.round((d.x + d.w) * 1000)],
        area,
      };
    }
  }
  if (best) return best;
  const top = detail.top_predictions?.[0];
  return top?.species ? { species: top.species, common: top.common_name ?? '', box: null } : null;
}

function genusOf(name: string | undefined): string {
  const m = (name ?? '').match(/\(([^)]+)\)/); // official speciesName: "中文 (Latin name)"
  const latin = (m?.[1] ?? name ?? '').trim();
  return latin.split(/\s+/)[0]?.toLowerCase() ?? '';
}

function errText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

function coverPosition(box: number[] | undefined): string | undefined {
  if (!box || box.length !== 4) return undefined;
  const [y0, x0, y1, x1] = box.map(Number) as [number, number, number, number];
  return `${((x0 + x1) / 20).toFixed(1)}% ${((y0 + y1) / 20).toFixed(1)}%`;
}

/** The signed-in BotaniSense user: undefined while Firebase restores the session. */
export function useBotanisenseUser(): User | null | undefined {
  const [user, setUser] = useState<User | null | undefined>(undefined);
  useEffect(() => {
    let alive = true;
    botanisenseAuth.authStateReady().then(() => alive && setUser(botanisenseAuth.currentUser));
    const off = onAuthStateChanged(botanisenseAuth, u => alive && setUser(u));
    return () => {
      alive = false;
      off();
    };
  }, []);
  return user;
}

async function readPlantDiaries(uid: string): Promise<ShelfTag[]> {
  const snap = await getDoc(doc(botanisenseDb, 'users', uid, 'diaryTags', 'data'));
  return ((snap.data()?.tags ?? []) as ShelfTag[]).filter(t => t.type === 'plant');
}

export function LeafIcon({ size = 14 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z" />
      <path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12" />
    </svg>
  );
}

// ---------------------------------------------------------------------------
// Viewer strip

export default function BotanisenseAssetActions({ assetId, detail }: { assetId: string; detail: AssetDetail }) {
  const user = useBotanisenseUser();
  const { dispatch } = useApp();
  const [state, setState] = useState<{ uploaded: boolean; diaries: ShelfTag[] } | null>(null);
  const [pickerOpen, setPickerOpen] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [cloudAnalysis] = usePersistedState('botanisense.diaryCloudAnalysis', false, isBool);
  const push = useToasts();

  const load = useCallback(async (u: User) => {
    const [{ cloud_photo_ids }, tags] = await Promise.all([cloudPhotosForAsset(assetId), readPlantDiaries(u.uid)]);
    const entries = cloud_photo_ids.length ? await entriesWithPhotos(u.uid, cloud_photo_ids) : [];
    const ids = new Set(entries.flatMap(e => e.tagIds));
    setState({ uploaded: cloud_photo_ids.length > 0, diaries: tags.filter(t => ids.has(t.id)) });
  }, [assetId]);

  useEffect(() => {
    setState(null);
    if (user) load(user).catch(() => setState({ uploaded: false, diaries: [] }));
  }, [user, load]);

  // Leaving the viewer for the Diary page.
  const toDiary = (id?: string) => {
    dispatch({ type: 'CLOSE_MODAL' });
    if (id) window.location.hash = `botanisense/${encodeURIComponent(id)}`;
    else navigate('botanisense');
  };

  // Plain upload, no diary: same as the picker's "Upload only". A photo
  // picked on its own is uploaded even with a person in it.
  const upload = async (u: User) => {
    if (uploading) return;
    setUploading(true);
    try {
      const r = await importAssetToBotanisense(u, assetId, { allowPeople: true });
      if (r.kind !== 'skipped-person' && cloudAnalysis) await requestCloudAnalysis(u, r.photoId).catch(() => undefined);
      push({ kind: 'success', message: `Uploaded to BotaniSense${cloudAnalysis ? ' · sent for cloud analysis' : ''}.` }, 3500);
      await load(u).catch(() => undefined);
    } catch (e) {
      push({ kind: 'error', message: `Upload failed: ${errText(e)}` }, 5000);
    } finally {
      setUploading(false);
    }
  };

  if (user === undefined) return <div className="h-8" aria-hidden="true" />;
  if (!user) {
    return (
      <button
        type="button"
        onClick={() => toDiary()}
        className="flex items-center gap-1.5 p-0 text-left text-[12px] text-fg-2 hover:text-fg"
        title="Connect your BotaniSense account on the Diary page"
      >
        <LeafIcon size={13} />
        <span>
          Keep this plant in a diary — <span className="underline">connect BotaniSense</span>
        </span>
      </button>
    );
  }

  return (
    <div className="flex flex-wrap items-center gap-2">
      <button
        type="button"
        onClick={() => setPickerOpen(true)}
        className="flex h-8 items-center gap-1.5 rounded-full bg-accent-dark px-3.5 text-[12.5px] font-medium text-white hover:bg-accent-hover"
      >
        <LeafIcon />
        {state?.diaries.length ? 'Add to another diary' : 'Add to diary'}
      </button>
      {state === null ? (
        <span className="text-[12px] text-fg-2">…</span>
      ) : state.diaries.length > 0 ? (
        state.diaries.map(t => (
          <button
            key={t.id}
            type="button"
            onClick={() => toDiary(t.id)}
            className="flex h-8 max-w-[14rem] items-center gap-1.5 rounded-full border border-line2 py-0 pr-3 pl-1 text-[12px] text-fg hover:border-accent"
            title={`In “${t.nickname || t.name}” — open the diary`}
          >
            {t.coverPhotoUrl ? (
              <img
                src={botanisenseImageUrl(t.coverPhotoUrl)}
                alt=""
                className="h-6 w-6 rounded-full object-cover"
                style={{ objectPosition: coverPosition(t.coverPhotoBox) }}
              />
            ) : (
              <span className="flex h-6 w-6 items-center justify-center text-accent"><LeafIcon size={12} /></span>
            )}
            <span className="truncate">{t.nickname || t.name}</span>
          </button>
        ))
      ) : (
        state.uploaded ? (
          <span className="text-[12px] text-fg-2">Uploaded · in no diary yet</span>
        ) : (
          <button
            type="button"
            disabled={uploading}
            onClick={() => upload(user)}
            className="flex h-8 items-center gap-1.5 rounded-full border border-line2 px-3.5 text-[12.5px] text-fg-1 hover:border-accent hover:text-fg disabled:opacity-50"
            title={
              detail.has_person
                ? 'Upload to BotaniSense without adding to a diary. This photo has a person in it.'
                : 'Upload to BotaniSense without adding to a diary'
            }
          >
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
              <polyline points="17 8 12 3 7 8" />
              <line x1="12" y1="3" x2="12" y2="15" />
            </svg>
            {uploading ? 'Uploading…' : 'Upload'}
          </button>
        )
      )}
      <DiaryPickerDialog
        open={pickerOpen}
        assetIds={[assetId]}
        detail={detail}
        onClose={() => setPickerOpen(false)}
        onDone={() => {
          load(user).catch(() => undefined);
        }}
      />
    </div>
  );
}

// ---------------------------------------------------------------------------
// Picker dialog

export interface DiaryPickerProps {
  open: boolean;
  assetIds: string[];
  /** Single photo: its detail (names and ranks the diaries). */
  detail?: AssetDetail;
  onClose: () => void;
  /** After a successful upload / diary write, with a one-line summary. */
  onDone?: (summary: string) => void;
}

export function DiaryPickerDialog({ open, assetIds, detail, onClose, onDone }: DiaryPickerProps) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const d = ref.current;
    if (!d) return;
    if (open && !d.open) d.showModal();
    if (!open && d.open) d.close();
  }, [open]);
  return (
    <dialog
      ref={ref}
      aria-label="Add to plant diary"
      onClose={e => {
        if (e.target === e.currentTarget) onClose();
      }}
      onClick={e => {
        if (e.target === ref.current) onClose();
      }}
      className="w-[min(34rem,94vw)] max-w-none rounded-xl border border-line2 bg-bg-1 p-0 text-fg shadow-2xl backdrop:bg-black/60"
    >
      {open && <DiaryPicker assetIds={assetIds} detail={detail} onClose={onClose} onDone={onDone} />}
    </dialog>
  );
}

function DiaryPicker({ assetIds, detail, onClose, onDone }: Omit<DiaryPickerProps, 'open'>) {
  const user = useBotanisenseUser();
  const { dispatch } = useApp();
  const many = assetIds.length > 1;
  const n = assetIds.length;
  const [tags, setTags] = useState<ShelfTag[] | null>(null);
  const [targets, setTargets] = useState<Set<string>>(new Set());
  const [q, setQ] = useState('');
  const [mode, setMode] = useState<'merge' | 'new'>('merge');
  const [notes, setNotes] = useState('');
  // The photo that names / ranks: the detail's, or the first selected one.
  const [lead, setLead] = useState<AssetDetail | null>(detail ?? null);
  const plant = useMemo(() => (lead ? mainPlant(lead) : null), [lead]);
  const [newName, setNewName] = useState('');
  const [cloudAnalysis, setCloudAnalysis] = usePersistedState('botanisense.diaryCloudAnalysis', false, isBool);
  const [busy, setBusy] = useState<string | null>(null);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const firstId = assetIds[0];

  useEffect(() => {
    if (detail) setLead(detail);
    else if (firstId) getAsset(firstId).then(setLead).catch(() => setLead(null));
  }, [detail, firstId]);

  useEffect(() => {
    setNewName(plant?.common || plant?.species || '');
  }, [plant]);

  useEffect(() => {
    if (!user) return;
    readPlantDiaries(user.uid).then(setTags).catch(e => setMsg({ ok: false, text: errText(e) }));
  }, [user]);

  const byId = useMemo(() => new Map((tags ?? []).map(t => [t.id, t])), [tags]);

  // Same genus first, then most recently written; picked ones stay visible.
  const ranked = useMemo(() => {
    const g = genusOf(plant?.species);
    const needle = q.trim().toLowerCase();
    const all = (tags ?? [])
      .filter(t => t.status !== 'gone')
      .map(t => ({ t, same: !!g && genusOf(t.speciesName) === g, last: t.lastEntryAt?.toMillis?.() ?? 0 }))
      .sort((a, b) => Number(b.same) - Number(a.same) || b.last - a.last);
    const shown = all
      .filter(({ t }) => !needle || [t.name, t.nickname, t.speciesName].some(v => v?.toLowerCase().includes(needle)))
      .slice(0, needle ? 60 : 30);
    const extra = all.filter(x => targets.has(x.t.id) && !shown.includes(x));
    return [...extra, ...shown];
  }, [tags, q, plant, targets]);

  if (user === undefined) return <div className="p-6 text-[13px] text-fg-2">…</div>;

  const header = (
    <header className="flex items-start justify-between gap-3 border-b border-line px-5 pt-4 pb-3">
      <div className="min-w-0">
        <h2 className="m-0 text-[16px] font-semibold text-fg">Add to plant diary</h2>
        <p className="m-0 mt-0.5 truncate text-[12px] text-fg-2">
          {many ? `${n} photos` : plant ? plant.common || plant.species : '1 photo'} · uploads to your BotaniSense account
        </p>
      </div>
      <button type="button" onClick={onClose} aria-label="Close" className="px-1 text-[20px] leading-none text-fg-2 hover:text-fg">
        ×
      </button>
    </header>
  );

  if (!user) {
    return (
      <div>
        {header}
        <div className="px-5 py-5 text-[13px] text-fg-1">
          <p className="m-0">Connect your BotaniSense account to upload photos and keep plant diaries.</p>
          <button
            type="button"
            className="mt-4 rounded-md bg-accent-dark px-3.5 py-1.5 text-[13px] font-medium text-white hover:bg-accent-hover"
            onClick={() => {
              onClose();
              dispatch({ type: 'CLOSE_MODAL' });
              navigate('botanisense');
            }}
          >
            Connect on the Diary page
          </button>
        </div>
      </div>
    );
  }

  const toggle = (id: string) =>
    setTargets(prev => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });

  /** Upload every photo; returns the uploaded ones (with their plant box). */
  const uploadAll = async () => {
    const photos: DiaryPhoto[] = [];
    let people = 0;
    let failed = 0;
    let deduped = 0;
    let firstError = '';
    for (const [i, aid] of assetIds.entries()) {
      setBusy(many ? `Uploading ${i + 1}/${n}…` : 'Uploading…');
      try {
        // A photo picked on its own is uploaded even with a person in it;
        // in a batch, people photos are skipped.
        const r = await importAssetToBotanisense(user, aid, { allowPeople: !many });
        if (r.kind === 'skipped-person') {
          people += 1;
          continue;
        }
        if (r.deduped) deduped += 1;
        if (cloudAnalysis) await requestCloudAnalysis(user, r.photoId).catch(() => undefined);
        const d = aid === lead?.asset_id ? lead : await getAsset(aid).catch(() => null);
        photos.push({
          photoId: r.photoId,
          imagePath: r.imagePath,
          capturedAt: r.capturedAt,
          box: d ? (mainPlant(d)?.box ?? null) : null,
        });
      } catch (e) {
        failed += 1;
        if (!firstError) firstError = errText(e);
      }
    }
    return { photos, people, failed, deduped, firstError };
  };

  const tail = (u: { people: number; failed: number; deduped: number; firstError: string }) =>
    [
      cloudAnalysis ? 'sent for cloud analysis' : '',
      u.deduped ? `${u.deduped} already uploaded` : '',
      u.people ? `${u.people} with people skipped` : '',
      u.failed ? `${u.failed} failed (${u.firstError})` : '',
    ].filter(Boolean);

  const finish = (ok: boolean, text: string) => {
    setMsg({ ok, text });
    if (ok) {
      onDone?.(text);
      onClose();
    }
  };

  const uploadOnly = async () => {
    if (busy) return;
    setMsg(null);
    try {
      const u = await uploadAll();
      finish(u.failed === 0, [`${u.photos.length} photo${u.photos.length === 1 ? '' : 's'} uploaded to BotaniSense`, ...tail(u)].join(' · '));
    } catch (e) {
      setMsg({ ok: false, text: errText(e) });
    } finally {
      setBusy(null);
    }
  };

  const addToDiaries = async () => {
    if (targets.size === 0 || busy) return;
    setMsg(null);
    try {
      const u = await uploadAll();
      if (u.photos.length === 0) {
        finish(false, ['Nothing uploaded', ...tail(u)].join(' · '));
        return;
      }
      setBusy('Writing diary…');
      const written: string[] = [];
      for (const id of targets) {
        if (id === NEW) {
          if (!plant?.species) throw new Error('No species to start a diary from.');
          const cover = u.photos[0]!;
          const diary = await createPlantDiary(user.uid, {
            name: newName,
            speciesName: plant.common ? `${plant.common} (${plant.species})` : plant.species,
            cover: { photoId: cover.photoId, imagePath: cover.imagePath, box: cover.box ?? null },
          });
          // A new plant's first entry is its `added` event, holding all photos.
          await addPhotosToPlantDiary(user.uid, buildPlantEntryTag(diary), u.photos, [], { mode: 'new', kind: 'added', notes });
          written.push(`new diary “${diary.nickname || diary.name}”`);
        } else {
          const diary = byId.get(id)!;
          const existing = mode === 'merge' ? await entriesOfDiary(user.uid, diary.id) : [];
          const r = await addPhotosToPlantDiary(user.uid, buildPlantEntryTag(diary), u.photos, existing, { mode, notes });
          const parts = [r.created ? `${r.created} new` : '', r.appended ? `${r.appended} merged` : ''].filter(Boolean);
          written.push(`“${diary.nickname || diary.name}” (${parts.join(', ')})`);
        }
      }
      finish(u.failed === 0, [`${u.photos.length} photo${u.photos.length === 1 ? '' : 's'} added to ${written.join(', ')}`, ...tail(u)].join(' · '));
    } catch (e) {
      setMsg({ ok: false, text: errText(e) });
    } finally {
      setBusy(null);
    }
  };

  const existingPicked = [...targets].some(t => t !== NEW);
  const rowCls = (on: boolean) =>
    `flex w-full items-center gap-3 rounded-lg border px-2.5 py-2 text-left ${
      on ? 'border-accent bg-accent/10' : 'border-transparent hover:bg-bg-2'
    }`;

  return (
    <div className="flex max-h-[min(44rem,88dvh)] flex-col">
      {header}
      <div className="px-5 pt-3">
        <input
          type="search"
          value={q}
          onChange={e => setQ(e.target.value)}
          placeholder="Search your plant diaries"
          className="w-full rounded-md border border-line2 bg-bg px-2.5 py-1.5 text-[13px] text-fg"
        />
      </div>

      <div className="min-h-[8rem] flex-1 overflow-y-auto px-3 py-2">
        {plant?.species && (!q || targets.has(NEW)) && (
          <div className={rowCls(targets.has(NEW))}>
            <button type="button" className="flex min-w-0 flex-1 items-center gap-3 p-0 text-left" onClick={() => toggle(NEW)} aria-pressed={targets.has(NEW)}>
              <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-md border border-dashed border-line2 text-[18px] text-accent">＋</span>
              <span className="min-w-0">
                <span className="block text-[13px] font-medium text-fg">New plant diary</span>
                <span className="block truncate text-[11.5px] italic text-fg-2">{plant.species}</span>
              </span>
            </button>
            {targets.has(NEW) && (
              <input
                value={newName}
                onChange={e => setNewName(e.target.value)}
                className="w-40 rounded border border-line2 bg-bg px-2 py-1 text-[12.5px] text-fg"
                aria-label="New diary name"
              />
            )}
          </div>
        )}
        {tags === null && <p className="px-2 text-[12.5px] text-fg-2">Loading your diaries…</p>}
        {tags !== null && ranked.length === 0 && (
          <p className="px-2 text-[12.5px] text-fg-2">{q ? 'No diary matches.' : 'No plant diaries yet.'}</p>
        )}
        {ranked.map(({ t, same }) => {
          const on = targets.has(t.id);
          return (
            <button key={t.id} type="button" className={rowCls(on)} onClick={() => toggle(t.id)} aria-pressed={on}>
              {t.coverPhotoUrl ? (
                <img
                  src={botanisenseImageUrl(t.coverPhotoUrl)}
                  alt=""
                  loading="lazy"
                  className="h-10 w-10 shrink-0 rounded-md object-cover"
                  style={{ objectPosition: coverPosition(t.coverPhotoBox) }}
                />
              ) : (
                <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-md bg-bg-2 text-accent"><LeafIcon /></span>
              )}
              <span className="min-w-0 flex-1">
                <span className="block truncate text-[13px] font-medium text-fg">{t.nickname || t.name}</span>
                <span className="block truncate text-[11.5px] text-fg-2">{t.speciesName}</span>
              </span>
              {same && <span className="shrink-0 rounded-full bg-accent/15 px-2 py-[1px] text-[10.5px] text-accent">same genus</span>}
              <span
                className={`flex h-[18px] w-[18px] shrink-0 items-center justify-center rounded border text-[11px] ${
                  on ? 'border-accent bg-accent text-bg' : 'border-line2 text-transparent'
                }`}
                aria-hidden="true"
              >
                ✓
              </span>
            </button>
          );
        })}
      </div>

      <div className="flex flex-col gap-2.5 border-t border-line px-5 py-3 text-[12.5px]">
        {existingPicked && (
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex overflow-hidden rounded-md border border-line2" role="radiogroup" aria-label="How to add">
              {(['merge', 'new'] as const).map(m => (
                <button
                  key={m}
                  type="button"
                  role="radio"
                  aria-checked={mode === m}
                  onClick={() => setMode(m)}
                  className={`px-2.5 py-1 ${mode === m ? 'bg-bg-2 text-fg' : 'text-fg-2 hover:text-fg'}`}
                >
                  {m === 'merge' ? 'Merge by day' : many ? 'One new entry' : 'New entry'}
                </button>
              ))}
            </div>
            <span className="text-[11.5px] text-fg-2">
              {mode === 'merge' ? "Joins that day's entry, or starts one per day." : 'All photos go into one new entry.'}
            </span>
          </div>
        )}
        {(mode === 'new' || targets.has(NEW)) && targets.size > 0 && (
          <textarea
            value={notes}
            onChange={e => setNotes(e.target.value)}
            placeholder="Note (optional)"
            rows={2}
            className="rounded-md border border-line2 bg-bg px-2.5 py-1.5 text-[13px] text-fg"
          />
        )}
        {!many && lead?.has_person && (
          <div className="text-[11.5px] text-fg-2">This photo has a person in it; it is uploaded to BotaniSense as is.</div>
        )}
        {many && <div className="text-[11.5px] text-fg-2">Photos with people are skipped.</div>}
        {msg && (
          <div role="status" className={msg.ok ? 'text-fg-1' : 'text-red-300'}>
            {msg.text}
          </div>
        )}
        <div className="flex flex-wrap items-center gap-2">
          <label className="mr-auto flex items-center gap-1.5 text-fg-1" title="Off: the photos keep this library's identification. On: BotaniSense also analyzes them in the cloud.">
            <input type="checkbox" checked={cloudAnalysis} onChange={e => setCloudAnalysis(e.target.checked)} />
            Also analyze in the cloud
          </label>
          <button
            type="button"
            disabled={busy !== null}
            onClick={uploadOnly}
            className="rounded-md border border-line2 px-3 py-1.5 text-fg-1 hover:border-accent hover:text-fg disabled:opacity-40"
            title="Upload with this library's identification, without adding to a diary"
          >
            Upload only
          </button>
          <button
            type="button"
            disabled={targets.size === 0 || busy !== null}
            onClick={addToDiaries}
            className="rounded-md bg-accent-dark px-3.5 py-1.5 font-medium text-white hover:bg-accent-hover disabled:opacity-40"
          >
            {busy ?? (targets.size > 1 ? `Add to ${targets.size} diaries` : 'Add to diary')}
          </button>
        </div>
      </div>
    </div>
  );
}
