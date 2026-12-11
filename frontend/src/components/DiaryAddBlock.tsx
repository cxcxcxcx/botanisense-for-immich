// BotaniSense actions for one or many library photos:
//   - "Upload to BotaniSense": just upload (photo + local identification),
//   - "Add to diary…": upload, then add to one or more plant diaries (or a
//     new one), merged into the same-day entry or as a new entry.
// Used by the photo detail (one photo, also shows which diaries hold it)
// and by the Browse selection bar (many photos). Lazily loaded only in
// BotaniSense-enabled builds, so the default bundle carries no firebase.
import { useEffect, useMemo, useState } from 'react';
import type { User } from 'firebase/auth';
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

interface ShelfTag extends PlantDiaryTag {
  lastEntryAt?: { toMillis?: () => number };
  coverPhotoUrl?: string;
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

export interface DiaryActionsProps {
  assetIds: string[];
  /** Single-photo use: shows the diaries already holding it. */
  detail?: AssetDetail;
  /** Start with the diary picker open (selection bar). */
  startOpen?: boolean;
  onDone?: (summary: string) => void;
}

export default function DiaryAddBlock(props: DiaryActionsProps) {
  const { assetIds, detail, startOpen = false, onDone } = props;
  const many = assetIds.length > 1;
  const [user, setUser] = useState<User | null | undefined>(undefined);
  const [tags, setTags] = useState<ShelfTag[]>([]);
  const [inDiaries, setInDiaries] = useState<string[] | null>(null);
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
  const [open, setOpen] = useState(startOpen);
  const key = assetIds.join(',');

  useEffect(() => {
    let alive = true;
    botanisenseAuth.authStateReady().then(() => alive && setUser(botanisenseAuth.currentUser));
    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => {
    if (detail) setLead(detail);
    else if (assetIds[0]) getAsset(assetIds[0]).then(setLead).catch(() => setLead(null));
  }, [detail, key]);

  useEffect(() => {
    setNewName(plant?.common || plant?.species || '');
  }, [plant]);

  const loadState = async (u: User) => {
    const snap = await getDoc(doc(botanisenseDb, 'users', u.uid, 'diaryTags', 'data'));
    setTags(((snap.data()?.tags ?? []) as ShelfTag[]).filter(t => t.type === 'plant'));
    if (!many && assetIds[0]) {
      const { cloud_photo_ids } = await cloudPhotosForAsset(assetIds[0]);
      const entries = cloud_photo_ids.length ? await entriesWithPhotos(u.uid, cloud_photo_ids) : [];
      setInDiaries([...new Set(entries.flatMap(e => e.tagIds))]);
    }
  };

  useEffect(() => {
    if (!user) return;
    setMsg(null);
    setInDiaries(null);
    setTargets(new Set());
    loadState(user).catch(e => setMsg({ ok: false, text: errText(e) }));
    // Reload when the photo set changes.
  }, [user, key]);

  const byId = useMemo(() => new Map(tags.map(t => [t.id, t])), [tags]);
  const already = (inDiaries ?? []).map(id => byId.get(id)).filter(Boolean) as ShelfTag[];

  // Diaries of the same genus first, then most recently written; picked
  // ones always stay visible.
  const ranked = useMemo(() => {
    const g = genusOf(plant?.species);
    const needle = q.trim().toLowerCase();
    const all = tags
      .filter(t => t.status !== 'gone')
      .map(t => ({ t, same: !!g && genusOf(t.speciesName) === g, last: t.lastEntryAt?.toMillis?.() ?? 0 }))
      .sort((a, b) => Number(b.same) - Number(a.same) || b.last - a.last);
    const shown = all
      .filter(({ t }) => !needle || [t.name, t.nickname, t.speciesName].some(v => v?.toLowerCase().includes(needle)))
      .slice(0, needle ? 50 : 12);
    const extra = all.filter(x => targets.has(x.t.id) && !shown.includes(x));
    return [...extra, ...shown];
  }, [tags, q, plant, targets]);

  if (user === undefined) return null;
  if (!user) {
    return (
      <div className="rounded-md border border-line2 px-3 py-2 text-[12px] text-fg-1">
        <a href="#botanisense" className="text-accent underline">Connect BotaniSense</a> to upload photos or add
        them to your plant diary.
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
  const uploadAll = async (): Promise<{ photos: DiaryPhoto[]; people: number; failed: number; deduped: number; firstError: string }> => {
    const photos: DiaryPhoto[] = [];
    let people = 0;
    let failed = 0;
    let deduped = 0;
    let firstError = '';
    for (const [i, aid] of assetIds.entries()) {
      setBusy(many ? `Uploading ${i + 1}/${assetIds.length}…` : 'Uploading…');
      try {
        // A photo picked on its own is uploaded even with a person in it;
        // in a batch, people photos are skipped as the Browse send always did.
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

  const finish = async (ok: boolean, text: string) => {
    setMsg({ ok, text });
    if (ok) {
      onDone?.(text);
      setOpen(false);
      setNotes('');
      setTargets(new Set());
    }
    await loadState(user).catch(() => undefined);
  };

  const uploadOnly = async () => {
    if (busy) return;
    setMsg(null);
    try {
      const u = await uploadAll();
      await finish(
        u.failed === 0,
        [`${u.photos.length} photo${u.photos.length === 1 ? '' : 's'} uploaded to BotaniSense`, ...tail(u)].join(' · '),
      );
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
        await finish(false, ['Nothing uploaded', ...tail(u)].join(' · '));
        return;
      }
      setBusy('Writing diary…');
      const written: string[] = [];
      for (const id of targets) {
        let diary: PlantDiaryTag;
        if (id === NEW) {
          if (!plant?.species) throw new Error('No species to start a diary from.');
          const cover = u.photos[0]!;
          diary = await createPlantDiary(user.uid, {
            name: newName,
            speciesName: plant.common ? `${plant.common} (${plant.species})` : plant.species,
            cover: { photoId: cover.photoId, imagePath: cover.imagePath, box: cover.box ?? null },
          });
          // A new plant's first entry is its `added` event, holding all photos.
          await addPhotosToPlantDiary(user.uid, buildPlantEntryTag(diary), u.photos, [], {
            mode: 'new',
            kind: 'added',
            notes,
          });
          written.push(`new diary “${diary.nickname || diary.name}”`);
        } else {
          diary = byId.get(id)!;
          const existing = mode === 'merge' ? await entriesOfDiary(user.uid, diary.id) : [];
          const r = await addPhotosToPlantDiary(user.uid, buildPlantEntryTag(diary), u.photos, existing, {
            mode,
            notes,
          });
          const parts = [r.created ? `${r.created} new` : '', r.appended ? `${r.appended} merged` : ''].filter(Boolean);
          written.push(`“${diary.nickname || diary.name}” (${parts.join(', ')})`);
        }
      }
      await finish(
        u.failed === 0,
        [`${u.photos.length} photo${u.photos.length === 1 ? '' : 's'} added to ${written.join(', ')}`, ...tail(u)].join(' · '),
      );
    } catch (e) {
      setMsg({ ok: false, text: errText(e) });
    } finally {
      setBusy(null);
    }
  };

  const n = assetIds.length;
  return (
    <div className="flex flex-col gap-2 rounded-md border border-line2 bg-bg-1 px-3 py-2 text-[12px]">
      <div className="flex flex-wrap items-center gap-2">
        <span className="font-semibold text-fg">BotaniSense{many ? ` · ${n} photos` : ''}</span>
        {!many &&
          (inDiaries === null ? (
            <span className="text-fg-2">…</span>
          ) : already.length > 0 ? (
            already.map(t => (
              <a
                key={t.id}
                href={`#botanisense/${encodeURIComponent(t.id)}`}
                className="rounded-full border border-accent px-2 py-[1px] text-fg no-underline"
                title="Already in this diary — open it"
              >
                🌱 {t.nickname || t.name}
              </a>
            ))
          ) : (
            <span className="text-fg-2">not in any diary</span>
          ))}
        <span className="ml-auto flex gap-2">
          <button
            type="button"
            disabled={busy !== null}
            className="rounded border border-line2 px-2 py-[2px] text-fg-1 hover:border-accent disabled:opacity-40"
            onClick={uploadOnly}
            title="Upload with this library's identification, without adding to any diary"
          >
            {busy && !open ? busy : `Upload${many ? ` ${n}` : ''} to BotaniSense`}
          </button>
          {!open && (
            <button
              type="button"
              className="rounded border border-accent px-2 py-[2px] text-fg hover:bg-bg-2"
              onClick={() => setOpen(true)}
            >
              Add to diary…
            </button>
          )}
        </span>
      </div>

      {!many && lead?.has_person && (
        <div className="text-[11px] text-fg-2">This photo has a person in it; uploading sends it to BotaniSense.</div>
      )}

      {open && (
        <>
          <input
            type="search"
            value={q}
            onChange={e => setQ(e.target.value)}
            placeholder="Search your plant diaries (pick one or more)"
            className="rounded border border-line2 bg-bg px-2 py-[2px] text-fg"
          />
          <div className="flex max-h-48 flex-col gap-1 overflow-y-auto">
            {plant?.species && (
              <label className="flex cursor-pointer items-center gap-2">
                <input type="checkbox" checked={targets.has(NEW)} onChange={() => toggle(NEW)} />
                <span className="text-fg">＋ New plant diary</span>
                {targets.has(NEW) && (
                  <input
                    value={newName}
                    onChange={e => setNewName(e.target.value)}
                    className="min-w-0 flex-1 rounded border border-line2 bg-bg px-1 text-fg"
                    aria-label="New diary name"
                  />
                )}
                <span className="truncate text-fg-2" title={plant.species}>
                  {plant.species}
                </span>
              </label>
            )}
            {ranked.map(({ t, same }) => (
              <label key={t.id} className="flex cursor-pointer items-center gap-2">
                <input type="checkbox" checked={targets.has(t.id)} onChange={() => toggle(t.id)} />
                {t.coverPhotoUrl && (
                  <img src={botanisenseImageUrl(t.coverPhotoUrl)} alt="" className="h-6 w-6 rounded object-cover" />
                )}
                <span className="truncate text-fg">{t.nickname || t.name}</span>
                <span className="truncate text-fg-2">{t.speciesName}</span>
                {same && <span className="text-[10px] text-accent">same genus</span>}
              </label>
            ))}
          </div>

          {[...targets].some(t => t !== NEW) && (
            <div className="flex flex-wrap gap-3 text-fg-1">
              <label className="flex items-center gap-1">
                <input type="radio" checked={mode === 'merge'} onChange={() => setMode('merge')} />
                Merge by day
              </label>
              <label className="flex items-center gap-1">
                <input type="radio" checked={mode === 'new'} onChange={() => setMode('new')} />
                One new entry{many ? ' for all' : ''}
              </label>
              <span className="text-[11px] text-fg-2">
                {mode === 'merge'
                  ? "Photos join the diary's entry from their day, or start one per day."
                  : 'All photos go into a single new entry.'}
              </span>
            </div>
          )}
          {(mode === 'new' || targets.has(NEW)) && targets.size > 0 && (
            <textarea
              value={notes}
              onChange={e => setNotes(e.target.value)}
              placeholder="Note (optional)"
              rows={2}
              className="rounded border border-line2 bg-bg px-2 py-1 text-fg"
            />
          )}

          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              disabled={targets.size === 0 || busy !== null}
              onClick={addToDiaries}
              className="rounded border border-accent px-3 py-1 text-fg disabled:opacity-40"
            >
              {busy ?? `Add${many ? ` ${n} photos` : ''}${targets.size > 1 ? ` to ${targets.size} diaries` : ''}`}
            </button>
            <button type="button" className="ml-auto text-fg-2 underline" onClick={() => setOpen(false)}>
              Cancel
            </button>
          </div>
        </>
      )}

      <label className="flex items-center gap-1 text-fg-1">
        <input type="checkbox" checked={cloudAnalysis} onChange={e => setCloudAnalysis(e.target.checked)} />
        Also analyze in BotaniSense cloud
      </label>

      {msg && (
        <div role="status" className={msg.ok ? 'text-fg-1' : 'text-red-300'}>
          {msg.text}
        </div>
      )}
    </div>
  );
}
