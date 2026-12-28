// Writing library photos into the BotaniSense plant diary.
//
// The browser is signed in as the user, and the official app itself writes
// diary entries straight to Firestore from the client (owner rules allow
// it), so this does the same instead of going through a server API. It is
// a port of ONE path of the official `communityService.addDiaryEntry` /
// `updateDiaryEntry` (botaniq src/services/communityService.ts): plant
// photos only, no container/location tags, so `updateTagImages` and
// `recomputeCurrentLocations` never apply. Keep the field set in step with
// those functions if they change:
//
//   entry: notes, tags, tagIds, photoDocIds, photoDownloadURLs (aligned),
//          photoBoxes {photoId: [y0,x0,y1,x1] 0..1000}, timestamp, createdAt
//   diaryTags/data: entryCount += 1, lastEntryAt = max(.., timestamp),
//          updatedAt — in a transaction, like updateTagCounts
//
// Photos are merged by local capture day: an existing entry of this plant
// on that day gets the photos appended; otherwise one new entry per day.
import type { User } from 'firebase/auth';
import {
  addDoc,
  collection,
  doc,
  getDocs,
  query,
  runTransaction,
  serverTimestamp,
  Timestamp,
  where,
} from 'firebase/firestore';
import { getAsset } from '../api/endpoints';
import { recordImportLink } from '../api/botanisenseLocal';
import { importPhotoToBotanisense, requestCloudAnalysis } from '../api/botanisense';
import { botanisenseDb, toBotanisenseDetections } from './botanisense';
import { thumbUrl } from './thumb';

export interface PlantEntryTag {
  type: 'plant';
  id: string;
  name: string;
  plantName?: string;
  instanceName?: string;
}

export type ImportOutcome =
  | { kind: 'imported'; assetId: string; photoId: string; imagePath: string; capturedAt: Date | null; deduped: boolean }
  | { kind: 'skipped-person'; assetId: string };

/** Upload one library photo with its local results (never runs Gemini).
 *  Photos with people are skipped, as the photo grid "Send" action does. */
export async function importAssetToBotanisense(
  user: User,
  assetId: string,
  opts: { allowPeople?: boolean } = {},
): Promise<ImportOutcome> {
  const detail = await getAsset(assetId);
  if (detail.has_person === true && !opts.allowPeople) return { kind: 'skipped-person', assetId };
  const response = await fetch(thumbUrl(assetId, 'preview'));
  if (!response.ok) throw new Error(`thumbnail HTTP ${response.status}`);
  const blob = await response.blob();
  const baseName = detail.original_file_name?.replace(/\.[^./\\]+$/, '') || assetId;
  const result = await importPhotoToBotanisense(user, {
    file: blob,
    filename: `${baseName}.jpg`,
    clientRef: `immich:${assetId}`,
    capturedAt: detail.captured_at,
    latitude: detail.latitude,
    longitude: detail.longitude,
    detections: toBotanisenseDetections(detail),
  });
  // Record the link so the Diary page and this photo's detail know the
  // cloud copy without re-matching (best effort).
  recordImportLink(result.photoId, assetId).catch(() => undefined);
  const captured = detail.captured_at ? new Date(detail.captured_at) : null;
  return {
    kind: 'imported',
    assetId,
    photoId: result.photoId,
    imagePath: result.imagePath,
    capturedAt: captured && !Number.isNaN(captured.getTime()) ? captured : null,
    deduped: result.deduped,
  };
}

/** The diary entry fields this module reads from already-loaded entries. */
export interface ExistingEntry {
  id: string;
  timestamp?: unknown;
  tags?: { type: string; id: string }[];
}

export interface DiaryPhoto {
  photoId: string;
  imagePath: string;
  capturedAt: Date | null;
  box?: number[] | null;
}

export interface AddToDiaryResult {
  created: number;
  appended: number;
  photos: number;
}

function toDate(value: unknown): Date | null {
  const v = value as { toDate?: () => Date; seconds?: number } | null | undefined;
  if (v && typeof v.toDate === 'function') return v.toDate();
  if (v && typeof v.seconds === 'number') return new Date(v.seconds * 1000);
  return null;
}

/** Local calendar day, the unit photos are merged by. */
export function dayKey(d: Date): string {
  const p = (n: number) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`;
}

/** Group photos by capture day (undated photos use today), oldest first in each day. */
export function groupByDay(photos: DiaryPhoto[], now = new Date()): Map<string, DiaryPhoto[]> {
  const out = new Map<string, DiaryPhoto[]>();
  for (const p of photos) {
    const key = dayKey(p.capturedAt ?? now);
    out.set(key, [...(out.get(key) ?? []), p]);
  }
  for (const list of out.values()) {
    list.sort((a, b) => (a.capturedAt?.getTime() ?? 0) - (b.capturedAt?.getTime() ?? 0));
  }
  return out;
}

function cleanTag(tag: PlantEntryTag): PlantEntryTag {
  // Firestore rejects undefined fields.
  const out: PlantEntryTag = { type: 'plant', id: tag.id, name: tag.name };
  if (tag.plantName) out.plantName = tag.plantName;
  if (tag.instanceName) out.instanceName = tag.instanceName;
  return out;
}

async function bumpTagCount(uid: string, tag: PlantEntryTag, timestamp: Timestamp): Promise<void> {
  const ref = doc(botanisenseDb, 'users', uid, 'diaryTags', 'data');
  await runTransaction(botanisenseDb, async tx => {
    const snap = await tx.get(ref);
    const tags = (snap.exists() ? (snap.data().tags ?? []) : []) as Record<string, unknown>[];
    const i = tags.findIndex(t => t.id === tag.id && t.type === 'plant');
    if (i < 0) return; // the tag was deleted meanwhile; the entry still stands
    const cur = tags[i]!;
    const last = cur.lastEntryAt as Timestamp | undefined;
    tags[i] = {
      ...cur,
      entryCount: Math.max(0, Number(cur.entryCount ?? 0) + 1),
      updatedAt: Timestamp.now(),
      ...(!last || last.toMillis() < timestamp.toMillis() ? { lastEntryAt: timestamp } : {}),
    };
    tx.set(ref, { tags, updatedAt: serverTimestamp() }, { merge: true });
  });
}

/** Append photos to an existing entry, keeping photoDocIds and
 *  photoDownloadURLs aligned. False when the entry can't take them safely. */
async function appendToEntry(uid: string, entryId: string, photos: DiaryPhoto[]): Promise<boolean> {
  const ref = doc(botanisenseDb, 'users', uid, 'plantDiaryEntries', entryId);
  return runTransaction(botanisenseDb, async tx => {
    const snap = await tx.get(ref);
    if (!snap.exists()) return false;
    const data = snap.data();
    const ids: string[] = [...((data.photoDocIds as string[] | null) ?? [])];
    const urls: string[] = [...((data.photoDownloadURLs as string[] | null) ?? [])];
    if (ids.length !== urls.length) return false;
    const boxes: Record<string, number[]> = { ...((data.photoBoxes as Record<string, number[]>) ?? {}) };
    let added = 0;
    for (const p of photos) {
      if (ids.includes(p.photoId)) continue;
      ids.push(p.photoId);
      urls.push(p.imagePath);
      if (p.box && p.box.length === 4) boxes[p.photoId] = p.box;
      added += 1;
    }
    if (added === 0) return true;
    tx.update(ref, {
      photoDocIds: ids,
      photoDownloadURLs: urls,
      ...(Object.keys(boxes).length > 0 ? { photoBoxes: boxes } : {}),
      updatedAt: serverTimestamp(),
    });
    return true;
  });
}

export interface AddOptions {
  /** 'merge' (default): photos join this plant's entry of the same day, one
   *  new entry per day otherwise. 'new': always one new entry. */
  mode?: 'merge' | 'new';
  notes?: string;
  /** Official entry kinds; 'added' marks a plant's first entry. */
  kind?: 'added';
}

export async function addPhotosToPlantDiary(
  uid: string,
  plantTag: PlantEntryTag,
  photos: DiaryPhoto[],
  existing: ExistingEntry[],
  opts: AddOptions = {},
): Promise<AddToDiaryResult> {
  const tag = cleanTag(plantTag);
  const result: AddToDiaryResult = { created: 0, appended: 0, photos: photos.length };
  const sameDay = new Map<string, string>();
  for (const e of existing) {
    if (!(e.tags ?? []).some(t => t.type === 'plant' && t.id === tag.id)) continue;
    const d = toDate(e.timestamp);
    if (d && !sameDay.has(dayKey(d))) sameDay.set(dayKey(d), e.id);
  }
  const groups: [string, DiaryPhoto[]][] =
    opts.mode === 'new' ? [['', [...photos]]] : [...groupByDay(photos)];

  for (const [key, list] of groups) {
    const entryId = opts.mode === 'new' ? undefined : sameDay.get(key);
    if (entryId && (await appendToEntry(uid, entryId, list))) {
      result.appended += 1;
      continue;
    }
    const when = Timestamp.fromDate(list[0]!.capturedAt ?? new Date());
    const boxes: Record<string, number[]> = {};
    for (const p of list) if (p.box && p.box.length === 4) boxes[p.photoId] = p.box;
    await addDoc(collection(botanisenseDb, 'users', uid, 'plantDiaryEntries'), {
      notes: opts.notes?.trim() ?? '',
      ...(opts.kind ? { kind: opts.kind } : {}),
      tags: [tag],
      tagIds: [tag.id],
      photoDocIds: list.map(p => p.photoId),
      photoDownloadURLs: list.map(p => p.imagePath),
      ...(Object.keys(boxes).length > 0 ? { photoBoxes: boxes } : {}),
      timestamp: when,
      createdAt: serverTimestamp(),
    });
    await bumpTagCount(uid, tag, when);
    result.created += 1;
  }
  return result;
}

/** A plant diary as stored in diaryTags/data (the fields used here). */
export interface PlantDiaryTag {
  id: string;
  type: 'plant';
  name: string;
  nickname?: string;
  speciesName?: string;
}

/** The tag an entry carries for a plant — port of the official
 *  plantDiaryUtils.buildPlantDiaryEntryTag. */
export function buildPlantEntryTag(d: PlantDiaryTag): PlantEntryTag {
  const tag: PlantEntryTag = { type: 'plant', id: d.id, name: d.name ?? d.nickname ?? d.speciesName ?? '' };
  if (d.name && !d.nickname) tag.plantName = d.name;
  if (d.nickname) tag.instanceName = d.nickname;
  return tag;
}

/** Official generateTagId. */
function newTagId(): string {
  return Date.now().toString(36) + Math.random().toString(36).slice(2);
}

/**
 * Create a plant diary — port of the official createPlantTag + createTag
 * (communityService): same-species plants are numbered "Name", "Name 2", …
 * (the number goes in `nickname`), entryCount 0, currentLocationId null; the
 * caller then writes the plant's `added` entry, which bumps the count.
 */
export async function createPlantDiary(
  uid: string,
  input: { name: string; speciesName: string; cover?: { photoId: string; imagePath: string; box?: number[] | null } },
): Promise<PlantDiaryTag> {
  const ref = doc(botanisenseDb, 'users', uid, 'diaryTags', 'data');
  const baseName = input.name.trim() || input.speciesName;
  return runTransaction(botanisenseDb, async tx => {
    const snap = await tx.get(ref);
    const tags = (snap.exists() ? (snap.data().tags ?? []) : []) as Record<string, unknown>[];
    const sameSpecies = tags.filter(
      t => t.type === 'plant' && String(t.speciesName ?? '').toLowerCase() === input.speciesName.toLowerCase(),
    );
    let instanceName = baseName;
    if (sameSpecies.length > 0) {
      let n = 2;
      while (sameSpecies.some(t => t.nickname === `${baseName} ${n}` || t.name === `${baseName} ${n}`)) n++;
      instanceName = `${baseName} ${n}`;
    }
    const now = Timestamp.now();
    const tag: Record<string, unknown> = {
      id: newTagId(),
      ownerId: uid,
      type: 'plant',
      name: instanceName,
      speciesName: input.speciesName,
      entryCount: 0,
      currentLocationId: null,
      createdAt: now,
      updatedAt: now,
    };
    if (instanceName !== baseName) tag.nickname = instanceName;
    if (input.cover) {
      tag.coverPhotoDocId = input.cover.photoId;
      tag.coverPhotoUrl = input.cover.imagePath;
      if (input.cover.box && input.cover.box.length === 4) tag.coverPhotoBox = input.cover.box;
    }
    tags.push(tag);
    tx.set(ref, { tags, updatedAt: serverTimestamp() }, { merge: true });
    return tag as unknown as PlantDiaryTag;
  });
}

/** Entries of one diary (for same-day merging). */
export async function entriesOfDiary(uid: string, tagId: string): Promise<ExistingEntry[]> {
  const snap = await getDocs(
    query(collection(botanisenseDb, 'users', uid, 'plantDiaryEntries'), where('tagIds', 'array-contains', tagId)),
  );
  return snap.docs.map(d => ({ id: d.id, ...(d.data() as Omit<ExistingEntry, 'id'>) }));
}

/** Diary entries that already hold any of these cloud photos. */
export async function entriesWithPhotos(
  uid: string,
  photoIds: string[],
): Promise<{ id: string; tagIds: string[]; timestamp?: unknown }[]> {
  const out = new Map<string, { id: string; tagIds: string[]; timestamp?: unknown }>();
  for (let i = 0; i < photoIds.length; i += 30) {
    const snap = await getDocs(
      query(
        collection(botanisenseDb, 'users', uid, 'plantDiaryEntries'),
        where('photoDocIds', 'array-contains-any', photoIds.slice(i, i + 30)),
      ),
    );
    snap.forEach(d => out.set(d.id, { id: d.id, tagIds: (d.data().tagIds as string[]) ?? [], timestamp: d.data().timestamp }));
  }
  return [...out.values()];
}

export { requestCloudAnalysis };
