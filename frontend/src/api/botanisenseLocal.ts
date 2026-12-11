// BotaniSense diary <-> this library. Imported only by the (feature-gated,
// lazily loaded) Diary page, so a build without BotaniSense drops it.
//
// The browser is signed in to BotaniSense as the user, so it reads the
// cloud photo docs + their stored BioCLIP-Mobile vectors from Firestore and
// hands them to the local backend, which matches them against the whole
// Immich library (diary_match.py) and caches the result.
import {
  collection,
  documentId,
  getDocs,
  query,
  where,
  type DocumentData,
} from 'firebase/firestore';
import { fetchJson } from './client';
import { botanisenseDb } from '../lib/botanisense';

export interface CloudPhotoPayload {
  id: string;
  originalName?: string | null;
  capturedAt?: string | null;
  dateTimeOriginal?: string | null;
  vector?: number[];
  modelVersion?: string;
}

export interface DiaryLinkCandidate {
  asset_id: string;
  name: string;
  dt: number | null;
  via: string[];
  cos: number | null;
}

export interface DiaryLink {
  cloud_photo_id: string;
  status: 'matched' | 'ambiguous' | 'none';
  // s0: confirmed by re-encoding; s0-index: found via the library's stored S0 vectors;
  // import: uploaded from here; heuristic: capture time / file name only.
  method: 's0' | 's0-index' | 'import' | 'heuristic';
  asset_id: string | null;
  asset_ids: string[];
  score: number | null;
  candidates: DiaryLinkCandidate[];
  thumb_url: string | null;
  /** The asset has been scanned here, so it can seed the same-plant search
   *  and open in the asset detail. */
  scanned: boolean;
  /** The cloud photo's own file name (often an Android MediaStore id) and time. */
  cloud_name: string | null;
  cloud_captured_at: string | null;
  /** The cloud stores a BioCLIP-Mobile vector: usable as a search seed even
   *  when the library copy isn't scanned. */
  has_cloud_vector: boolean;
}

export interface DiaryMatchResponse {
  links: Record<string, DiaryLink>;
  computed: number;
  verifier: string | null;
}

export interface DiarySimilarNeighbor {
  asset_id: string;
  similarity: number;
  kind: 'box' | 'photo';
  detection_id: number | null;
  seed_cloud_photo_id: string;
  /** Plant box in the diary format, [y0, x0, y1, x1] in 0..1000 (box hits only). */
  box_2d: [number, number, number, number] | null;
  original_file_name: string | null;
  captured_at: string | null;
  species: string | null;
  common_name: string | null;
  thumb_url: string;
  photo_url: string;
  /** 'teacher' = BioCLIP-2 box/photo match; 's0' = matched with the cloud
   *  photo's BioCLIP-Mobile vector (a seed whose library copy isn't scanned). */
  space: 'teacher' | 's0';
}

export interface DiarySimilarResponse {
  neighbors: DiarySimilarNeighbor[];
  seeds_used: number;
  s0_seeds_used: number;
  model_version: string | null;
}

/** [y0, x0, y1, x1] in 0..1000, as the diary's photoBoxes store it. */
export type DiaryBox = [number, number, number, number];

const IN_LIMIT = 30; // Firestore `in` accepts at most 30 values

function toIso(value: unknown): string | null {
  if (!value) return null;
  const v = value as { toDate?: () => Date; seconds?: number };
  if (typeof v.toDate === 'function') return v.toDate().toISOString();
  if (typeof v.seconds === 'number') return new Date(v.seconds * 1000).toISOString();
  if (typeof value === 'string') return value;
  return null;
}

function vectorOf(value: unknown): number[] | undefined {
  const v = value as { toArray?: () => number[] } | number[] | null | undefined;
  if (!v) return undefined;
  const arr = Array.isArray(v) ? v : typeof v.toArray === 'function' ? v.toArray() : undefined;
  return arr && arr.length === 768 ? arr : undefined;
}

async function readByIds(uid: string, sub: string, ids: string[]): Promise<Map<string, DocumentData>> {
  const out = new Map<string, DocumentData>();
  for (let i = 0; i < ids.length; i += IN_LIMIT) {
    const chunk = ids.slice(i, i + IN_LIMIT);
    const snap = await getDocs(
      query(collection(botanisenseDb, 'users', uid, sub), where(documentId(), 'in', chunk)),
    );
    snap.forEach(d => out.set(d.id, d.data()));
  }
  return out;
}

/** Photo metadata + stored vector for each cloud photo id (missing docs are skipped). */
export async function readCloudPhotos(uid: string, ids: string[]): Promise<CloudPhotoPayload[]> {
  const [photos, embeddings] = await Promise.all([
    readByIds(uid, 'photos', ids),
    readByIds(uid, 'photoEmbeddings', ids),
  ]);
  const out: CloudPhotoPayload[] = [];
  for (const id of ids) {
    const p = photos.get(id);
    if (!p) continue;
    const exif = (p.clientExif ?? {}) as Record<string, unknown>;
    const e = embeddings.get(id);
    const vector = e ? vectorOf(e.whole) : undefined;
    out.push({
      id,
      originalName: (p.originalName as string | undefined) ?? null,
      capturedAt: toIso(p.capturedAt),
      dateTimeOriginal: (exif.DateTimeOriginal as string | undefined) ?? null,
      ...(vector ? { vector, modelVersion: e?.modelVersion as string } : {}),
    });
  }
  return out;
}

const MATCH_CHUNK = 200;

export async function matchCloudPhotos(photos: CloudPhotoPayload[]): Promise<DiaryMatchResponse> {
  const merged: DiaryMatchResponse = { links: {}, computed: 0, verifier: null };
  for (let i = 0; i < photos.length; i += MATCH_CHUNK) {
    const r = await fetchJson<DiaryMatchResponse>('/api/botanisense/match', {
      method: 'POST',
      body: { photos: photos.slice(i, i + MATCH_CHUNK) },
    });
    Object.assign(merged.links, r.links);
    merged.computed += r.computed;
    merged.verifier = r.verifier;
  }
  return merged;
}

export function findSamePlant(
  seeds: { cloud_photo_id: string; box?: DiaryBox | null }[],
  excludeCloudPhotoIds: string[],
  k = 30,
): Promise<DiarySimilarResponse> {
  return fetchJson<DiarySimilarResponse>('/api/botanisense/similar', {
    method: 'POST',
    body: { seeds, exclude_cloud_photo_ids: excludeCloudPhotoIds, k },
  });
}

/** This library photo was uploaded as `cloudPhotoId` (no matching needed). */
export function recordImportLink(cloudPhotoId: string, assetId: string): Promise<unknown> {
  return fetchJson('/api/botanisense/link-import', {
    method: 'POST',
    body: { cloud_photo_id: cloudPhotoId, asset_id: assetId },
  });
}

/** Cloud photos known to be copies of this library asset. */
export function cloudPhotosForAsset(assetId: string): Promise<{ cloud_photo_ids: string[] }> {
  return fetchJson(`/api/botanisense/asset/${encodeURIComponent(assetId)}`);
}
