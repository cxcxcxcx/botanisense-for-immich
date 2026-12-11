import { beforeEach, describe, expect, it, vi } from 'vitest';

// In-memory stand-in for the two Firestore documents/collections touched.
const store: {
  entries: Map<string, Record<string, unknown>>;
  tagsDoc: { tags: Record<string, unknown>[] } | null;
  added: Record<string, unknown>[];
} = { entries: new Map(), tagsDoc: null, added: [] };

class FakeTimestamp {
  constructor(private readonly ms: number) {}
  static fromDate(d: Date) {
    return new FakeTimestamp(d.getTime());
  }
  static now() {
    return new FakeTimestamp(Date.now());
  }
  toMillis() {
    return this.ms;
  }
  toDate() {
    return new Date(this.ms);
  }
}

vi.mock('firebase/firestore', () => ({
  Timestamp: FakeTimestamp,
  serverTimestamp: () => 'SERVER_TS',
  collection: (_db: unknown, ...path: string[]) => ({ path: path.join('/') }),
  doc: (_db: unknown, ...path: string[]) => ({ path: path.join('/'), id: path[path.length - 1] }),
  addDoc: async (_col: unknown, data: Record<string, unknown>) => {
    store.added.push(data);
    return { id: `new${store.added.length}` };
  },
  runTransaction: async (_db: unknown, fn: (tx: unknown) => unknown) => {
    const tx = {
      get: async (ref: { path: string; id: string }) => {
        if (ref.path.endsWith('diaryTags/data')) {
          return { exists: () => store.tagsDoc !== null, data: () => store.tagsDoc };
        }
        const e = store.entries.get(ref.id);
        return { exists: () => !!e, data: () => e };
      },
      set: (ref: { path: string }, data: { tags: Record<string, unknown>[] }) => {
        if (ref.path.endsWith('diaryTags/data')) store.tagsDoc = { tags: data.tags };
      },
      update: (ref: { id: string }, data: Record<string, unknown>) => {
        store.entries.set(ref.id, { ...store.entries.get(ref.id), ...data });
      },
    };
    return fn(tx);
  },
}));
vi.mock('./botanisense', () => ({ botanisenseDb: {}, toBotanisenseDetections: () => [] }));
vi.mock('../api/botanisense', () => ({
  importPhotoToBotanisense: vi.fn(),
  requestCloudAnalysis: vi.fn(),
}));
vi.mock('../api/endpoints', () => ({ getAsset: vi.fn() }));
vi.mock('../api/botanisenseLocal', () => ({ recordImportLink: vi.fn() }));
vi.mock('./thumb', () => ({ thumbUrl: () => '' }));

const { addPhotosToPlantDiary, groupByDay, dayKey, createPlantDiary, buildPlantEntryTag } = await import(
  './botanisenseDiary'
);

const tag = { type: 'plant' as const, id: 'p1', name: 'Sarracenia', plantName: 'Sarracenia', instanceName: undefined };

beforeEach(() => {
  store.entries = new Map();
  store.added = [];
  store.tagsDoc = { tags: [{ type: 'plant', id: 'p1', entryCount: 3, lastEntryAt: FakeTimestamp.fromDate(new Date(2026, 0, 1)) }] };
});

describe('groupByDay', () => {
  it('merges photos by local capture day, oldest first', () => {
    const g = groupByDay([
      { photoId: 'b', imagePath: 'b', capturedAt: new Date(2026, 5, 1, 18) },
      { photoId: 'a', imagePath: 'a', capturedAt: new Date(2026, 5, 1, 9) },
      { photoId: 'c', imagePath: 'c', capturedAt: new Date(2026, 5, 2, 9) },
    ]);
    expect([...g.keys()]).toEqual(['2026-06-01', '2026-06-02']);
    expect(g.get('2026-06-01')!.map(p => p.photoId)).toEqual(['a', 'b']);
  });
});

describe('addPhotosToPlantDiary', () => {
  it('creates one entry per day with the official fields and bumps the tag count', async () => {
    const r = await addPhotosToPlantDiary(
      'u',
      tag,
      [
        { photoId: 'x1', imagePath: 'path/x1', capturedAt: new Date(2026, 5, 1, 9), box: [1, 2, 3, 4] },
        { photoId: 'x2', imagePath: 'path/x2', capturedAt: new Date(2026, 5, 1, 10) },
        { photoId: 'x3', imagePath: 'path/x3', capturedAt: new Date(2026, 5, 3, 10) },
      ],
      [],
    );
    expect(r).toEqual({ created: 2, appended: 0, photos: 3 });
    const first = store.added[0]!;
    expect(first.tags).toEqual([{ type: 'plant', id: 'p1', name: 'Sarracenia', plantName: 'Sarracenia' }]);
    expect(first.tagIds).toEqual(['p1']);
    expect(first.photoDocIds).toEqual(['x1', 'x2']);
    expect(first.photoDownloadURLs).toEqual(['path/x1', 'path/x2']);
    expect(first.photoBoxes).toEqual({ x1: [1, 2, 3, 4] });
    expect((first.timestamp as FakeTimestamp).toDate()).toEqual(new Date(2026, 5, 1, 9));
    expect(first.notes).toBe('');
    const t = store.tagsDoc!.tags[0]!;
    expect(t.entryCount).toBe(5);
    expect((t.lastEntryAt as FakeTimestamp).toDate()).toEqual(new Date(2026, 5, 3, 10));
  });

  it('appends to an existing same-day entry of the plant, keeping arrays aligned', async () => {
    store.entries.set('e1', {
      photoDocIds: ['old'],
      photoDownloadURLs: ['path/old'],
      photoBoxes: { old: [9, 9, 9, 9] },
    });
    const existing = [{ id: 'e1', timestamp: FakeTimestamp.fromDate(new Date(2026, 5, 1, 20)), tags: [{ type: 'plant', id: 'p1' }] }];
    const r = await addPhotosToPlantDiary(
      'u',
      tag,
      [{ photoId: 'x1', imagePath: 'path/x1', capturedAt: new Date(2026, 5, 1, 9), box: [1, 2, 3, 4] }],
      existing,
    );
    expect(r).toEqual({ created: 0, appended: 1, photos: 1 });
    expect(store.added).toHaveLength(0);
    const e = store.entries.get('e1')!;
    expect(e.photoDocIds).toEqual(['old', 'x1']);
    expect(e.photoDownloadURLs).toEqual(['path/old', 'path/x1']);
    expect(e.photoBoxes).toEqual({ old: [9, 9, 9, 9], x1: [1, 2, 3, 4] });
    expect(store.tagsDoc!.tags[0]!.entryCount).toBe(3); // no new entry, no count change
  });

  it('does not append into an entry whose photo arrays are misaligned', async () => {
    store.entries.set('e1', { photoDocIds: ['a', 'b'], photoDownloadURLs: ['path/a'] });
    const existing = [{ id: 'e1', timestamp: FakeTimestamp.fromDate(new Date(2026, 5, 1, 20)), tags: [{ type: 'plant', id: 'p1' }] }];
    const r = await addPhotosToPlantDiary(
      'u',
      tag,
      [{ photoId: 'x1', imagePath: 'path/x1', capturedAt: new Date(2026, 5, 1, 9) }],
      existing,
    );
    expect(r.created).toBe(1);
    expect(store.entries.get('e1')!.photoDocIds).toEqual(['a', 'b']);
  });

  it('ignores entries of other plants on the same day', async () => {
    const existing = [{ id: 'e2', timestamp: FakeTimestamp.fromDate(new Date(2026, 5, 1, 20)), tags: [{ type: 'plant', id: 'other' }] }];
    const r = await addPhotosToPlantDiary(
      'u',
      tag,
      [{ photoId: 'x1', imagePath: 'path/x1', capturedAt: new Date(2026, 5, 1, 9) }],
      existing,
    );
    expect(r.created).toBe(1);
    expect(dayKey(new Date(2026, 5, 1, 23, 59))).toBe('2026-06-01');
  });
});

describe('new entry / new diary', () => {
  it("mode 'new' never merges and carries notes and kind", async () => {
    store.entries.set('e1', { photoDocIds: ['old'], photoDownloadURLs: ['path/old'] });
    const existing = [{ id: 'e1', timestamp: FakeTimestamp.fromDate(new Date(2026, 5, 1, 20)), tags: [{ type: 'plant', id: 'p1' }] }];
    const r = await addPhotosToPlantDiary(
      'u', tag, [{ photoId: 'x1', imagePath: 'path/x1', capturedAt: new Date(2026, 5, 1, 9) }], existing,
      { mode: 'new', notes: '  repotted  ', kind: 'added' },
    );
    expect(r).toEqual({ created: 1, appended: 0, photos: 1 });
    expect(store.added[0]!.notes).toBe('repotted');
    expect(store.added[0]!.kind).toBe('added');
    expect(store.entries.get('e1')!.photoDocIds).toEqual(['old']);
  });

  it('createPlantDiary numbers same-species plants like the official app', async () => {
    store.tagsDoc = { tags: [{ type: 'plant', id: 'a', name: 'Monstera', speciesName: 'Monstera deliciosa' }] };
    const d = await createPlantDiary('u', {
      name: 'Monstera',
      speciesName: 'Monstera deliciosa',
      cover: { photoId: 'ph', imagePath: 'path/ph', box: [1, 2, 3, 4] },
    });
    expect(d.name).toBe('Monstera 2');
    expect(d.nickname).toBe('Monstera 2');
    const written = store.tagsDoc!.tags[1]!;
    expect(written).toMatchObject({
      type: 'plant', entryCount: 0, currentLocationId: null, ownerId: 'u',
      coverPhotoDocId: 'ph', coverPhotoUrl: 'path/ph', coverPhotoBox: [1, 2, 3, 4],
    });
    expect(buildPlantEntryTag(d)).toEqual({ type: 'plant', id: d.id, name: 'Monstera 2', instanceName: 'Monstera 2' });
  });

  it('buildPlantEntryTag matches the official shape for an un-nicknamed plant', () => {
    expect(buildPlantEntryTag({ id: 'p', type: 'plant', name: 'Sarracenia' })).toEqual({
      type: 'plant', id: 'p', name: 'Sarracenia', plantName: 'Sarracenia',
    });
  });
});
