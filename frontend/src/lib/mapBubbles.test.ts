import { describe, expect, it } from 'vitest';
import type { MapCluster } from '../api/types';
import { groupPlaces, selectPlaces, selectionFilters } from './mapBubbles';

const place = (id: string, lng: number, count: number, extra: Partial<MapCluster> = {}): MapCluster => ({
  id, latitude: 0, longitude: lng, count, radius_m: 50, sample_asset_id: `a-${id}`,
  start: null, end: null, visits: 1, guessed_count: 0, ...extra,
});
const at = (scale: number) => (p: MapCluster) => ({ x: p.longitude * scale, y: p.latitude * scale });

describe('groupPlaces', () => {
  const places = [place('a', 0, 5), place('b', 1, 20), place('c', 10, 7)];

  it('merges what would overlap and keeps every photo', () => {
    const got = groupPlaces(places, at(10), 58);
    expect(got.map(b => [b.places[0]!.id, b.places.length, b.count])).toEqual([['b', 2, 25], ['c', 1, 7]]);
  });

  it('splits when zoomed in', () => {
    expect(groupPlaces(places, at(1000), 58)).toHaveLength(3);
  });

  it('never leaves two bubbles closer than the radius', () => {
    const many = Array.from({ length: 200 }, (_, i) => place(`p${i}`, i * 0.7, 1 + (i % 9)));
    const xs = groupPlaces(many, at(10), 58).map(b => b.places[0]!.longitude * 10).sort((a, b) => a - b);
    xs.slice(1).forEach((x, i) => expect(x - xs[i]!).toBeGreaterThanOrEqual(58));
  });
});

describe('selectPlaces', () => {
  it('covers all merged places', () => {
    const s = selectPlaces([
      place('b', 0, 20, { start: '2020-01-01', end: '2021-01-01' }),
      place('a', 0.01, 5, { start: '2019-01-01', end: null, guessed_count: 2 }),
    ]);
    expect(s).toMatchObject({ ids: ['b', 'a'], count: 25, start: '2019-01-01', end: '2021-01-01', guessed_count: 2, visits: null });
    expect(s.radius_m).toBeGreaterThan(1100 + 50);
    expect(selectionFilters(s, 'include')).toMatchObject({ place_id: 'b,a', place_min_photos: 1, place_guessed: undefined });
  });
});
