import { describe, expect, it } from 'vitest';
import { homePoints } from './LocationMapView';

describe('homePoints', () => {
  it('opens on the busiest neighbourhood, not every place', () => {
    const home: Array<[number, number]> = [
      [37.39, -122.08],
      [37.37, -122.03],
      [37.32, -122.03],
    ];
    const trip: Array<[number, number]> = [
      [48.85, 2.35], // one big day in Paris
      [35.68, 139.69],
    ];
    const got = homePoints([...home, ...trip], [400, 300, 200, 600, 50]);
    expect(got).toEqual(home);
  });

  it('keeps a lone place', () => {
    expect(homePoints([[1, 2]], [5])).toEqual([[1, 2]]);
  });
});
