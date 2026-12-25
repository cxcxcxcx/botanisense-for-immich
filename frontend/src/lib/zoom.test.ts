import { describe, expect, it } from 'vitest';
import { clampView, contain, FIT, MAX_SCALE, zoomAt } from './zoom';

const stage = { w: 1000, h: 500 };
const photo = contain({ w: 3000, h: 2000 }, stage);

describe('viewer zoom', () => {
  it('fits the whole photo', () => expect(photo).toEqual({ w: 750, h: 500 }));

  it('keeps the point under the cursor in place', () => {
    const v = zoomAt(FIT, 3, 200, -100, photo, stage);
    // Photo coordinate under the cursor, before and after.
    expect((200 - v.x) / v.s).toBeCloseTo(200);
    expect((-100 - v.y) / v.s).toBeCloseTo(-100);
  });

  it('centres again when zoomed back out', () => {
    const v = zoomAt(FIT, 3, 200, -100, photo, stage);
    expect(zoomAt(v, 1, 300, 50, photo, stage)).toEqual(FIT);
  });

  it('stops at the edges and at the largest scale', () => {
    expect(clampView({ s: 2, x: 9999, y: -9999 }, photo, stage)).toEqual({ s: 2, x: 250, y: -250 });
    expect(zoomAt(FIT, 99, 0, 0, photo, stage).s).toBe(MAX_SCALE);
  });
});
