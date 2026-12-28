import { describe, expect, it } from 'vitest';
import { framed, framePosition, isGenusName, libraryTitle, seasonLabel, unionBox } from './photo';

describe('framePosition', () => {
  it('keeps the plant in view', () => {
    expect(framePosition([0.4, 0.4, 0.2, 0.2])).toBe('50% 50%');
    expect(framePosition([0, 0.8, 0.2, 0.2])).toBe('0% 100%');
    expect(framePosition(null)).toBeUndefined();
  });
});

describe('framed', () => {
  const base = { asset_id: 'a', captured_at: null };
  it('uses the crop only when it is big enough', () => {
    expect(framed({ ...base, detection_id: 7, box: [0, 0, 0.5, 0.5] }, 768).src).toBe('/api/bbox/7/thumb?max_size=768');
    expect(framed({ ...base, detection_id: 7, box: [0, 0, 0.1, 0.1] }, 768).src).toBe('/thumb/a?size=preview');
    expect(framed({ ...base, detection_id: null, box: null }, 250).src).toBe('/thumb/a?size=thumbnail');
  });
});

it('unionBox covers every box', () => {
  const [x, y, w, h] = unionBox([{ x: 0.1, y: 0.2, w: 0.1, h: 0.1 }, { x: 0.5, y: 0.1, w: 0.2, h: 0.4 }])!;
  expect([x, y, w, h].map(v => Number(v.toFixed(3)))).toEqual([0.1, 0.1, 0.6, 0.4]);
  expect(unionBox([])).toBeNull();
});

it('seasonLabel', () => {
  expect(seasonLabel(new Date(2026, 11, 24))).toBe('Late December');
  expect(seasonLabel(new Date(2026, 3, 15))).toBe('Mid-April');
  expect(seasonLabel(new Date(2026, 0, 2))).toBe('Early January');
});

it('isGenusName', () => {
  const genera = [{ genus: 'Acer' }, { genus: 'Cercis' }];
  expect(isGenusName('Acer & Cercis', genera)).toBe(true);
  expect(isGenusName('Garden tulip', genera)).toBe(false);
});

describe('libraryTitle', () => {
  it('says what the filters let through', () => {
    expect(libraryTitle({})).toBe('Plant photos');
    expect(libraryTitle({ plantae: 'non_plant' })).toBe('Photos without plants');
    expect(libraryTitle({ include_non_plants: true })).toBe('All scanned photos');
    // A picked tier wins, as it does on the server.
    expect(libraryTitle({ plantae: 'plant', include_non_plants: true })).toBe('Clear plant photos');
  });
});
