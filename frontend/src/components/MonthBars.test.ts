import { describe, expect, it } from 'vitest';
import { peakMonths } from './MonthBars';

const year = (m: Record<number, number>) => Array.from({ length: 12 }, (_, i) => m[i] ?? 0);

describe('peakMonths', () => {
  it('names one clear peak', () => expect(peakMonths(year({ 2: 262, 4: 133, 3: 53 }))).toBe('March'));
  it('joins two neighbours in calendar order', () => {
    expect(peakMonths(year({ 3: 100, 2: 80 }))).toBe('March and April');
    expect(peakMonths(year({ 0: 100, 11: 90 }))).toBe('December and January');
  });
  it('is empty without dates', () => expect(peakMonths(year({}))).toBe(''));
});
