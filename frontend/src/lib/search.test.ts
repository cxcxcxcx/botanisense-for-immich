import { describe, expect, it } from 'vitest';
import { matchRank } from './search';

describe('matchRank', () => {
  it('puts whole words before beginnings before the middle', () => {
    expect(matchRank('China rose', 'rose')).toBe(0);
    expect(matchRank('Rose-of-sharon', 'rose')).toBe(0);
    expect(matchRank('Rosebay Willowherb', 'rose')).toBe(1);
    expect(matchRank('Primrose', 'rose')).toBe(2);
    expect(matchRank('Acer', 'rose')).toBe(9);
  });
  it('matches phrases', () => {
    expect(matchRank('China rose', 'china rose')).toBe(0);
    expect(matchRank('Garden tulip', 'garden tu')).toBe(1);
    expect(matchRank(null, 'x')).toBe(9);
  });
});
