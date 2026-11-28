// Regression test for the /thumb size default.
//
// `thumbUrl()` used to default to Immich's `preview` (~1440px, 400–700 KB
// each). Every caller that omitted the size argument paid for it: the
// Level-1 species list downloaded 50 MB for 108 cards, and the 32×32
// "related clusters" chips pulled ~686 KB per chip. The default is now
// `thumbnail`; large-image callers must ask for `preview` explicitly.
// These tests pin that so a future "helpful" default change can't
// quietly re-inflate a phone-on-Tailscale user's first page.

import { describe, expect, it } from 'vitest';

import { thumbUrl } from './thumb';

describe('thumbUrl', () => {
  it('defaults to the small thumbnail size', () => {
    expect(thumbUrl('abc')).toBe('/thumb/abc?size=thumbnail');
  });

  it('passes an explicit size through', () => {
    expect(thumbUrl('abc', 'preview')).toBe('/thumb/abc?size=preview');
    expect(thumbUrl('abc', 'thumbnail')).toBe('/thumb/abc?size=thumbnail');
    expect(thumbUrl('abc', 'fullsize')).toBe('/thumb/abc?size=fullsize');
  });

  it('encodes the asset id', () => {
    expect(thumbUrl('a/b c')).toBe('/thumb/a%2Fb%20c?size=thumbnail');
  });
});
