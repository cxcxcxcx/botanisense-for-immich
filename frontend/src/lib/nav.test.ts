import { beforeEach, describe, expect, it, vi } from 'vitest';
import { onUrlChange, photoInUrl, photoList, pushPhoto, pushUrl, replacePhoto, startHistory, withPhoto } from './nav';

const at = () => window.location.search + window.location.hash;

describe('history entries', () => {
  beforeEach(() => {
    window.history.replaceState(null, '', '/');
    startHistory('?group_by=cluster#browse/content');
  });

  it('pushes a page and its filters as one entry, announced once', () => {
    const push = vi.spyOn(window.history, 'pushState');
    const seen = vi.fn();
    const off = onUrlChange(seen);
    pushUrl('?group_by=cluster&cluster_id=2', '#browse/content');
    pushUrl('?group_by=cluster&cluster_id=2', '#browse/content'); // already there
    off();
    expect(push).toHaveBeenCalledTimes(1);
    expect(seen).toHaveBeenCalledTimes(1);
    push.mockRestore();
  });

  it('opens photos as entries and steps in place', () => {
    const push = vi.spyOn(window.history, 'pushState');
    pushPhoto('a', ['a', 'b']);
    replacePhoto('b');
    expect(push).toHaveBeenCalledTimes(1);
    expect(photoInUrl()).toBe('b');
    expect(photoList()).toEqual(['a', 'b']);
    pushPhoto('c', null);
    expect(window.history.state.depth).toBe(2);
    expect(photoList()).toBeNull();
    // Another page leaves the photo behind.
    pushUrl(withPhoto(window.location.search, null), '#map');
    expect(at()).toBe('?group_by=cluster#map');
    push.mockRestore();
  });

  it('puts the page under a shared photo link', () => {
    window.history.replaceState(null, '', '/?photo=x');
    const push = vi.spyOn(window.history, 'pushState');
    startHistory('?group_by=cluster#browse/content');
    expect(push).toHaveBeenCalledTimes(1);
    expect(photoInUrl()).toBe('x');
    expect(window.history.state.depth).toBe(1);
    push.mockRestore();
  });
});
