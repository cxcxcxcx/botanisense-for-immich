// Browser history for the app. The rule: one user action = one Back step.
//
//   - A page or filter change pushes one entry (`pushUrl`), however many
//     parts of the URL it touches.
//   - Opening a photo pushes one (`?photo=<id>`), so does opening another
//     one from it (a similar photo). Stepping with the arrows replaces the
//     entry: Back leaves the photo instead of rewinding the slideshow.
//   - Closing the viewer goes back to the entry it was opened from.
//
// pushState fires no event, so changes are announced on `onUrlChange`,
// together with the browser's own popstate / hashchange.

interface EntryState {
  /** Same for a page and the photos opened over it (keys its scroll position). */
  page: string;
  /** Where this page was opened from. */
  prev: string | null;
  /** Photo entries: key of the list being stepped through... */
  list?: string;
  /** ...and how many photo entries lie between here and the page. */
  depth?: number;
}

const EVENT = 'botanisense:url';
let seq = 0;
const newKey = () => `${Date.now().toString(36)}.${seq++}`;
const entry = (): Partial<EntryState> => (window.history.state as Partial<EntryState> | null) ?? {};
const here = () => window.location.search + window.location.hash;
const announce = () => window.dispatchEvent(new Event(EVENT));

function write(kind: 'push' | 'replace', url: string, state: EntryState): void {
  const full = window.location.pathname + url;
  try {
    if (kind === 'push') window.history.pushState(state, '', full);
    else window.history.replaceState(state, '', full);
  } catch {
    // Safari limits these to 100 in 30 s; the page itself still changes.
  }
}

export function onUrlChange(fn: () => void): () => void {
  const names = ['popstate', 'hashchange', EVENT];
  names.forEach(n => window.addEventListener(n, fn));
  return () => names.forEach(n => window.removeEventListener(n, fn));
}

export function photoInUrl(search: string = window.location.search): string | null {
  return new URLSearchParams(search).get('photo') || null;
}

/** The query string with another photo open, or none. */
export function withPhoto(search: string, id: string | null): string {
  const sp = new URLSearchParams(search);
  if (id) sp.set('photo', id);
  else sp.delete('photo');
  const s = sp.toString();
  return s ? `?${s}` : '';
}

/** First load: put the page's real address in the URL. A shared photo link
 *  gets the page under it as its own entry, so Back closes the photo. */
export function startHistory(url: string): void {
  // Pages put themselves back where they were (their content loads late).
  window.history.scrollRestoration = 'manual';
  const photo = photoInUrl();
  const s = entry();
  if (s.page) return; // a reload: this entry is ours already
  const base: EntryState = { page: newKey(), prev: null };
  write('replace', url, base);
  if (photo) {
    const u = new URL(url, window.location.origin);
    write('push', withPhoto(u.search, photo) + u.hash, { ...base, list: newKey(), depth: 1 });
  }
  announce();
}

/** Scroll offset of pages left through a link, for pages without a memory of
 *  their own. */
const scrolls = new Map<string, number>();
export const savedScroll = (): number => scrolls.get(pageKey()) ?? 0;

/** Go to another page of the app; nothing happens if it is the current one. */
export function pushUrl(search: string, hash: string): void {
  const url = search + hash;
  if (url === here()) return;
  scrolls.set(pageKey(), window.scrollY);
  write('push', url, { page: newKey(), prev: here() });
  announce();
}

/** "Up" buttons: a real Back when that is where the page was opened from
 *  (keeping its scroll position), otherwise `fallback`. */
export function backIf(test: (hash: string) => boolean, fallback: () => void): void {
  const { prev, depth } = entry();
  if (prev && !depth && !photoInUrl(prev.split('#')[0]) && test(`#${prev.split('#')[1] ?? ''}`)) window.history.back();
  else fallback();
}

/** Key of the page on screen, whether or not a photo is open over it. */
export const pageKey = (): string => entry().page ?? '';

// ---- photo entries ---------------------------------------------------------

/** What a photo entry steps through; memory only, a reload starts without. */
const lists = new Map<string, string[] | null>();
export const photoList = (): string[] | null => lists.get(entry().list ?? '') ?? null;
export function setPhotoList(ids: string[] | null): void {
  const k = entry().list;
  if (k) lists.set(k, ids);
}
/** Key of the open photo entry. */
export const photoKey = (): string => entry().list ?? '';

export function pushPhoto(id: string, ids: string[] | null): void {
  const s = entry();
  const list = newKey();
  lists.set(list, ids);
  write('push', withPhoto(window.location.search, id) + window.location.hash, {
    page: s.page ?? newKey(), prev: s.prev ?? null, list, depth: (s.depth ?? 0) + 1,
  });
}

export function replacePhoto(id: string): void {
  const s = entry();
  write('replace', withPhoto(window.location.search, id) + window.location.hash, {
    ...s, page: s.page ?? newKey(), prev: s.prev ?? null,
  });
}

/** Leave the viewer, however many photos deep. */
export function leavePhoto(): void {
  const { depth } = entry();
  if (depth) window.history.go(-depth);
  else if (photoInUrl()) {
    write('replace', withPhoto(window.location.search, null) + window.location.hash, { page: newKey(), prev: null });
    announce();
  }
}
