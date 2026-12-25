/** How well `text` matches a search, lower is better: 0 = has it as a whole
 *  word, 1 = a word starts with it, 2 = contains it, 9 = no match. */
export function matchRank(text: string | null | undefined, query: string): number {
  if (!text) return 9;
  const t = text.toLowerCase();
  const words = t.split(/[^\p{L}\p{N}]+/u);
  if (t === query || words.includes(query)) return 0;
  if (t.startsWith(query) || words.some(w => w.startsWith(query))) return 1;
  return t.includes(query) ? 2 : 9;
}
