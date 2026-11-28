// Build a /thumb/{asset_id} URL. The Vite dev server proxies /thumb to
// uvicorn; in prod FastAPI serves it directly. Same code path either way.
//
// Sizes (immich's two sizes — see backend _ALLOWED_SIZES):
//   - 'thumbnail' ~250px  — used by the card grid + near-dup strip.
//     Cards render at ~200-300px on screen, so a 1440px preview was
//     ~20-50× more bytes than needed and the dominant cause of slow
//     grid paint. Stick to thumbnail here unless the caller actually
//     wants full-screen quality.
//   - 'preview'   ~1440px — used by LibraryNeighbors (the modal-style
//     strip inside asset-detail) and any place that needs large.
//   - 'fullsize'  alias for preview — used by the asset-detail modal
//     so the caller can express intent without knowing which Immich
//     sizes actually exist. The backend coerces unknown sizes to
//     preview.

export type ThumbSize = 'preview' | 'thumbnail' | 'fullsize';

// Default to `thumbnail`. The previous default was Immich's `preview`
// (~1440px, 400–700 KB), and every caller that forgot the size argument
// silently paid that: the Level-1 species list pulled 50 MB for 108
// cards, and the 32×32 "related clusters" chips pulled 686 KB each.
// Card grids want ~250px, so make the safe choice the default and force
// the few large-image callers (the asset-detail modal) to ask for
// `preview` explicitly.
export function thumbUrl(aid: string, size: ThumbSize = 'thumbnail'): string {
  const enc = encodeURIComponent(aid);
  return `/thumb/${enc}?size=${size}`;
}

// Build a /api/knn/ref-thumb URL for a KNN neighbor's reference photo.
// The backend proxies + caches the external gbif/eol image and refuses
// any URL that isn't a stored neighbor identifier, so this is the only
// supported way to render one.
export function refThumbUrl(identifier: string): string {
  return `/api/knn/ref-thumb?url=${encodeURIComponent(identifier)}`;
}