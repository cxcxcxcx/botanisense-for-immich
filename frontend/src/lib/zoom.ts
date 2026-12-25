// Pan/zoom maths for the photo viewer. The photo is centred in its stage;
// `x`/`y` are how far its centre has moved, in CSS px.
export interface View {
  s: number;
  x: number;
  y: number;
}
export interface Size {
  w: number;
  h: number;
}

export const FIT: View = { s: 1, x: 0, y: 0 };
export const MAX_SCALE = 6;

/** Largest size with the photo's aspect that fits in the stage. */
export function contain(photo: Size, stage: Size): Size {
  const k = Math.min(stage.w / photo.w, stage.h / photo.h);
  return { w: photo.w * k, h: photo.h * k };
}

/** Keep the photo covering the stage where it is bigger, centred where not. */
export function clampView(v: View, photo: Size, stage: Size): View {
  const s = Math.min(MAX_SCALE, Math.max(1, v.s));
  const mx = Math.max(0, (photo.w * s - stage.w) / 2);
  const my = Math.max(0, (photo.h * s - stage.h) / 2);
  return { s, x: Math.min(mx, Math.max(-mx, v.x)) || 0, y: Math.min(my, Math.max(-my, v.y)) || 0 };
}

/** Zoom to scale `s`, keeping the point at (px, py) — measured from the
 *  stage centre — where it is. */
export function zoomAt(v: View, s: number, px: number, py: number, photo: Size, stage: Size): View {
  const next = Math.min(MAX_SCALE, Math.max(1, s));
  const k = next / v.s;
  return clampView({ s: next, x: px - (px - v.x) * k, y: py - (py - v.y) * k }, photo, stage);
}
