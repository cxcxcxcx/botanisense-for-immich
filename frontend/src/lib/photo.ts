// Framing helpers for photo tiles: which image to load and which part of
// it to keep when a tile crops.
import type { FramedPhoto } from '../api/types';
import { thumbUrl } from './thumb';

type Box = readonly [number, number, number, number];

/** object-position that centres `box` in a cropping tile. The photo's
 *  aspect isn't known up front, so this assumes ~70% of the cropped axis
 *  stays visible (4:3 or 3:4 in a square); on the uncropped axis the value
 *  has no effect. */
export function framePosition(box: Box | null | undefined): string | undefined {
  if (!box) return undefined;
  const at = (c: number) => Math.round(Math.min(1, Math.max(0, (c - 0.35) / 0.3)) * 100);
  return `${at(box[0] + box[2] / 2)}% ${at(box[1] + box[3] / 2)}%`;
}

/** The box covering all of `boxes`. */
export function unionBox(boxes: readonly { x: number; y: number; w: number; h: number }[]): Box | null {
  if (boxes.length === 0) return null;
  const x0 = Math.min(...boxes.map(b => b.x));
  const y0 = Math.min(...boxes.map(b => b.y));
  const x1 = Math.max(...boxes.map(b => b.x + b.w));
  const y1 = Math.max(...boxes.map(b => b.y + b.h));
  return [x0, y0, x1 - x0, y1 - y0];
}

export function cropUrl(detectionId: number, maxSize = 384): string {
  return `/api/bbox/${detectionId}/thumb?max_size=${maxSize}`;
}

/** Below this share of the frame a crop is too few pixels to look sharp. */
const MIN_CROP_AREA = 0.04;

/** Image + position for a photo tile about `px` wide: the plant's crop when
 *  it is big enough, else the whole photo framed on the plant. */
export function framed(p: FramedPhoto, px: number): { src: string; position?: string | undefined } {
  const area = p.box ? p.box[2] * p.box[3] : 0;
  if (p.detection_id != null && area >= MIN_CROP_AREA) {
    return { src: cropUrl(p.detection_id, px <= 384 ? 384 : px <= 768 ? 768 : 1440) };
  }
  return { src: thumbUrl(p.asset_id, px <= 300 ? 'thumbnail' : 'preview'), position: framePosition(p.box) };
}

/** Browser-local YYYY-MM-DD. */
export function localDate(d = new Date()): string {
  const p = (n: number) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`;
}

/** "Late December" */
export function seasonLabel(d = new Date()): string {
  const part = d.getDate() <= 10 ? 'Early' : d.getDate() <= 20 ? 'Mid' : 'Late';
  const month = d.toLocaleDateString('en-US', { month: 'long' });
  return part === 'Mid' ? `Mid-${month}` : `${part} ${month}`;
}

/** Genus names are set in italics, common names are not. */
export function isGenusName(name: string, genera: readonly { genus: string }[] | undefined): boolean {
  if (!genera?.length) return false;
  const known = new Set(genera.map(g => g.genus));
  return name.split(' & ').every(part => known.has(part));
}

/** Names the Photos grid after what its filters let through: by default only
 *  photos with a plant in them, so never "all photos". */
export function libraryTitle(f: { plantae?: 'plant' | 'non_plant' | 'uncertain' | undefined; include_non_plants?: boolean | undefined }): string {
  if (f.plantae === 'plant') return 'Clear plant photos';
  if (f.plantae === 'uncertain') return 'Possible plants';
  if (f.plantae === 'non_plant') return 'Photos without plants';
  return f.include_non_plants ? 'All scanned photos' : 'Plant photos';
}
