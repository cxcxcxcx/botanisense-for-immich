// Beside the Connect form: one of the user's own plants over the years, the
// way a diary would show it. Hidden until there is a plant to show.
import { useEffect, useState } from 'react';
import { getHome, getPlantProfile } from '../api/endpoints';
import type { FramedPhoto } from '../api/types';
import { framed, localDate } from '../lib/photo';

const SPOTS = [
  'left-0 top-[4%] w-[62%] -rotate-2',
  'right-0 top-[30%] w-[52%] rotate-2 z-10',
  'left-[8%] top-[60%] w-[50%] rotate-1 z-20',
];

export function DiaryPreview() {
  const [photos, setPhotos] = useState<FramedPhoto[]>([]);
  useEffect(() => {
    let cancelled = false;
    const oneAYear = (covers: FramedPhoto[]) => {
      const byYear = new Map<string, FramedPhoto>();
      for (const c of covers) {
        const y = c.captured_at?.slice(0, 4);
        if (y && !byYear.has(y)) byYear.set(y, c);
      }
      return [...byYear.values()].slice(0, 3).sort((x, y) => x.captured_at!.localeCompare(y.captured_at!));
    };
    (async () => {
      const home = await getHome(localDate());
      const plants = [...home.season].sort((x, y) => y.n_years - x.n_years).slice(0, 4);
      for (const p of plants) {
        const found = oneAYear((await getPlantProfile(p.cluster_id)).covers);
        if (cancelled) return;
        if (found.length === 3) {
          setPhotos(found);
          return;
        }
      }
    })()
      .catch(() => { /* the text stands on its own */ });
    return () => { cancelled = true; };
  }, []);

  if (photos.length < 3) return null;
  return (
    <div className="relative mx-auto aspect-[1/1.05] w-full max-w-[520px]" aria-hidden="true">
      {photos.map((p, i) => {
        const f = framed(p, 700);
        return (
          <figure key={p.asset_id} className={`absolute m-0 overflow-hidden rounded-lg bg-white p-2.5 pb-0 shadow-[0_14px_40px_rgba(0,0,0,0.35)] ${SPOTS[i]}`}>
            <img src={f.src} alt="" style={f.position ? { objectPosition: f.position } : undefined} className="aspect-[4/3] w-full rounded-[3px] object-cover" />
            <figcaption className="py-2 font-display text-[15px] text-[#24372d]">
              {new Date(p.captured_at!).toLocaleDateString('en-US', { year: 'numeric', month: 'long', day: 'numeric' })}
            </figcaption>
          </figure>
        );
      })}
    </div>
  );
}
