// Heading of the Run page: what the library holds right now.
import { useEffect, useState } from 'react';
import { getBboxClusters, getHome, getMapClusters } from '../api/endpoints';
import { localDate } from '../lib/photo';

export function RunIntro() {
  const [stats, setStats] = useState<{ label: string; value: number }[]>([]);
  useEffect(() => {
    let cancelled = false;
    Promise.allSettled([getHome(localDate()), getBboxClusters(), getMapClusters({ granularity: 'fine', min_photos: 1 })]).then(([home, groups, map]) => {
      if (cancelled) return;
      const out: { label: string; value: number }[] = [];
      if (home.status === 'fulfilled') out.push({ label: 'photos sorted into plant groups', value: home.value.stats.n_photos });
      if (groups.status === 'fulfilled') out.push({ label: 'named plant groups', value: groups.value.clusters.filter(c => c.name !== 'Mixed').length });
      if (map.status === 'fulfilled') out.push({ label: 'photos on the map', value: map.value.photo_count });
      setStats(out.filter(s => s.value > 0));
    });
    return () => { cancelled = true; };
  }, []);

  return (
    <header className="mb-7 flex flex-wrap items-end justify-between gap-x-12 gap-y-5 pt-3">
      <div>
        <h1 className="page-title text-[2.4rem] sm:text-[3rem]">Your library</h1>
        <p className="mt-2 mb-0 max-w-[52ch] text-[15px] leading-relaxed text-fg-1">
          Scan Immich for new plant photos, and send the results back as albums.
        </p>
      </div>
      {stats.length > 0 && (
        <dl className="m-0 flex flex-wrap gap-x-9 gap-y-3">
          {stats.map(s => (
            <div key={s.label} className="flex flex-col-reverse">
              <dt className="text-[13px] text-fg-1">{s.label}</dt>
              <dd className="m-0 font-display text-[30px] font-semibold leading-tight text-fg">{s.value.toLocaleString()}</dd>
            </div>
          ))}
        </dl>
      )}
    </header>
  );
}
