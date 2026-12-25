// Top of a plant page: its best photos, name, when in the year you
// photograph it, and where.
import { useEffect, useState, type Ref } from 'react';
import { getPlantProfile } from '../api/endpoints';
import type { BboxClusterItemsResponse, FramedPhoto, PlantProfile } from '../api/types';
import { useApp } from '../state/AppContext';
import { framed, framePosition, isGenusName } from '../lib/photo';
import { thumbUrl } from '../lib/thumb';
import { Modal } from './Modal';
import { MonthBars, peakMonths } from './MonthBars';
import { PlantMap, PlantMiniMap } from './PlantMap';

interface Props {
  clusterId: number;
  meta: BboxClusterItemsResponse['cluster'] | undefined;
  titleRef: Ref<HTMLHeadingElement>;
}

export function plantTitle(name: string): string {
  return name === 'Mixed' ? 'Not named yet' : name;
}

export function PlantHeader({ clusterId, meta, titleRef }: Props) {
  const { dispatch } = useApp();
  const [profile, setProfile] = useState<PlantProfile | null>(null);
  const [mapOpen, setMapOpen] = useState(false);

  // Keyed by cluster, so state starts fresh for every plant.
  useEffect(() => {
    let cancelled = false;
    getPlantProfile(clusterId)
      .then(p => { if (!cancelled) setProfile(p); })
      .catch(() => { /* the grid below still works */ });
    return () => { cancelled = true; };
  }, [clusterId]);

  const name = meta?.name ?? profile?.name;
  // The big slot goes to the photo where the plant fills most of the frame.
  const size = (c: FramedPhoto) => (c.box ? c.box[2] * c.box[3] : 0);
  const all = profile?.covers ?? [];
  const lead = all.slice(0, 4).reduce<FramedPhoto | undefined>((a, b) => (!a || size(b) > size(a) ? b : a), undefined);
  const covers = lead ? [lead, ...all.filter(c => c !== lead).slice(0, 2)] : [];
  const ids = [...covers, ...all.filter(c => !covers.includes(c))].map(c => c.asset_id);
  const species = meta?.top_species ?? [];
  const mixed = name === 'Mixed';
  const genus = !!name && isGenusName(name, meta?.top_genus);
  const years = profile?.years ?? [];
  const from = years[0]?.year;
  const to = years.at(-1)?.year;
  const n = meta?.n_assets ?? profile?.n_assets;
  const peak = profile ? peakMonths(profile.months) : '';
  const dated = profile ? profile.months.reduce((a, b) => a + b, 0) : 0;
  const latin = species.filter(s => s.species && s.species !== name);

  return (
    <header className="grid gap-x-10 gap-y-5 px-3 pt-1 pb-6 sm:px-6 lg:grid-cols-[minmax(0,1.35fr)_minmax(0,1fr)]">
      <div className="grid h-[300px] grid-cols-3 grid-rows-2 gap-1 overflow-hidden rounded-2xl sm:h-[420px] lg:h-[520px]">
        {covers.length > 0
          ? covers.map((c, i) => {
              // The lead shows the whole photo: it is wide, crops often are not.
              const f = i === 0 ? { src: thumbUrl(c.asset_id, 'preview'), position: framePosition(c.box) } : framed(c, 700);
              const big = i === 0;
              const span = covers.length === 1 ? 'col-span-3 row-span-2' : big ? 'col-span-2 row-span-2' : covers.length === 2 ? 'row-span-2' : '';
              return (
                <button
                  key={c.asset_id}
                  type="button"
                  aria-label={`Open photo ${i + 1}`}
                  onClick={() => dispatch({ type: 'OPEN_MODAL', assetId: c.asset_id, siblings: ids })}
                  className={`group relative overflow-hidden bg-bg-2 focus:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-inset ${span}`}
                >
                  <img
                    src={f.src}
                    alt=""
                    style={f.position ? { objectPosition: f.position } : undefined}
                    className="absolute inset-0 h-full w-full object-cover transition-transform duration-700 ease-out group-hover:scale-[1.03] motion-reduce:transition-none"
                  />
                </button>
              );
            })
          : <div className="shimmer col-span-3 row-span-2 bg-bg-2" aria-hidden="true" />}
      </div>

      <div className="flex min-w-0 flex-col">
        <h1 ref={titleRef} className={`page-title text-[2.6rem] sm:text-[clamp(2.8rem,4.4vw,4.4rem)] ${genus ? 'italic' : ''}`}>
          {name ? plantTitle(name) : ' '}
        </h1>
        {latin.length > 0 && (
          <p className="mt-2.5 mb-0 text-[15px] leading-relaxed text-fg-1">
            {mixed ? 'Could be ' : genus && latin.length > 1 ? 'Mostly ' : ''}
            {latin.slice(0, mixed || genus ? 3 : 1).map((s, i, a) => (
              <span key={s.species}>
                {i > 0 && (i === a.length - 1 ? (mixed ? ' or ' : ' and ') : ', ')}
                <span className="font-display italic">{s.species}</span>
              </span>
            ))}
          </p>
        )}
        <p className="mt-4 mb-0 max-w-[46ch] text-[16px] leading-relaxed text-fg-0">
          {n != null && <><strong className="font-semibold text-fg tabular-nums">{n.toLocaleString()}</strong> photo{n === 1 ? '' : 's'}</>}
          {from ? (from === to ? ` from ${from}` : `, ${from} to ${to}`) : ''}
          {peak && dated >= 8 ? `, most of them in ${peak}.` : n != null ? '.' : ' '}
        </p>
        {profile && dated > 0 && (
          <div className="mt-6 max-w-[520px]">
            <MonthBars months={profile.months} />
          </div>
        )}
        {profile && profile.points.length > 0 && (
          <div className="mt-6 h-[170px] lg:h-auto lg:min-h-[150px] lg:flex-1">
            <PlantMiniMap points={profile.points} onOpen={() => setMapOpen(true)} />
          </div>
        )}
      </div>

      {profile && (
        <Modal open={mapOpen} onClose={() => setMapOpen(false)} title={`Where you photographed ${mixed ? 'these plants' : name}`} wide>
          <PlantMap points={profile.points} />
        </Modal>
      )}
    </header>
  );
}
