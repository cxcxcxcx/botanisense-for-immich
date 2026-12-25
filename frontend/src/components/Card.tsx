// A photo-grid row as a tile. The name only shows at rest when the model is
// reasonably sure; every guess is still there on hover.
import type { ResultRow } from '../api/types';
import { thumbUrl } from '../lib/thumb';
import { plantaeTier } from '../lib/plantae';
import { PhotoTile } from './PhotoTile';

const NAME_AT_REST = 0.3;

interface Props {
  row: ResultRow;
  siblings?: string[];
  viewerIds?: string[];
  pos?: number;
  marker?: string | null;
}

export function Card({ row, siblings, viewerIds, pos, marker }: Props) {
  const top = row.top_predictions[0];
  // Whole-photo names on photos that are probably not of plants are noise.
  const named = top && plantaeTier(row.taxon_scores?.Plantae) !== 'red' ? top : null;
  const date = row.captured_at
    ? new Date(row.captured_at).toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' })
    : row.original_file_name;
  return (
    <PhotoTile
      assetId={row.asset_id}
      src={thumbUrl(row.asset_id, 'thumbnail')}
      alt={named ? named.species : row.original_file_name}
      siblings={siblings}
      viewerIds={viewerIds}
      stack={row.near_dups?.length}
      pos={pos}
      marker={marker}
      label={
        named && named.score >= NAME_AT_REST ? (
          <span className="line-clamp-1 font-display text-[13.5px] italic">{named.species}</span>
        ) : undefined
      }
      caption={
        <>
          {named && <span className="line-clamp-2 font-display text-[14px] leading-tight italic">{named.species}</span>}
          <span className="mt-0.5 flex justify-between gap-2 text-[11.5px] text-white/85">
            <span className="truncate">{date}</span>
            {named && <span className="tabular-nums">{Math.round(named.score * 100)}%</span>}
          </span>
        </>
      }
    />
  );
}
