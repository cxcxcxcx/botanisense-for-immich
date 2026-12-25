// The photos before and after the open one, along the bottom of the viewer.
import { thumbUrl } from '../lib/thumb';

const STEP = 58; // tile + gap, px
const AROUND = 16;

export function Filmstrip({ ids, index, onPick }: { ids: string[]; index: number; onPick: (id: string) => void }) {
  const from = Math.max(0, index - AROUND);
  return (
    <div className="relative h-full overflow-hidden" aria-label="Photos in this list">
      <div className="absolute top-0 left-1/2 h-full transition-transform duration-200 ease-out" style={{ transform: `translateX(${-index * STEP - STEP / 2}px)` }}>
        {ids.slice(from, index + AROUND + 1).map((id, k) => {
          const i = from + k;
          const on = i === index;
          return (
            <button
              key={id}
              type="button"
              tabIndex={-1}
              onClick={() => onPick(id)}
              aria-label={`Photo ${i + 1}`}
              aria-current={on}
              className={`absolute top-1/2 h-[54px] w-[54px] -translate-y-1/2 overflow-hidden rounded-md transition-opacity ${on ? 'opacity-100 ring-2 ring-white' : 'opacity-55 hover:opacity-100'}`}
              style={{ left: i * STEP + 2 }}
            >
              <img src={thumbUrl(id)} alt="" draggable={false} className="h-full w-full object-cover" />
            </button>
          );
        })}
      </div>
    </div>
  );
}
