// FilterModal — bottom-sheet on mobile, centered card on `sm:` and up.
// Opened by the Filter button above the photo grid: which photos to show,
// and with or without people. Nothing changes until Apply.

import { useEffect, useState } from 'react';
import { useFilters } from '../state/AppContext';
import { useUrlFilters } from '../hooks/useUrlFilters';
import type { Filters } from '../state/AppContext';
import { useCloseWatcher } from '../hooks/useCloseWatcher';

interface Props {
  open: boolean;
  onClose: () => void;
}

// One choice in the dialog, two filters underneath (`plantae` picks a tier,
// `include_non_plants` lifts the plants-only default).
type Show = 'default' | 'everything' | NonNullable<Filters['plantae']>;
const SHOW_OPTS: Array<{ v: Show; label: string; dotClass: string; title: string }> = [
  { v: 'default',    label: 'Plants',              dotClass: 'bg-fg-2',                    title: 'Photos with a plant, including ones the model is not sure about' },
  { v: 'plant',      label: 'Clear plants only',   dotClass: 'tier-dot tier-dot-green',    title: 'The model is at least 60% sure there is a plant' },
  { v: 'uncertain',  label: 'Possible plants',     dotClass: 'tier-dot tier-dot-yellow',   title: 'The model is 35% to 60% sure there is a plant' },
  { v: 'non_plant',  label: 'No plants',           dotClass: 'tier-dot tier-dot-red',      title: 'The model is less than 35% sure there is a plant' },
  { v: 'everything', label: 'Everything scanned',  dotClass: 'bg-fg-2',                    title: 'Every scanned photo, with or without a plant' },
];
const showOf = (f: Filters): Show => f.plantae ?? (f.include_non_plants ? 'everything' : 'default');

const PERSON_OPTS: Array<{ v: Filters['has_person']; label: string; title: string }> = [
  { v: undefined, label: 'Any',            title: 'With or without people' },
  { v: 1,         label: 'With people',    title: 'Only photos where a person was found' },
  { v: 0,         label: 'Without people', title: 'Only photos checked and found to have no person' },
];

export function FilterModal({ open, onClose }: Props) {
  const filters = useFilters();
  const setFilters = useUrlFilters();

  // Local draft state — only committed on Apply. Lets the user tweak
  // multiple dimensions and review before committing, and makes
  // "Clear all" trivially revertible.
  const [show, setShow] = useState<Show>(showOf(filters));
  const [hasPerson, setHasPerson] = useState<Filters['has_person']>(filters.has_person);

  // Sync from outside whenever the modal opens (in case the URL
  // changed via back/forward or another component).
  useEffect(() => {
    if (open) {
      setShow(showOf(filters));
      setHasPerson(filters.has_person);
    }
  }, [open, filters]);

  useCloseWatcher(open, onClose);

  if (!open) return null;

  const handleClearAll = () => {
    setShow('default');
    setHasPerson(undefined);
  };

  const handleApply = () => {
    setFilters({
      plantae: show === 'default' || show === 'everything' ? undefined : show,
      has_person: hasPerson,
      include_non_plants: show === 'everything' || undefined,
      page: 0,
    });
    onClose();
  };

  return (
    <div className="filter-modal-overlay" role="dialog" aria-modal="true" aria-label="Filters">
      <div
        className="filter-modal-backdrop"
        onClick={onClose}
        aria-hidden="true"
      />
      <div className="filter-modal-card">
        <div className="filter-modal-header">
          <h3 className="filter-modal-title">
            <FilterIcon />
            Filters
          </h3>
          <button
            type="button"
            onClick={onClose}
            className="filter-modal-close"
            aria-label="Close filters"
          >
            <CloseIcon />
          </button>
        </div>

        <div className="filter-modal-body">
          <div className="filter-modal-section">
            <label className="filter-modal-section-label">Show</label>
            <div className="filter-modal-chips">
              {SHOW_OPTS.map(opt => (
                <button
                  key={opt.label}
                  type="button"
                  onClick={() => setShow(opt.v)}
                  className={show === opt.v ? 'modal-chip modal-chip-active' : 'modal-chip modal-chip-inactive'}
                  title={opt.title}
                >
                  <span className={opt.dotClass} aria-hidden="true" style={{ width: 6, height: 6, borderRadius: 9999 }} />
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          <div className="filter-modal-section">
            <label className="filter-modal-section-label">People</label>
            <div className="filter-modal-chips">
              {PERSON_OPTS.map(opt => (
                <button
                  key={opt.label}
                  type="button"
                  onClick={() => setHasPerson(opt.v)}
                  className={hasPerson === opt.v ? 'modal-chip modal-chip-active' : 'modal-chip modal-chip-inactive'}
                  title={opt.title}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="filter-modal-footer">
          <button
            type="button"
            onClick={handleClearAll}
            className="filter-modal-clear"
          >
            Clear all
          </button>
          <button
            type="button"
            onClick={handleApply}
            className="filter-modal-apply"
          >
            Apply
          </button>
        </div>
      </div>
    </div>
  );
}

function FilterIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="text-accent" aria-hidden="true">
      <polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3" />
    </svg>
  );
}

function CloseIcon() {
  return (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <line x1="18" y1="6" x2="6" y2="18" />
      <line x1="6" y1="6" x2="18" y2="18" />
    </svg>
  );
}