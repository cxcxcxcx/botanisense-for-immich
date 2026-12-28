// The two browse pages share one set of filters: Plants (the plant list and
// the photos of one plant) and Photos (no plant picked). Used by the tabs
// and the keyboard shortcuts, so both always do the same.
import { useApp } from '../state/AppContext';
import { NO_SUBSET, useUrlFilters } from './useUrlFilters';
import { navigate, type View } from './useRoute';

export type Page = 'plants' | 'photos' | 'map' | 'botanisense' | 'run';

export function usePageNav(view: View) {
  const f = useApp().state.filters;
  const setFilters = useUrlFilters();
  const isPlace = f.near_lat != null;
  const isPlant = !isPlace && (f.cluster_id != null || f.supergroup != null || !!f.species || !!f.genus || !!f.family);

  const page: Page =
    view === 'browse-list' ? 'plants'
    : view !== 'browse-content' ? view
    : isPlace ? 'map' // its Back button leads there too
    : isPlant ? 'plants'
    : 'photos';

  const toTop = () => window.scrollTo({ top: 0, behavior: 'smooth' });

  /** The plant list; from another page, first back to the plant left open. */
  const goPlants = () => {
    if (view === 'browse-list') return toTop();
    if (isPlant && view !== 'browse-content') return navigate('browse-content');
    setFilters({ ...NO_SUBSET, page: 0 }, 'browse-list');
  };

  /** Photos of the whole library, whatever plant or place was open. */
  const goPhotos = () => {
    if (page === 'photos') return toTop();
    setFilters({ ...NO_SUBSET, q: '', page: 0 }, 'browse-content');
  };

  return { page, goPlants, goPhotos };
}
