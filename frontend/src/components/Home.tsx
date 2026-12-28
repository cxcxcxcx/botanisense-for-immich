// Browse landing page: season + "around this day" on top, the full plant
// list below. Remembers its scroll position, so Back returns to the tile
// you came from.
import { useLayoutEffect } from 'react';
import { useFilters, type Filters } from '../state/AppContext';
import { useUrlFilters } from '../hooks/useUrlFilters';
import { navigate } from '../hooks/useRoute';
import { HomeHighlights } from './HomeHighlights';
import { PlantAtlas } from './PlantAtlas';

let savedScroll = 0;

export function Home() {
  const filters = useFilters();
  const setFilters = useUrlFilters();

  useLayoutEffect(() => {
    window.scrollTo(0, savedScroll);
    const onScroll = () => { savedScroll = window.scrollY; };
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  const open = (patch: Partial<Filters>) => {
    setFilters(patch);
    navigate('browse-content');
  };

  return (
    <>
      {!filters.q.trim() && (
        <HomeHighlights
          onOpenPlant={id => open({ group_by: 'cluster', cluster_id: id, page: 0 })}
        />
      )}
      <PlantAtlas
        onOpen={open}
        onOpenAll={() => open({ cluster_id: undefined, supergroup: undefined, species: undefined, genus: undefined, family: undefined, page: 0 })}
      />
    </>
  );
}
