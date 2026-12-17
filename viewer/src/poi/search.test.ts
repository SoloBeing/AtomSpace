import { describe, expect, it } from 'vitest';
import type { Poi } from '../scene/loader';
import { createPoiSearch } from './search';

const poi = (id: string, name: string): Poi => ({ id, name, position: [0, 0, 0], source: 'manual' });

describe('search across linked rooms', () => {
  it('finds a POI in a linked room and says which room', () => {
    const search = createPoiSearch([poi('stage', 'Stage')], [{ scene: 'passage', name: 'Passage', pois: [poi('elevator-1', 'Elevator 1')] }]);
    const [hit] = search('elevator');
    expect(hit.id).toBe('elevator-1');
    expect(hit.room).toEqual({ scene: 'passage', name: 'Passage' });
    expect(search('stage')[0].room).toBeUndefined();
  });
});
