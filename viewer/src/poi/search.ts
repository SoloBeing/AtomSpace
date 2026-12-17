import Fuse from 'fuse.js';
import type { Poi } from '../scene/loader';

/** A search result; `room` is set when the POI is in a linked room, reached through a doorway. */
export type Found = Poi & { room?: { scene: string; name: string } };

export type PoiSearch = (query: string, limit?: number) => Found[];

/** Searches this room's POIs and those of the linked rooms (`rooms`), this room's first on a tie. */
export function createPoiSearch(pois: Poi[], rooms: { scene: string; name: string; pois: Poi[] }[] = []): PoiSearch {
  const all: Found[] = [...pois, ...rooms.flatMap((r) => r.pois.map((poi) => ({ ...poi, room: { scene: r.scene, name: r.name } })))];
  const fuse = new Fuse(all, {
    keys: [
      { name: 'name', weight: 3 },
      { name: 'aliases', weight: 2 },
      { name: 'category', weight: 1 },
    ],
    threshold: 0.35,
    ignoreLocation: true,
  });
  return (query, limit = 8) => {
    const q = query.trim();
    return q ? fuse.search(q, { limit }).map((r) => r.item) : [];
  };
}
