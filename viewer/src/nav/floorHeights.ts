import type { Navmesh } from '../scene/loader';

/** Exact floor height under a point on a stepped or tiered floor, from the pipeline's height grid. */
export interface FloorHeights {
  /** Floor y at (x, z), or null off the grid. */
  at(x: number, z: number): number | null;
}

type Floor = NonNullable<Navmesh['floor']>;

/** Value (column c, row r) of `centimetres` is the cell from origin_xz + (c, r) * cell_m. */
export function floorHeightsFromCentimetres(centimetres: Int16Array, floor: Floor): FloorHeights {
  const { width, height, cell_m } = floor;
  if (centimetres.length !== width * height) throw new Error(`Floor grid has ${centimetres.length} cells, expected ${width} x ${height}`);
  const [x0, z0] = floor.origin_xz;
  return {
    at(x, z) {
      const col = Math.floor((x - x0) / cell_m);
      const row = Math.floor((z - z0) / cell_m);
      return col < 0 || row < 0 || col >= width || row >= height ? null : centimetres[row * width + col] / 100;
    },
  };
}

/** Raw little-endian int16, read as bytes: no image decoding, so no browser can alter it. */
export async function loadFloorHeights(url: string, floor: Floor): Promise<FloorHeights> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText} for ${url}`);
  const bytes = new DataView(await res.arrayBuffer());
  const centimetres = new Int16Array(bytes.byteLength / 2);
  for (let i = 0; i < centimetres.length; i++) centimetres[i] = bytes.getInt16(2 * i, true);
  return floorHeightsFromCentimetres(centimetres, floor);
}
