import type { Navmesh } from '../scene/loader';

/** Exact floor height under a point on a stepped or tiered floor, from the pipeline's height grid. */
export interface FloorHeights {
  /** Floor y at (x, z), or null off the grid. */
  at(x: number, z: number): number | null;
}

type Floor = NonNullable<Navmesh['floor']>;

/**
 * Reads the grid from RGBA pixels: height in cm + 32768 as 16 bits, red the low byte, green the high
 * byte; pixel (column c, row r) is the cell from origin_xz + (c, r) * cell_m.
 */
export function floorHeightsFromPixels(pixels: { width: number; height: number; data: ArrayLike<number> }, floor: Floor): FloorHeights {
  const { width, height, data } = pixels;
  const heights = new Float32Array(width * height);
  for (let i = 0; i < heights.length; i++) heights[i] = (data[4 * i] + 256 * data[4 * i + 1] - 32768) / 100;
  const [x0, z0] = floor.origin_xz;
  return {
    at(x, z) {
      const col = Math.floor((x - x0) / floor.cell_m);
      const row = Math.floor((z - z0) / floor.cell_m);
      return col < 0 || row < 0 || col >= width || row >= height ? null : heights[row * width + col];
    },
  };
}

export async function loadFloorHeights(url: string, floor: Floor): Promise<FloorHeights> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText} for ${url}`);
  // The bytes are numbers, not colours: no colour management, no premultiplied alpha.
  // Typed here: the dev server sends it as application/octet-stream.
  const png = new Blob([await res.arrayBuffer()], { type: 'image/png' });
  const bitmap = await createImageBitmap(png, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const context = canvas.getContext('2d')!;
  context.drawImage(bitmap, 0, 0);
  return floorHeightsFromPixels(context.getImageData(0, 0, bitmap.width, bitmap.height), floor);
}
