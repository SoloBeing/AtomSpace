import { describe, expect, it } from 'vitest';
import { floorHeightsFromPixels } from './floorHeights';

/** RGBA pixels the way the pipeline writes heights: cm + 32768, red the low byte, green the high byte. */
function pixels(heightsCm: number[][]) {
  const data: number[] = [];
  for (const row of heightsCm) for (const cm of row) data.push((cm + 32768) & 255, (cm + 32768) >> 8, 0, 255);
  return { width: heightsCm[0].length, height: heightsCm.length, data };
}

describe('floorHeightsFromPixels', () => {
  const floor = floorHeightsFromPixels(pixels([[0, 15, 30], [-2, 150, 300]]), { file: 'floor.png', origin_xz: [1, 2], cell_m: 0.5 });

  it('reads each cell from its pixel, rows along z and columns along x', () => {
    expect(floor.at(1.1, 2.1)).toBeCloseTo(0);
    expect(floor.at(1.6, 2.1)).toBeCloseTo(0.15);
    expect(floor.at(2.4, 2.1)).toBeCloseTo(0.3);
    expect(floor.at(1.1, 2.6)).toBeCloseTo(-0.02);
    expect(floor.at(2.4, 2.9)).toBeCloseTo(3);
  });

  it('is null off the grid', () => {
    expect(floor.at(0.9, 2.1)).toBeNull();
    expect(floor.at(2.6, 2.1)).toBeNull();
    expect(floor.at(1.1, 3.1)).toBeNull();
  });
});
