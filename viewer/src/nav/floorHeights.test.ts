import { describe, expect, it } from 'vitest';
import { floorHeightsFromCentimetres } from './floorHeights';

describe('floorHeightsFromCentimetres', () => {
  const grid = { file: 'floor.bin', origin_xz: [1, 2] as [number, number], cell_m: 0.5, width: 3, height: 2 };
  const floor = floorHeightsFromCentimetres(Int16Array.from([0, 15, 30, -2, 150, 300]), grid);

  it('reads each cell, rows along z and columns along x', () => {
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

  it('refuses a grid of the wrong size', () => {
    expect(() => floorHeightsFromCentimetres(new Int16Array(5), grid)).toThrow();
  });
});
