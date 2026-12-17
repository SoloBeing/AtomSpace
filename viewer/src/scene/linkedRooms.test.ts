import { describe, expect, it } from 'vitest';
import { fitDoors, place, unplace } from './linkedRooms';

describe('fitDoors', () => {
  it('recovers a turn and shift from two door pairs', () => {
    // The neighbour's frame is turned 90° and shifted by (10, -2).
    const turn = (x: number, z: number): [number, number] => [-z + 10, x - 2];
    const there: [number, number][] = [
      [0, 0],
      [4, 1],
    ];
    const placement = fitDoors(there.map((t) => ({ here: turn(...t), there: t })))!;
    expect(placement).not.toBeNull();
    for (const p of [
      [0, 0],
      [3, -5],
      [-2, 7],
    ] as [number, number][]) {
      const [x, z] = place(placement, ...p);
      const [ex, ez] = turn(...p);
      expect(x).toBeCloseTo(ex);
      expect(z).toBeCloseTo(ez);
    }
  });

  it('splits a mismatch between the doors instead of matching one exactly', () => {
    const placement = fitDoors([
      { here: [0, 0], there: [0, 0] },
      { here: [4.2, 0], there: [4, 0] }, // the second door is 20 cm further apart on this side
    ])!;
    expect(place(placement, 0, 0)[0]).toBeCloseTo(0.1);
    expect(place(placement, 4, 0)[0]).toBeCloseTo(4.1);
  });

  it('needs two doors far enough apart', () => {
    expect(fitDoors([{ here: [0, 0], there: [1, 1] }])).toBeNull();
    expect(
      fitDoors([
        { here: [0, 0], there: [0, 0] },
        { here: [0.3, 0], there: [0.3, 0] },
      ]),
    ).toBeNull();
  });

  it('unplace undoes place', () => {
    const p = fitDoors([
      { here: [1, 2], there: [0, 0] },
      { here: [1, 5], there: [3, 0] },
    ])!;
    const [x, z] = place(p, 1.5, -2);
    const [bx, bz] = unplace(p, x, z);
    expect(bx).toBeCloseTo(1.5);
    expect(bz).toBeCloseTo(-2);
  });
});
