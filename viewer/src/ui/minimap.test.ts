import { describe, expect, it } from 'vitest';
import { fitMap } from './minimap';

describe('fitMap', () => {
  // A 4 m (x) by 2 m (z) floor in a 100 px map with 10 px margins: 20 px per metre.
  const toMap = fitMap([[-2, 0, 1], [2, 0, 1], [2, 0, 3], [-2, 0, 3]], 100, 10);

  it('fits the longer side between the margins', () => {
    expect(toMap(-2, 2)[0]).toBeCloseTo(10);
    expect(toMap(2, 2)[0]).toBeCloseTo(90);
  });

  it('keeps the aspect and centres the shorter side', () => {
    expect(toMap(0, 1)[1]).toBeCloseTo(30);
    expect(toMap(0, 3)[1]).toBeCloseTo(70);
  });

  it('draws north-up: further along -z is higher on the map', () => {
    expect(toMap(0, 1)[1]).toBeLessThan(toMap(0, 3)[1]);
  });
});
