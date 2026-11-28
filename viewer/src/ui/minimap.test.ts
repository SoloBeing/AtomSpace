import { describe, expect, it } from 'vitest';
import { centredOn } from './minimap';

describe('centredOn', () => {
  // You stand at (3, -2) on a 100 px map at 10 px per metre.
  const toMap = centredOn(3, -2, 10, 100);

  it('puts you in the middle', () => {
    expect(toMap(3, -2)).toEqual([50, 50]);
  });

  it('draws north-up: a metre further along -z is 10 px higher', () => {
    expect(toMap(3, -3)).toEqual([50, 40]);
  });

  it('draws east to the right: a metre along +x is 10 px right', () => {
    expect(toMap(4, -2)).toEqual([60, 50]);
  });
});
