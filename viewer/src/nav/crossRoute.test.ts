import { describe, expect, it } from 'vitest';
import type { Vec3 } from '../scene/loader';
import { crossRoute, type FindPath } from './crossRoute';

const straight: FindPath = (a, b) => [a, b];
const nowhere: FindPath = () => null;

describe('crossRoute', () => {
  const from: Vec3 = [0, 0, 0];
  const goal: Vec3 = [10, 0, 0];
  const near = { door: [4, 0, 0] as Vec3, arrive: [5, 0, 0] as Vec3 };
  const far = { door: [0, 0, 8] as Vec3, arrive: [1, 0, 8] as Vec3 };

  it('walks to the door, then on from its other side', () => {
    expect(crossRoute(from, goal, straight, straight, [near])).toEqual([from, near.door, near.arrive, goal]);
  });

  it('takes the door with the shorter whole route', () => {
    expect(crossRoute(from, goal, straight, straight, [far, near])).toEqual([from, near.door, near.arrive, goal]);
  });

  it('skips a door with no route on either side', () => {
    const noFarSide: FindPath = (a, b) => (a === near.arrive ? null : [a, b]);
    expect(crossRoute(from, goal, straight, noFarSide, [near, far])).toEqual([from, far.door, far.arrive, goal]);
    expect(crossRoute(from, goal, nowhere, straight, [near])).toBeNull();
  });
});
