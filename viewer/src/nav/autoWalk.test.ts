import { describe, expect, it } from 'vitest';
import type { Vec3 } from '../scene/loader';
import { walkAlong, yawGap, yawTowards } from './autoWalk';

const path: Vec3[] = [
  [0, 0, 0],
  [2, 0, 0],
  [2, 0, 3],
];

describe('walkAlong', () => {
  it('stops partway along the first leg', () => {
    expect(walkAlong(path, 0.5)).toEqual([[0.5, 0, 0], [2, 0, 0], [2, 0, 3]]);
  });

  it('carries over a corner', () => {
    expect(walkAlong(path, 3)).toEqual([[2, 0, 1], [2, 0, 3]]);
  });

  it('ends on the last point however far it walks', () => {
    expect(walkAlong(path, 99)).toEqual([[2, 0, 3]]);
  });

  it('gets past a riser while moving only along the floor', () => {
    // The walker's feet stay at the lower height until they are over the step.
    const stair: Vec3[] = [[0, 0, 0], [1, 0, 0], [1, 0.15, 0], [2, 0.15, 0]];
    expect(walkAlong(stair, 1.25)).toEqual([[1.25, 0.15, 0], [2, 0.15, 0]]);
    expect(walkAlong([[1, 0, 0], ...stair.slice(2)], 0.25)).toEqual([[1.25, 0.15, 0], [2, 0.15, 0]]);
  });

  it('walking nothing keeps the route', () => {
    expect(walkAlong(path, 0)).toEqual(path);
  });
});

describe('yawTowards', () => {
  it('faces -z at 0 and +x at -90°', () => {
    expect(yawTowards([0, 0, 0], [0, 0, -1])).toBeCloseTo(0);
    expect(yawTowards([0, 0, 0], [1, 0, 0])).toBeCloseTo(-Math.PI / 2);
  });

  it('has no direction for a zero step', () => {
    expect(yawTowards([1, 0, 1], [1, 0.3, 1])).toBeNull();
  });
});

describe('yawGap', () => {
  it('goes the short way round', () => {
    expect(yawGap(3, -3)).toBeCloseTo(2 * Math.PI - 6);
    expect(yawGap(0, Math.PI)).toBeCloseTo(Math.PI);
    expect(yawGap(-0.5, 0.5)).toBeCloseTo(1);
  });
});
