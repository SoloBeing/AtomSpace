import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import type { Navmesh } from '../scene/loader';
import { EYE_HEIGHT_M, NavmeshGuard, setEyeHeightFor } from './navmeshGuard';

// A 4 x 2 m floor split into two triangles, counter-clockwise from above.
const mesh: Navmesh = {
  format_version: 1,
  units: 'm',
  agent: { radius_m: 0.4, height_m: 1.7, max_climb_m: 0.2 },
  vertices: [[0, 0, 0], [0, 0, 2], [4, 0, 2], [4, 0, 0]],
  polygons: [{ v: [0, 1, 2] }, { v: [0, 2, 3] }],
};

describe('NavmeshGuard', () => {
  const guard = new NavmeshGuard(mesh);

  it('knows what is on the navmesh', () => {
    expect(guard.floorHeightAt(1, 1)).toBe(0);
    expect(guard.floorHeightAt(3.5, 0.5)).toBe(0);
    expect(guard.floorHeightAt(2, 1)).toBe(0); // on the edge shared by both triangles
    expect(guard.floorHeightAt(-0.1, 1)).toBeNull();
    expect(guard.floorHeightAt(1, 2.1)).toBeNull();
  });

  it('slides along the edge when a step would leave the navmesh', () => {
    const position = new THREE.Vector3(1, EYE_HEIGHT_M, 0.05);
    const diagonal = new THREE.Vector3(0.2, 0, -0.1);
    const moved = guard.tryMove(position, diagonal);
    expect(moved.x).toBeCloseTo(1.2); // the along-the-edge part of the step survives
    expect(moved.z).toBeCloseTo(0.05);
  });

  it('stops dead when walking straight into an edge', () => {
    const position = new THREE.Vector3(1, EYE_HEIGHT_M, 0.05);
    const moved = guard.tryMove(position, new THREE.Vector3(0, 0, -0.1));
    expect(moved.distanceTo(position)).toBeCloseTo(0);
  });

  it('stops dead in a corner', () => {
    const position = new THREE.Vector3(0.05, EYE_HEIGHT_M, 0.05);
    expect(guard.tryMove(position, new THREE.Vector3(-0.1, 0, -0.1)).toArray()).toEqual(position.toArray());
  });

  it('keeps the camera at eye height while walking', () => {
    const moved = guard.tryMove(new THREE.Vector3(1, 5, 1), new THREE.Vector3(0.5, 0, 0));
    expect(moved.toArray()).toEqual([1.5, EYE_HEIGHT_M, 1]);
  });

  it('snaps a point outside the navmesh to the nearest edge', () => {
    const near = guard.nearestPosition(5, 1);
    expect(near.x).toBeCloseTo(4);
    expect(near.y).toBeCloseTo(EYE_HEIGHT_M);
    expect(near.z).toBeCloseTo(1);
  });

  it('spawns on the navmesh', () => {
    const spawn = guard.spawnPosition();
    expect(guard.floorHeightAt(spawn.x, spawn.z)).toBe(0);
    expect(spawn.y).toBe(EYE_HEIGHT_M);
  });
});

describe('NavmeshGuard on a stepped floor', () => {
  // The same 4 x 2 m mesh, flat as far as its triangles go, over a grid with a 0.15 m step at x = 2.
  const guard = new NavmeshGuard(mesh, { at: (x) => (x < 2 ? 0 : 0.15) });

  it('takes heights from the grid, steps and all', () => {
    expect(guard.floorHeightAt(1.9, 1)).toBe(0);
    expect(guard.floorHeightAt(2.1, 1)).toBe(0.15);
    expect(guard.floorHeightAt(-0.1, 1)).toBeNull(); // still the navmesh that decides where you can walk
  });

  it('puts the camera at eye height above the step it stands on', () => {
    const moved = guard.tryMove(new THREE.Vector3(1.95, EYE_HEIGHT_M, 1), new THREE.Vector3(0.1, 0, 0));
    expect(moved.y).toBeCloseTo(0.15 + EYE_HEIGHT_M);
    expect(guard.nearestPosition(3, 5).y).toBeCloseTo(0.15 + EYE_HEIGHT_M);
  });
});

describe('eye height per room', () => {
  it('is 1.5 m in the Passage, 1.4 m in the Auditorium, 1.2 m elsewhere', () => {
    setEyeHeightFor('passage2fix-ma400');
    expect(EYE_HEIGHT_M).toBe(1.5);
    setEyeHeightFor('img7599');
    expect(EYE_HEIGHT_M).toBe(1.4);
    setEyeHeightFor('clite-ma400');
    expect(EYE_HEIGHT_M).toBe(1.2);
  });
});
