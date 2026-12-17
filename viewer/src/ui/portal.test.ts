import { describe, expect, it } from 'vitest';
import type { Poi } from '../scene/loader';
import { nearestDoor, portalInReach, portalUrl } from './portal';

const poi = (id: string, x: number, z: number, portal?: Poi['portal']): Poi => ({
  id,
  name: id,
  position: [x, 1.2, z],
  source: 'manual',
  ...(portal && { portal }),
});

describe('portals', () => {
  const door = poi('door', 0, 0, { scene: 'arkit-1', arrive: 'back-door' });
  const farDoor = poi('far-door', 5, 0, { scene: 'arkit-2' });
  const tv = poi('tv', 0.2, 0);

  it('offers the nearest doorway within reach, ignoring plain POIs', () => {
    expect(portalInReach([tv, door, farDoor], 0.5, 0.5)).toBe(door);
    expect(portalInReach([tv, door, farDoor], 2.5, 0)).toBeNull(); // 2.5 m from both
    expect(portalInReach([tv], 0.2, 0)).toBeNull();
  });

  it('links to the target scene and arrival point, keeping admin mode', () => {
    expect(portalUrl(door, new URLSearchParams('scene=clite'))).toBe('?scene=arkit-1&via=1&arrive=back-door');
    expect(portalUrl(farDoor, new URLSearchParams('scene=clite&admin'))).toBe('?scene=arkit-2&via=1&admin=');
    expect(new URLSearchParams(portalUrl(farDoor, new URLSearchParams('admin'))).has('admin')).toBe(true);
  });
});

describe('routing on through a doorway', () => {
  const a = poi('a', 0, 0, { scene: 'passage', arrive: 'exit-1' });
  const b = poi('b', 9, 0, { scene: 'passage', arrive: 'exit-2' });
  const c = poi('c', 1, 0, { scene: 'lab' });

  it('picks the door to that room with the shortest walk', () => {
    const walk = (d: Poi) => ({ a: 12, b: 4, c: 1 })[d.id as 'a' | 'b' | 'c'];
    expect(nearestDoor([a, b, c], 'passage', walk)).toBe(b);
    expect(nearestDoor([a, b, c], 'passage', () => Infinity)).toBe(a); // no route anywhere: still a door
    expect(nearestDoor([c], 'passage', walk)).toBeNull();
  });

  it('carries the goal through the portal link', () => {
    expect(portalUrl(a, new URLSearchParams('scene=img7599'), 'elevator-1')).toBe(
      '?scene=passage&via=1&arrive=exit-1&goto=elevator-1',
    );
    expect(portalUrl(a, new URLSearchParams(), 'elevator-1', true)).toBe('?scene=passage&via=1&arrive=exit-1&goto=elevator-1&walk=1');
  });
});
