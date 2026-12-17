import type { Vec3 } from '../scene/loader';
import { routeLength } from './pathfinder';

/** Finds a walking route inside one room; both ends and the result in one shared frame. */
export type FindPath = (from: Vec3, to: Vec3) => Vec3[] | null;

/**
 * The shortest route from `from` (in room `here`) to `goal` (in room `there`) through one of `doors`: walk to the
 * door on this side, then on from its other side (`arrive`). Null if no door gives a route on both sides.
 */
export function crossRoute(
  from: Vec3,
  goal: Vec3,
  here: FindPath,
  there: FindPath,
  doors: { door: Vec3; arrive: Vec3 }[],
): Vec3[] | null {
  let best: Vec3[] | null = null;
  for (const { door, arrive } of doors) {
    const toDoor = here(from, door);
    const onward = toDoor && there(arrive, goal);
    if (!toDoor || !onward) continue;
    const route = [...toDoor, ...onward];
    if (!best || routeLength(route) < routeLength(best)) best = route;
  }
  return best;
}
