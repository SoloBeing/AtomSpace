import type { FloorHeights } from '../nav/floorHeights';
import { loadScene, loadWorlds, type Navmesh, type Poi } from './loader';

type XZ = [number, number];

/** A neighbour room's floor plan in this room's frame: here = R(angle) · there + t, on the floor (x, z). */
export interface Placement {
  cos: number;
  sin: number;
  tx: number;
  tz: number;
}

/** A room a portal leads to, placed on this room's map by the doors the two share. */
export interface LinkedRoom {
  scene: string;
  name: string;
  navmesh: Navmesh;
  /** Its stepped-floor heights, null on a flat floor (for routing in it). */
  floor: FloorHeights | null;
  pois: Poi[];
  topview: { url: string; bounds: [number, number, number, number] } | null;
  placement: Placement;
}

// Two doors this close together (in the neighbour room) can't fix which way it is turned.
const MIN_DOOR_SPREAD_M = 1;

/**
 * The turn and shift (no scale: both rooms are in metres) that best lay the neighbour's doors onto ours,
 * least squares. Null with fewer than two door pairs, or doors too close together to give a direction.
 */
export function fitDoors(pairs: { here: XZ; there: XZ }[]): Placement | null {
  if (pairs.length < 2) return null;
  const mean = (pick: (p: { here: XZ; there: XZ }) => XZ): XZ => [
    pairs.reduce((s, p) => s + pick(p)[0], 0) / pairs.length,
    pairs.reduce((s, p) => s + pick(p)[1], 0) / pairs.length,
  ];
  const [hx, hz] = mean((p) => p.here);
  const [ox, oz] = mean((p) => p.there);
  let dot = 0;
  let cross = 0;
  let spread = 0;
  for (const { here, there } of pairs) {
    const [ax, az] = [there[0] - ox, there[1] - oz];
    const [bx, bz] = [here[0] - hx, here[1] - hz];
    dot += ax * bx + az * bz;
    cross += ax * bz - az * bx;
    spread = Math.max(spread, Math.hypot(ax, az));
  }
  if (2 * spread < MIN_DOOR_SPREAD_M) return null;
  const angle = Math.atan2(cross, dot);
  const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
  return { cos, sin, tx: hx - (cos * ox - sin * oz), tz: hz - (sin * ox + cos * oz) };
}

/** A neighbour-room floor point in this room's frame. */
export function place(p: Placement, x: number, z: number): XZ {
  return [p.cos * x - p.sin * z + p.tx, p.sin * x + p.cos * z + p.tz];
}

/** The inverse of place: a point in this room's frame back into the neighbour room's own frame. */
export function unplace(p: Placement, x: number, z: number): XZ {
  const [dx, dz] = [x - p.tx, z - p.tz];
  return [p.cos * dx + p.sin * dz, -p.sin * dx + p.cos * dz];
}

/**
 * Every room this one has portals to with at least two door pairs, placed on this room's map. Rooms that fail
 * to load or can't be placed are left out; the map then just shows this room.
 */
export async function loadLinkedRooms(sceneName: string, pois: Poi[]): Promise<LinkedRoom[]> {
  const scenes = [...new Set(pois.flatMap((poi) => (poi.portal ? [poi.portal.scene] : [])))].filter((s) => s !== sceneName);
  if (scenes.length === 0) return [];
  const names = new Map((await loadWorlds().catch(() => [])).map((w) => [w.scene, w.name]));
  const rooms = await Promise.all(
    scenes.map(async (scene): Promise<LinkedRoom | null> => {
      try {
        const other = await loadScene(scene);
        if (!other.navmesh) return null;
        const pairs = pois.flatMap((door) => {
          if (door.portal?.scene !== scene) return [];
          const arrive = other.pois.find((poi) => poi.id === door.portal!.arrive);
          return arrive ? [{ here: [door.position[0], door.position[2]] as XZ, there: [arrive.position[0], arrive.position[2]] as XZ }] : [];
        });
        const placement = fitDoors(pairs);
        if (!placement) return null;
        const plan = other.manifest.topview;
        return {
          scene,
          name: names.get(scene) ?? scene,
          navmesh: other.navmesh,
          floor: other.floor,
          pois: other.pois,
          topview: plan ? { url: `${other.baseUrl}/${plan.file}`, bounds: plan.bounds_xz } : null,
          placement,
        };
      } catch {
        return null;
      }
    }),
  );
  return rooms.filter((r): r is LinkedRoom => r !== null);
}
