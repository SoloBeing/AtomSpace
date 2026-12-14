import type { Vec3 } from '../scene/loader';

/** Moves `metres` along a route from its first point: returns the route left, starting at the point reached. */
export function walkAlong(path: Vec3[], metres: number): Vec3[] {
  let left = metres;
  for (let i = 1; i < path.length; i++) {
    const [a, b] = [path[i - 1], path[i]];
    const length = Math.hypot(b[0] - a[0], b[2] - a[2]); // floor distance: a riser costs nothing, or the walk stalls on it
    if (left < length) {
      const t = left / length;
      const reached: Vec3 = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
      return [reached, ...path.slice(i)];
    }
    left -= length;
  }
  return [path[path.length - 1]];
}

/** Camera yaw (three.js, 0 looks down -z) that faces from a to b on the floor; null if they're on top of each other. */
export function yawTowards(a: Vec3, b: Vec3): number | null {
  const [dx, dz] = [b[0] - a[0], b[2] - a[2]];
  return dx * dx + dz * dz < 1e-12 ? null : Math.atan2(-dx, -dz);
}

/** How far apart two yaws are, the short way round: 0 to π. */
export function yawGap(a: number, b: number): number {
  return Math.abs(Math.atan2(Math.sin(a - b), Math.cos(a - b)));
}
