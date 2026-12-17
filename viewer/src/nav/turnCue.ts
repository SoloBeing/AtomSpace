import type { Vec3 } from '../scene/loader';
import { formatDistance } from '../ui/routeStatus';
import { routeLength } from './pathfinder';

const TURN_RAD = Math.PI / 6; // bends gentler than 30° are still "straight on"
const NOW_M = 1;

/**
 * What to do next along `path` (starting where you stand): "Turn left in 3.0 m", or "Straight on 6.0 m" with no
 * real bend left. `scale` turns path units into real metres. Left/right are as seen walking (-z ahead, -x left).
 */
export function turnCue(path: Vec3[], scale = 1): string {
  let walked = 0;
  for (let i = 1; i < path.length - 1; i++) {
    const [ax, az] = [path[i][0] - path[i - 1][0], path[i][2] - path[i - 1][2]];
    const [bx, bz] = [path[i + 1][0] - path[i][0], path[i + 1][2] - path[i][2]];
    walked += Math.hypot(ax, az) * scale;
    const turn = Math.atan2(az * bx - ax * bz, ax * bx + az * bz);
    if (Math.abs(turn) > TURN_RAD) {
      return `Turn ${turn > 0 ? 'left' : 'right'} ${walked < NOW_M ? 'now' : `in ${formatDistance(walked)}`}`;
    }
  }
  return `Straight on ${formatDistance(routeLength(path) * scale)}`;
}
