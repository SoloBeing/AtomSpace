import type * as THREE from 'three';
import type { Navmesh, Poi, Vec3 } from '../scene/loader';

/** The room seen from above and the floor area it covers, [min_x, min_z, max_x, max_z]. */
export type Topview = { url: string; bounds: [number, number, number, number] };

const SIZE_PX = 180;
const VIEW_M = 10; // how much of the room the circle shows across
const PX_PER_M = SIZE_PX / VIEW_M;
const MARGIN_M = 1; // room around the plan so the edge of the map isn't the edge of the room
const FLOOR = 'rgba(122, 184, 255, 0.35)';
const POI = '#ffd166';
const DOORWAY = '#7ae582';
const ROUTE = '#ff8a3d'; // orange stands out against the map's blue walkable floor
const YOU = '#ffffff';

/** Maps floor (x, z) to map pixels with (cx, cz) in the middle of a `size` map, north-up (-z is up). */
export function centredOn(cx: number, cz: number, pxPerM: number, size: number) {
  return (x: number, z: number): [number, number] => [size / 2 + (x - cx) * pxPerM, size / 2 + (z - cz) * pxPerM];
}

export interface Minimap {
  /** Redraws centred on the camera, the arrow pointing where it looks. Call once per frame. */
  draw(camera: THREE.Camera): void;
  route(points: Vec3[] | null): void;
  setPois(pois: Poi[]): void;
}

/** Round map in a corner that follows you: the room from above, the walkable floor, POIs and the current route. */
export function mountMinimap(
  container: HTMLElement,
  navmesh: Navmesh,
  pois: Poi[],
  touch: boolean,
  topview: Topview | null,
): Minimap {
  const ratio = window.devicePixelRatio || 1;
  const canvas = document.createElement('canvas');
  canvas.className = touch ? 'minimap touch' : 'minimap';
  canvas.width = canvas.height = SIZE_PX * ratio;
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', 'Map of the area around you');
  container.append(canvas);
  const ctx = canvas.getContext('2d')!;

  // The whole room, drawn once at map scale onto its own canvas; each frame shows the part around you.
  let [minX, minZ, maxX, maxZ] = topview ? topview.bounds : [Infinity, Infinity, -Infinity, -Infinity];
  for (const [x, , z] of navmesh.vertices) {
    minX = Math.min(minX, x);
    minZ = Math.min(minZ, z);
    maxX = Math.max(maxX, x);
    maxZ = Math.max(maxZ, z);
  }
  minX -= MARGIN_M;
  minZ -= MARGIN_M;
  const baseW = (maxX + MARGIN_M - minX) * PX_PER_M;
  const baseH = (maxZ + MARGIN_M - minZ) * PX_PER_M;
  const toBase = (x: number, z: number): [number, number] => [(x - minX) * PX_PER_M, (z - minZ) * PX_PER_M];
  const base = document.createElement('canvas');
  base.width = Math.ceil(baseW * ratio);
  base.height = Math.ceil(baseH * ratio);
  const plan = new Image(); // drawn under the floor once it arrives; a missing one just leaves it out

  let currentPois = pois;
  const drawBase = (list: Poi[]) => {
    currentPois = list;
    const b = base.getContext('2d')!;
    b.setTransform(ratio, 0, 0, ratio, 0, 0);
    b.clearRect(0, 0, baseW, baseH);
    if (topview && plan.complete && plan.naturalWidth > 0) {
      const [x0, y0] = toBase(topview.bounds[0], topview.bounds[1]);
      const [x1, y1] = toBase(topview.bounds[2], topview.bounds[3]);
      b.imageSmoothingEnabled = false; // keep the plan's flat colours crisp
      b.drawImage(plan, x0, y0, x1 - x0, y1 - y0);
    }
    b.fillStyle = FLOOR;
    b.beginPath();
    for (const { v } of navmesh.polygons) {
      v.forEach((i, k) => {
        const [px, py] = toBase(navmesh.vertices[i][0], navmesh.vertices[i][2]);
        if (k === 0) b.moveTo(px, py);
        else b.lineTo(px, py);
      });
      b.closePath();
    }
    b.fill();
    for (const poi of list) {
      const [px, py] = toBase(poi.position[0], poi.position[2]);
      b.fillStyle = poi.portal ? DOORWAY : POI;
      b.beginPath();
      b.arc(px, py, 4, 0, Math.PI * 2);
      b.fill();
    }
  };
  drawBase(pois);
  if (topview) {
    plan.onload = () => drawBase(currentPois);
    plan.src = topview.url;
  }

  let path: Vec3[] | null = null;
  return {
    draw(camera) {
      const { x, z } = camera.position;
      const toMap = centredOn(x, z, PX_PER_M, SIZE_PX);
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      ctx.save();
      ctx.beginPath();
      ctx.arc(SIZE_PX / 2, SIZE_PX / 2, SIZE_PX / 2, 0, Math.PI * 2);
      ctx.clip();
      const [ox, oy] = toMap(minX, minZ);
      ctx.drawImage(base, ox, oy, baseW, baseH);
      if (path && path.length > 1) {
        ctx.strokeStyle = ROUTE;
        ctx.lineWidth = 3;
        ctx.lineJoin = ctx.lineCap = 'round';
        ctx.beginPath();
        path.forEach(([px, , pz], k) => {
          const [mx, my] = toMap(px, pz);
          if (k === 0) ctx.moveTo(mx, my);
          else ctx.lineTo(mx, my);
        });
        ctx.stroke();
      }
      ctx.restore();
      const m = camera.matrixWorld.elements; // the camera looks down its -Z column
      ctx.translate(SIZE_PX / 2, SIZE_PX / 2);
      ctx.rotate(Math.atan2(-m[8], m[10])); // turns the arrow's "up" (map -z) to the view direction
      ctx.fillStyle = YOU;
      ctx.strokeStyle = 'rgba(0, 0, 0, 0.6)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, -9);
      ctx.lineTo(6, 7);
      ctx.lineTo(0, 3.5);
      ctx.lineTo(-6, 7);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    },
    route(points) {
      path = points;
    },
    setPois: drawBase,
  };
}
