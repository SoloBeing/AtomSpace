import type * as THREE from 'three';
import type { Navmesh, Poi, Vec3 } from '../scene/loader';

const SIZE_PX = 180;
const PAD_PX = 12;
const FLOOR = 'rgba(122, 184, 255, 0.35)';
const POI = '#ffd166';
const DOORWAY = '#7ae582';
const ROUTE = '#ff8a3d'; // same orange as the floor ribbon
const YOU = '#ffffff';

/** Maps floor (x, z) to map pixels, north-up (-z is up), fitting the navmesh into a `size` square. */
export function fitMap(vertices: Vec3[], size: number, pad: number): (x: number, z: number) => [number, number] {
  let [minX, maxX, minZ, maxZ] = [Infinity, -Infinity, Infinity, -Infinity];
  for (const [x, , z] of vertices) {
    minX = Math.min(minX, x);
    maxX = Math.max(maxX, x);
    minZ = Math.min(minZ, z);
    maxZ = Math.max(maxZ, z);
  }
  const span = Math.max(maxX - minX, maxZ - minZ, 1e-6);
  const scale = (size - 2 * pad) / span;
  // Centre the shorter side so the room sits in the middle of the square.
  const ox = pad + (size - 2 * pad - (maxX - minX) * scale) / 2;
  const oy = pad + (size - 2 * pad - (maxZ - minZ) * scale) / 2;
  return (x, z) => [ox + (x - minX) * scale, oy + (z - minZ) * scale];
}

export interface Minimap {
  /** Redraws with the walker at the camera's spot, the arrow pointing where it looks. Call once per frame. */
  draw(camera: THREE.Camera): void;
  route(points: Vec3[] | null): void;
  setPois(pois: Poi[]): void;
}

/** Top-down map in a corner: the walkable floor, POIs, the current route and where you are. */
export function mountMinimap(container: HTMLElement, navmesh: Navmesh, pois: Poi[], touch: boolean): Minimap {
  const ratio = window.devicePixelRatio || 1;
  const canvas = document.createElement('canvas');
  canvas.className = touch ? 'minimap touch' : 'minimap';
  canvas.width = canvas.height = SIZE_PX * ratio;
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', 'Map of the room showing where you are');
  container.append(canvas);
  const ctx = canvas.getContext('2d')!;
  const toMap = fitMap(navmesh.vertices, SIZE_PX, PAD_PX);

  // The floor and POIs only change when the POI editor saves, so they're drawn once onto their own canvas.
  const base = document.createElement('canvas');
  base.width = base.height = canvas.width;
  const drawBase = (list: Poi[]) => {
    const b = base.getContext('2d')!;
    b.setTransform(ratio, 0, 0, ratio, 0, 0);
    b.clearRect(0, 0, SIZE_PX, SIZE_PX);
    b.fillStyle = FLOOR;
    b.beginPath();
    for (const { v } of navmesh.polygons) {
      v.forEach((i, k) => {
        const [px, py] = toMap(navmesh.vertices[i][0], navmesh.vertices[i][2]);
        if (k === 0) b.moveTo(px, py);
        else b.lineTo(px, py);
      });
      b.closePath();
    }
    b.fill();
    for (const poi of list) {
      const [px, py] = toMap(poi.position[0], poi.position[2]);
      b.fillStyle = poi.portal ? DOORWAY : POI;
      b.beginPath();
      b.arc(px, py, 3.5, 0, Math.PI * 2);
      b.fill();
    }
  };
  drawBase(pois);

  let path: Vec3[] | null = null;
  return {
    draw(camera) {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(base, 0, 0);
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      if (path && path.length > 1) {
        ctx.strokeStyle = ROUTE;
        ctx.lineWidth = 2.5;
        ctx.lineJoin = ctx.lineCap = 'round';
        ctx.beginPath();
        path.forEach(([x, , z], k) => {
          const [px, py] = toMap(x, z);
          if (k === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
      }
      const [px, py] = toMap(camera.position.x, camera.position.z);
      const m = camera.matrixWorld.elements; // the camera looks down its -Z column
      ctx.translate(px, py);
      ctx.rotate(Math.atan2(-m[8], m[10])); // turns the arrow's "up" (map -z) to the view direction
      ctx.fillStyle = YOU;
      ctx.strokeStyle = 'rgba(0, 0, 0, 0.6)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, -8);
      ctx.lineTo(5.5, 6);
      ctx.lineTo(0, 3);
      ctx.lineTo(-5.5, 6);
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
