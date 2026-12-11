import * as THREE from 'three';
import type { Vec3 } from '../scene/loader';

const WIDTH_M = 0.3; // the chevron spans about a third of this; the rest is room for its glow
const LIFT_M = 0.03; // above the navmesh overlay, so both can be shown
const COLOR = 0x3d9bff;
const CHEVRON_M = 0.4; // one arrow every this many metres along the route
const FLOW_M_PER_S = 0.6; // arrows slide toward the destination at about a slow walk
const END_RADIUS_M = 0.18;
const PULSE_PERIOD_MS = 1200;

export interface RouteLine {
  show(points: Vec3[]): void;
  clear(): void;
}

/** One tile of the route: a glowing chevron pointing down the tile (toward the goal), on nothing. */
function chevronTexture(): THREE.CanvasTexture {
  const size = 64;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const context = canvas.getContext('2d')!;
  context.shadowColor = 'rgba(122, 229, 130, 0.2)'; // the green glow around each chevron
  context.shadowBlur = 6;
  context.strokeStyle = 'rgba(92, 240, 130, 1)';
  context.lineWidth = 5;
  context.lineCap = context.lineJoin = 'round';
  context.beginPath();
  context.moveTo(size * 0.34, size * 0.32);
  context.lineTo(size * 0.5, size * 0.62);
  context.lineTo(size * 0.66, size * 0.32);
  context.stroke();
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapT = THREE.RepeatWrapping;
  texture.anisotropy = 8; // stays sharp when seen along the floor
  return texture;
}

/** Sideways direction of the first non-vertical segment from index i on (a route that starts on a riser). */
function firstSide(points: THREE.Vector3[], i: number): THREE.Vector3 {
  for (; i < points.length; i++) {
    const [a, b] = [points[i - 1], points[i]];
    const across = new THREE.Vector3(-(b.z - a.z), 0, b.x - a.x);
    if (across.lengthSq() > 1e-12) return across.normalize();
  }
  return new THREE.Vector3(1, 0, 0);
}

/**
 * Glowing chevrons on the floor along a route, flowing toward the destination, and a pulsing ring there.
 * The arrows are measured back from the destination, so they stay put as the route is redrawn while you walk.
 */
export function createRouteLine(scene: THREE.Scene): RouteLine {
  const texture = chevronTexture();
  const ribbonMaterial = new THREE.MeshBasicMaterial({
    map: texture,
    transparent: true,
    blending: THREE.AdditiveBlending, // glows on the floor rather than being painted on it
    depthTest: false,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const plainMaterial = new THREE.MeshBasicMaterial({
    color: COLOR,
    transparent: true,
    opacity: 0.6,
    blending: THREE.AdditiveBlending,
    depthTest: false,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const ring = new THREE.RingGeometry(END_RADIUS_M * 0.7, END_RADIUS_M, 32).rotateX(-Math.PI / 2);
  const group = new THREE.Group();
  scene.add(group);

  const clear = () => {
    for (const child of group.children as THREE.Mesh[]) {
      if (child.geometry !== ring) child.geometry.dispose();
    }
    group.clear();
  };

  const show = (points: Vec3[]) => {
    clear();
    const lifted = points.map(([x, y, z]) => new THREE.Vector3(x, y + LIFT_M, z));
    let remaining = 0; // metres from each point to the destination
    for (let i = 1; i < lifted.length; i++) remaining += lifted[i].distanceTo(lifted[i - 1]);
    const positions: number[] = [];
    const uvs: number[] = [];
    // A riser on a stepped floor is a vertical segment with no sideways direction of its own: it keeps the
    // tread's, so the strip stands up the riser and the arrows climb it.
    let side = new THREE.Vector3();
    for (let i = 1; i < lifted.length; i++) {
      const a = lifted[i - 1];
      const b = lifted[i];
      const length = a.distanceTo(b);
      if (length < 1e-6) continue; // zero-length step
      const across = new THREE.Vector3(-(b.z - a.z), 0, b.x - a.x);
      if (across.lengthSq() > 1e-12) side = across.normalize().multiplyScalar(WIDTH_M / 2);
      else if (side.lengthSq() === 0) side = firstSide(lifted, i).multiplyScalar(WIDTH_M / 2);
      const [va, vb] = [remaining / CHEVRON_M, (remaining - length) / CHEVRON_M];
      remaining -= length;
      const [a1, a2, b1, b2] = [a.clone().add(side), a.clone().sub(side), b.clone().add(side), b.clone().sub(side)];
      positions.push(...a1.toArray(), ...a2.toArray(), ...b1.toArray(), ...a2.toArray(), ...b2.toArray(), ...b1.toArray());
      uvs.push(0, va, 1, va, 0, vb, 1, va, 1, vb, 0, vb);
    }
    const ribbon = new THREE.BufferGeometry();
    ribbon.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    ribbon.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    const ribbonMesh = new THREE.Mesh(ribbon, ribbonMaterial);
    // Sliding the texture this way moves the arrows toward the destination (smaller v).
    ribbonMesh.onBeforeRender = () => {
      texture.offset.y = ((performance.now() / 1000) * FLOW_M_PER_S) / CHEVRON_M % 1;
    };
    group.add(ribbonMesh);
    const end = new THREE.Mesh(ring, plainMaterial);
    end.position.copy(lifted[lifted.length - 1]);
    end.onBeforeRender = () => {
      end.scale.setScalar(1 + 0.15 * Math.sin((performance.now() / PULSE_PERIOD_MS) * Math.PI * 2));
    };
    group.add(end);
    group.traverse((object) => {
      object.renderOrder = 6; // over the navmesh overlay, under POI labels
    });
  };

  return { show, clear };
}
