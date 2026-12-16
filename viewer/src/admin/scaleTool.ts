import * as THREE from 'three';
import type { SceneBundle } from '../scene/loader';
import type { SplatViewer } from '../scene/splatRenderer';
import { adminPanel } from './panel';

/** A ball on a picked point, drawn over the splat so it shows through surfaces. Hidden until placed. */
export function pickMarker(color: number) {
  const marker = new THREE.Mesh(
    new THREE.SphereGeometry(0.04),
    new THREE.MeshBasicMaterial({ color, transparent: true, depthTest: false, depthWrite: false }),
  );
  marker.visible = false;
  marker.renderOrder = 999;
  return marker;
}

/**
 * Admin: click two points on the splat, type their real distance in meters.
 * Converts the clicks back to recon space (inverse of world_from_recon) and produces
 * the matching `atomspace scale <scene> --a ... --b ... --distance ...` command.
 */
export function mountScaleTool(viewer: SplatViewer, bundle: SceneBundle): void {
  const reconFromWorld = new THREE.Matrix4().fromArray(bundle.manifest.world_from_recon).invert();
  const points: { a: THREE.Vector3 | null; b: THREE.Vector3 | null } = { a: null, b: null };

  // Markers, joining line and a length label, all drawn in world space (metres once scaled).
  const world: { a: THREE.Vector3 | null; b: THREE.Vector3 | null } = { a: null, b: null };
  const markers = { a: pickMarker(0xff3b30), b: pickMarker(0x0a84ff) };
  const line = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
    new THREE.LineBasicMaterial({ color: 0xffd60a, transparent: true, depthTest: false, depthWrite: false }),
  );
  line.visible = false;
  line.renderOrder = 999;
  viewer.scene.add(markers.a, markers.b, line);
  const measured = document.createElement('div');
  measured.style.cssText =
    'position:fixed;display:none;transform:translate(-50%,-50%);padding:2px 6px;border-radius:4px;' +
    'background:rgba(0,0,0,.7);color:#ffd60a;font:12px sans-serif;pointer-events:none;z-index:10';
  document.body.append(measured);
  const mid = new THREE.Vector3();
  viewer.onFrame(() => {
    const { a, b } = world;
    if (!a || !b) return void (measured.style.display = 'none');
    mid.addVectors(a, b).multiplyScalar(0.5).project(viewer.camera);
    const rect = viewer.domElement.getBoundingClientRect();
    const inFront = mid.z < 1;
    measured.style.display = inFront ? 'block' : 'none';
    measured.style.left = `${rect.left + ((mid.x + 1) / 2) * rect.width}px`;
    measured.style.top = `${rect.top + ((1 - mid.y) / 2) * rect.height}px`;
  });
  const showPoints = () => {
    for (const k of ['a', 'b'] as const) {
      const w = world[k];
      markers[k].visible = !!w;
      if (w) markers[k].position.copy(w);
    }
    const { a, b } = world;
    line.visible = !!(a && b);
    if (a && b) {
      line.geometry.setFromPoints([a, b]);
      measured.textContent = `${a.distanceTo(b).toFixed(3)} m`;
    }
  };

  const panel = adminPanel('Scale');
  const pickA = document.createElement('button');
  pickA.textContent = 'Pick point A';
  const pickB = document.createElement('button');
  pickB.textContent = 'Pick point B';
  const distance = document.createElement('input');
  distance.type = 'number';
  distance.min = '0';
  distance.step = '0.01';
  distance.placeholder = 'Real distance (m)';
  distance.setAttribute('aria-label', 'Real distance in meters');
  const reset = document.createElement('button');
  reset.textContent = 'Reset points';
  const output = document.createElement('code');
  output.className = 'command';
  panel.append(pickA, pickB, distance, reset, output);

  const coords = (p: THREE.Vector3) => p.toArray().map((n) => n.toFixed(4)).join(' ');

  const refresh = () => {
    const d = Number(distance.value);
    output.textContent =
      points.a && points.b && d > 0
        ? `atomspace scale ${bundle.manifest.scene} --a ${coords(points.a)} --b ${coords(points.b)} --distance ${d}`
        : 'Pick both points, then enter the distance.';
  };

  const pick = async (key: 'a' | 'b', button: HTMLButtonElement) => {
    const label = key.toUpperCase();
    button.textContent = `Click point ${label} in the scene…`;
    const hit = await viewer.pickNextClick();
    button.textContent = hit ? `Point ${label} set` : `Missed, pick point ${label} again`;
    world[key] = hit ? hit.clone() : null;
    points[key] = hit && hit.applyMatrix4(reconFromWorld);
    showPoints();
    refresh();
  };

  pickA.addEventListener('click', () => void pick('a', pickA));
  pickB.addEventListener('click', () => void pick('b', pickB));
  distance.addEventListener('input', refresh);
  reset.addEventListener('click', () => {
    world.a = world.b = points.a = points.b = null;
    distance.value = '';
    pickA.textContent = 'Pick point A';
    pickB.textContent = 'Pick point B';
    showPoints();
    refresh();
  });
  refresh();
}
