import * as THREE from 'three';
import type { SceneBundle, Vec3 } from '../scene/loader';
import { parseScreen, type ScreenSpec } from '../scene/screen';
import type { SplatViewer } from '../scene/splatRenderer';
import { adminNote, adminPanel } from './panel';
import { pickMarker } from './scaleTool';

const VIDEO = 'screen.mp4'; // put the video in the scene's bundle folder under this name

async function saveScreen(scene: string, spec: ScreenSpec): Promise<void> {
  const res = await fetch(`/api/scenes/${encodeURIComponent(scene)}/screen`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(spec),
  });
  if (!res.ok) throw new Error(await res.text());
}

/**
 * Admin: mark a projection screen for the seated video. Facing the screen, click its top-left, top-right and
 * bottom-left corners; the outline shows the rectangle. The video is bundle/screen.mp4. Saving needs `npm run dev`.
 */
export function mountScreenTool(viewer: SplatViewer, bundle: SceneBundle, existing: ScreenSpec | null): void {
  const panel = adminPanel('Screen video');
  if (bundle.manifest.scale.source === 'unscaled') return adminNote(panel, 'Set the scale and build the navmesh first.');

  const corners: Record<'top_left' | 'top_right' | 'bottom_left', Vec3 | null> = {
    top_left: existing?.top_left ?? null,
    top_right: existing?.top_right ?? null,
    bottom_left: existing?.bottom_left ?? null,
  };
  const markers = { top_left: pickMarker(0xff3b30), top_right: pickMarker(0x0a84ff), bottom_left: pickMarker(0x5cf082) };
  const outline = new THREE.LineLoop(
    new THREE.BufferGeometry(),
    new THREE.LineBasicMaterial({ color: 0xffd60a, transparent: true, depthTest: false, depthWrite: false }),
  );
  outline.renderOrder = 999;
  outline.visible = false;
  viewer.scene.add(markers.top_left, markers.top_right, markers.bottom_left, outline);

  const status = document.createElement('p');
  status.setAttribute('role', 'status');
  const refresh = () => {
    for (const key of Object.keys(markers) as (keyof typeof markers)[]) {
      const p = corners[key];
      markers[key].visible = !!p;
      if (p) markers[key].position.fromArray(p);
    }
    const { top_left: tl, top_right: tr, bottom_left: bl } = corners;
    outline.visible = !!(tl && tr && bl);
    if (tl && tr && bl) {
      const [a, b, c] = [tl, tr, bl].map((p) => new THREE.Vector3(...p));
      outline.geometry.setFromPoints([a, b, b.clone().add(c).sub(a), c]);
      status.textContent = `Screen ${a.distanceTo(b).toFixed(2)} m × ${a.distanceTo(c).toFixed(2)} m. Video: bundle/${VIDEO}.`;
    } else {
      status.textContent = 'Facing the screen, pick its three corners.';
    }
  };

  const buttons = (
    [
      ['top_left', 'top-left corner'],
      ['top_right', 'top-right corner'],
      ['bottom_left', 'bottom-left corner'],
    ] as const
  ).map(([key, label]) => {
    const b = document.createElement('button');
    b.textContent = `Pick the ${label}`;
    b.addEventListener('click', async () => {
      b.textContent = `Click the ${label} in the scene…`;
      const hit = await viewer.pickNextClick();
      b.textContent = hit ? `The ${label} is set (pick again to change)` : `Missed, pick the ${label} again`;
      if (hit) corners[key] = [hit.x, hit.y, hit.z];
      refresh();
    });
    return b;
  });
  const save = document.createElement('button');
  save.textContent = 'Save screen.json';
  save.addEventListener('click', async () => {
    const spec = parseScreen({ format_version: 1, ...corners, video: VIDEO });
    if (!spec) {
      status.textContent = 'Not saved: pick all three corners, at least 20 cm apart.';
      return;
    }
    try {
      await saveScreen(bundle.manifest.scene, spec);
      status.textContent = 'Saved. Reload, sit in a seat, and the video plays.';
    } catch (err) {
      status.textContent = `Not saved: ${(err as Error).message}`;
    }
  });
  panel.append(...buttons, save, status);
  refresh();
}
