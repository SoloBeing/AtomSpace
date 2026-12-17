import * as THREE from 'three';
import type { SceneBundle, Vec3 } from '../scene/loader';
import { type SeatRow, type Seats, seatPosition } from '../scene/seats';
import type { SplatViewer } from '../scene/splatRenderer';
import { adminNote, adminPanel } from './panel';
import { pickMarker } from './scaleTool';

const vec3 = (v: THREE.Vector3): Vec3 => [v.x, v.y, v.z];

async function saveSeats(scene: string, seats: Seats): Promise<void> {
  const res = await fetch(`/api/scenes/${encodeURIComponent(scene)}/seats`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(seats),
  });
  if (!res.ok) throw new Error(await res.text());
}

/**
 * Admin: define the audience seats for the seat view. Per row, click the first and the last seat's cushion
 * and type how many seats the row has; add row 1 (nearest the stage) first. Click a point on the stage to
 * face. A dot marks every seat so the spacing can be checked. Saving needs `npm run dev`.
 */
export function mountSeatTool(viewer: SplatViewer, bundle: SceneBundle, existing: Seats | null): void {
  const panel = adminPanel('Seats');
  if (bundle.manifest.scale.source === 'unscaled') return adminNote(panel, 'Set the scale and build the navmesh first.');

  let stage: Vec3 | null = existing?.stage ?? null;
  const rows: SeatRow[] = existing ? [...existing.rows] : [];
  let first: Vec3 | null = null;
  let last: Vec3 | null = null;

  const markers = { stage: pickMarker(0xff9f0a), first: pickMarker(0xff3b30), last: pickMarker(0x0a84ff) };
  const dots = new THREE.Points(
    new THREE.BufferGeometry(),
    new THREE.PointsMaterial({ color: 0xffd60a, size: 7, sizeAttenuation: false, depthTest: false, depthWrite: false, transparent: true }),
  );
  dots.renderOrder = 999;
  viewer.scene.add(markers.stage, markers.first, markers.last, dots);

  const button = (text: string) => {
    const b = document.createElement('button');
    b.textContent = text;
    return b;
  };
  const pickStage = button('Pick stage point to face');
  const pickFirst = button("Pick this row's first seat");
  const pickLast = button("Pick this row's last seat");
  const count = document.createElement('input');
  count.type = 'number';
  count.min = '1';
  count.step = '1';
  count.placeholder = 'Seats in this row';
  count.setAttribute('aria-label', 'Seats in this row');
  const addRow = button('Add row');
  const removeRow = button('Remove last row');
  const save = button('Save seats.json');
  const status = document.createElement('p');
  status.setAttribute('role', 'status');
  panel.append(pickStage, pickFirst, pickLast, count, addRow, removeRow, save, status);

  const refresh = () => {
    const show = (marker: THREE.Mesh, p: Vec3 | null) => {
      marker.visible = !!p;
      if (p) marker.position.fromArray(p);
    };
    show(markers.stage, stage);
    show(markers.first, first);
    show(markers.last, last);
    const n = Number(count.value);
    const pending = first && last && Number.isInteger(n) && n >= 1 ? [{ first, last, seats: n }] : [];
    const points = [...rows, ...pending].flatMap((row) =>
      Array.from({ length: row.seats }, (_, i) => new THREE.Vector3(...seatPosition(row, i + 1))),
    );
    dots.geometry.setFromPoints(points);
    addRow.textContent = `Add row ${rows.length + 1}`;
    status.textContent = `${rows.length} row${rows.length === 1 ? '' : 's'}, ${rows.reduce((s, r) => s + r.seats, 0)} seats; ${stage ? 'stage set' : 'stage not set'}.`;
  };

  const pick = async (b: HTMLButtonElement, label: string, set: (p: Vec3 | null) => void) => {
    b.textContent = `Click ${label} in the scene…`;
    const hit = await viewer.pickNextClick();
    b.textContent = hit ? `${label[0].toUpperCase()}${label.slice(1)} set (pick again to change)` : `Missed, pick ${label} again`;
    set(hit ? vec3(hit) : null);
    refresh();
  };
  pickStage.addEventListener('click', () => void pick(pickStage, 'the stage point', (p) => (stage = p ?? stage)));
  pickFirst.addEventListener('click', () => void pick(pickFirst, 'the first seat', (p) => (first = p)));
  pickLast.addEventListener('click', () => void pick(pickLast, 'the last seat', (p) => (last = p)));
  count.addEventListener('input', refresh);

  addRow.addEventListener('click', () => {
    const n = Number(count.value);
    if (!first || !last || !Number.isInteger(n) || n < 1) {
      status.textContent = 'Pick the first and last seat and enter the seat count first.';
      return;
    }
    rows.push({ first, last, seats: n });
    first = last = null;
    count.value = '';
    pickFirst.textContent = "Pick this row's first seat";
    pickLast.textContent = "Pick this row's last seat";
    refresh();
  });
  removeRow.addEventListener('click', () => {
    rows.pop();
    refresh();
  });
  save.addEventListener('click', async () => {
    if (!stage || rows.length === 0) {
      status.textContent = 'Not saved: set the stage point and add at least one row.';
      return;
    }
    try {
      await saveSeats(bundle.manifest.scene, { format_version: 1, stage, rows });
      status.textContent = `Saved ${rows.length} rows. Reload the page to use the seat view.`;
    } catch (err) {
      status.textContent = `Not saved: ${(err as Error).message}`;
    }
  });
  refresh();
}
