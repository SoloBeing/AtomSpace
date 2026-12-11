import * as THREE from 'three';
import { NavmeshGuard } from '../controls/navmeshGuard';
import type { FloorHeights } from '../nav/floorHeights';
import type { Navmesh } from '../scene/loader';
import type { SplatViewer } from '../scene/splatRenderer';
import { adminNote, adminPanel } from './panel';

const LIFT_M = 0.02; // just above the floor so it doesn't flicker against floor splats
const FILL = 0x3ccf6e;
const INNER_EDGE = 0x1f7a3f;
const OUTLINE = 0xffe14d;

export interface NavmeshLines {
  /** Triangle positions, 9 numbers per triangle. */
  fill: Float32Array;
  /** Edges shared by two polygons, 6 numbers per edge. */
  inner: Float32Array;
  /** Edges with no neighbour: where walking stops. */
  outline: Float32Array;
  areaM2: number;
}

/**
 * Splits the navmesh into fill triangles, shared edges and outline edges, each edge once.
 * On a stepped floor (`floor` given) the triangles run across the steps, so the fill is drawn from the
 * height grid instead, one tile per cell at its own height, the outline follows it, and the shared
 * edges are left out: they would only show the slopes no one walks.
 */
export function navmeshLines(navmesh: Navmesh, floor: FloorHeights | null = null): NavmeshLines {
  const fill: number[] = [];
  const inner: number[] = [];
  const outline: number[] = [];
  let areaM2 = 0;
  const at = (i: number): number[] => {
    const [x, y, z] = navmesh.vertices[i];
    return [x, y + LIFT_M, z];
  };

  navmesh.polygons.forEach(({ v, n }, index) => {
    for (let i = 1; i < v.length - 1; i++) {
      const [a, b, c] = [navmesh.vertices[v[0]], navmesh.vertices[v[i]], navmesh.vertices[v[i + 1]]];
      fill.push(...at(v[0]), ...at(v[i]), ...at(v[i + 1]));
      areaM2 += Math.abs((b[0] - a[0]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[0] - a[0])) / 2;
    }
    v.forEach((start, i) => {
      const neighbour = n?.[i] ?? -1;
      const segment = [...at(start), ...at(v[(i + 1) % v.length])];
      if (neighbour === -1) outline.push(...segment);
      else if (neighbour > index) inner.push(...segment); // the lower-numbered side skips it
    });
  });
  if (floor && navmesh.floor) return { ...draped(navmesh, floor, navmesh.floor.cell_m), areaM2 };
  return { fill: new Float32Array(fill), inner: new Float32Array(inner), outline: new Float32Array(outline), areaM2 };
}

function draped(navmesh: Navmesh, floor: FloorHeights, cell: number): Omit<NavmeshLines, 'areaM2'> {
  const guard = new NavmeshGuard(navmesh, floor);
  const xs = navmesh.vertices.map((v) => v[0]);
  const zs = navmesh.vertices.map((v) => v[2]);
  const fill: number[] = [];
  // shortcut: one inside-test per cell against every triangle; fine for a hall, slow past ~100k cells x 1k triangles.
  for (let x = Math.min(...xs); x < Math.max(...xs); x += cell) {
    for (let z = Math.min(...zs); z < Math.max(...zs); z += cell) {
      const y = guard.floorHeightAt(x + cell / 2, z + cell / 2);
      if (y === null) continue;
      const h = y + LIFT_M;
      fill.push(x, h, z, x, h, z + cell, x + cell, h, z + cell, x, h, z, x + cell, h, z + cell, x + cell, h, z);
    }
  }
  const outline: number[] = [];
  const at = (x: number, z: number, fallback: number) => (floor.at(x, z) ?? fallback) + LIFT_M;
  navmesh.polygons.forEach(({ v, n }) => {
    v.forEach((start, i) => {
      if ((n?.[i] ?? -1) !== -1) return;
      const [a, b] = [navmesh.vertices[start], navmesh.vertices[v[(i + 1) % v.length]]];
      const steps = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[2] - a[2]) / cell));
      for (let k = 0; k < steps; k++) {
        const [s, t] = [k / steps, (k + 1) / steps];
        const [x0, z0, x1, z1] = [a[0] + s * (b[0] - a[0]), a[2] + s * (b[2] - a[2]), a[0] + t * (b[0] - a[0]), a[2] + t * (b[2] - a[2])];
        outline.push(x0, at(x0, z0, a[1]), z0, x1, at(x1, z1, b[1]), z1);
      }
    });
  });
  return { fill: new Float32Array(fill), inner: new Float32Array(), outline: new Float32Array(outline) };
}

function overlayGroup(lines: NavmeshLines): THREE.Group {
  const geometry = (positions: Float32Array) => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    return g;
  };
  // Splats don't write depth, so depth testing would hide nothing anyway; draw on top, after them.
  const common = { transparent: true, depthTest: false, depthWrite: false };
  const fill = new THREE.Mesh(
    geometry(lines.fill),
    new THREE.MeshBasicMaterial({ ...common, color: FILL, opacity: 0.28, side: THREE.DoubleSide }),
  );
  const inner = new THREE.LineSegments(
    geometry(lines.inner),
    new THREE.LineBasicMaterial({ ...common, color: INNER_EDGE, opacity: 0.6 }),
  );
  const outline = new THREE.LineSegments(geometry(lines.outline), new THREE.LineBasicMaterial({ ...common, color: OUTLINE }));
  const group = new THREE.Group();
  group.add(fill, inner, outline);
  group.traverse((object) => {
    object.renderOrder = 5; // after the splats, before POI labels
  });
  group.visible = false;
  return group;
}

/** Admin: a toggle that draws the navmesh over the splat, to check it against walls and furniture. */
export function mountNavmeshOverlay(viewer: SplatViewer, navmesh: Navmesh | null, floor: FloorHeights | null = null): void {
  const panel = adminPanel('Navmesh');
  if (!navmesh) return adminNote(panel, 'This scene has no navmesh yet. Set the scale, then run atomspace navmesh.');

  const lines = navmeshLines(navmesh, floor);
  const group = overlayGroup(lines);
  viewer.scene.add(group);

  const toggle = document.createElement('button');
  toggle.setAttribute('aria-pressed', 'false');
  const summary = document.createElement('p');
  summary.textContent =
    `${navmesh.polygons.length} polygons, ${lines.areaM2.toFixed(1)} m² walkable, ` +
    `keeps ${navmesh.agent.radius_m} m from obstacles. Yellow is the edge.`;
  panel.append(toggle, summary);

  const refresh = () => {
    toggle.textContent = group.visible ? 'Hide navmesh' : 'Show navmesh';
    toggle.setAttribute('aria-pressed', String(group.visible));
  };
  toggle.addEventListener('click', () => {
    group.visible = !group.visible;
    refresh();
  });
  refresh();
}
