import type * as THREE from 'three';
import { type LinkedRoom, place } from '../scene/linkedRooms';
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
const NEXT_ROOM_FLOOR = 'rgba(200, 200, 200, 0.22)'; // a linked room: dimmer than the room you're in
const NEXT_ROOM_POI = 'rgba(200, 200, 200, 0.85)';
const NEXT_ROOM_PLAN_ALPHA = 0.45;
const POI_TAP_PX = 14; // a tap on the map card this close to a place picks the place

/** Maps floor (x, z) to map pixels with (cx, cz) in the middle of a `size` map, north-up (-z is up). */
export function centredOn(cx: number, cz: number, pxPerM: number, size: number) {
  return (x: number, z: number): [number, number] => [size / 2 + (x - cx) * pxPerM, size / 2 + (z - cz) * pxPerM];
}

export interface Minimap {
  /** Redraws centred on the camera, the arrow pointing where it looks (and the map card, if open). Call once per frame. */
  draw(camera: THREE.Camera): void;
  route(points: Vec3[] | null): void;
  setPois(pois: Poi[]): void;
  /** Opens or closes the whole-room map card. */
  toggleCard(): void;
}

/** What the map card needs from the viewer: where a tapped floor point snaps to, and what its buttons do. */
export interface MapCardActions {
  /** The walkable floor point for a tap at (x, z), or null if the tap isn't on walkable floor. */
  snap(x: number, z: number): Vec3 | null;
  /** The walkable floor point nearest a POI, where a route to it ends; null if there's none. */
  nearPoi(poi: Poi): Vec3 | null;
  /** `poi` is set when the spot is the one beside a POI. */
  walk(to: Vec3, poi: Poi | null): void;
  teleport(to: Vec3, poi: Poi | null): void;
}

/** The "you are here" arrow at (x, y), turned by `angle` (0 = map up). */
function drawYou(ctx: CanvasRenderingContext2D, x: number, y: number, angle: number): void {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(angle);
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
  ctx.restore();
}

function drawRoute(ctx: CanvasRenderingContext2D, path: Vec3[], toMap: (x: number, z: number) => [number, number]): void {
  if (path.length < 2) return;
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

const CARD_MARGIN_M = 0.3; // floor shown around the room's outline on the map card
const CARD_MAX_W_PX = 560; // the map card's map stays this small on big screens, so the view stays visible
const CARD_MAX_H_FRACTION = 0.6; // of the screen height

/**
 * The turn (radians, canvas direction) that lays a shape's long axis across, and its bounding box once turned.
 * The long axis is the principal axis of the points; a shape still taller than wide turns a further quarter.
 */
export function alignedBox(points: [number, number][], margin: number) {
  const n = points.length;
  const mx = points.reduce((sum, [x]) => sum + x, 0) / n;
  const my = points.reduce((sum, [, y]) => sum + y, 0) / n;
  let [sxx, syy, sxy] = [0, 0, 0];
  for (const [x, y] of points) {
    sxx += (x - mx) ** 2;
    syy += (y - my) ** 2;
    sxy += (x - mx) * (y - my);
  }
  const box = (turn: number) => {
    const [c, s] = [Math.cos(turn), Math.sin(turn)];
    let [minX, minY, maxX, maxY] = [Infinity, Infinity, -Infinity, -Infinity];
    for (const [x, y] of points) {
      const [rx, ry] = [x * c - y * s, x * s + y * c];
      [minX, minY, maxX, maxY] = [Math.min(minX, rx), Math.min(minY, ry), Math.max(maxX, rx), Math.max(maxY, ry)];
    }
    return { minX: minX - margin, minY: minY - margin, maxX: maxX + margin, maxY: maxY + margin };
  };
  let angle = -0.5 * Math.atan2(2 * sxy, sxx - syy);
  let b = box(angle);
  if (b.maxY - b.minY > b.maxX - b.minX) b = box((angle += Math.PI / 2));
  return { angle, box: b };
}

/** The map card's zoom and pan: a base point p shows at p * zoom + (x, y), in card pixels. */
export type View = { zoom: number; x: number; y: number };

const MAX_ZOOM = 6;
const ZOOM_STEP = 1.5;
const TAP_SLOP_PX = 6; // a tap that moves further than this was a drag

/** Keeps a w x h map covering the w x h card: no panning past the room's edges. */
export function clampView(view: View, w: number, h: number): View {
  return {
    zoom: view.zoom,
    x: Math.min(0, Math.max(w - w * view.zoom, view.x)),
    y: Math.min(0, Math.max(h - h * view.zoom, view.y)),
  };
}

/** Zooms by `factor` about card point (cx, cy), which stays put, within 1x..MAX_ZOOM. */
export function zoomView(view: View, factor: number, cx: number, cy: number, w: number, h: number): View {
  const zoom = Math.min(MAX_ZOOM, Math.max(1, view.zoom * factor));
  const k = zoom / view.zoom;
  return clampView({ zoom, x: cx - (cx - view.x) * k, y: cy - (cy - view.y) * k }, w, h);
}

/** Base-pixel centres of the plan's drawn (opaque) pixels, every other one: the room's real outline. */
function planOutline(
  plan: HTMLImageElement,
  [x0, z0, x1, z1]: [number, number, number, number],
  toBase: (x: number, z: number) => [number, number],
): [number, number][] {
  const [w, h] = [plan.naturalWidth, plan.naturalHeight];
  const c = document.createElement('canvas');
  [c.width, c.height] = [w, h];
  const g = c.getContext('2d', { willReadFrequently: true })!;
  g.drawImage(plan, 0, 0);
  const alpha = g.getImageData(0, 0, w, h).data; // browsers that add noise to reads only nudge values a little
  const points: [number, number][] = [];
  for (let j = 0; j < h; j += 2) {
    for (let i = 0; i < w; i += 2) {
      if (alpha[(j * w + i) * 4 + 3] > 128) {
        points.push(toBase(x0 + ((i + 0.5) / w) * (x1 - x0), z0 + ((j + 0.5) / h) * (z1 - z0)));
      }
    }
  }
  return points;
}

/** Where the camera looks, as a map angle for drawYou. */
const heading = (camera: THREE.Camera) => {
  const m = camera.matrixWorld.elements; // the camera looks down its -Z column
  return Math.atan2(-m[8], m[10]); // turns the arrow's "up" (map -z) to the view direction
};

/** Round map in a corner that follows you: the room from above, the walkable floor, POIs and the current route. */
export function mountMinimap(
  container: HTMLElement,
  navmesh: Navmesh,
  pois: Poi[],
  touch: boolean,
  topview: Topview | null,
  actions: MapCardActions,
  linked: LinkedRoom[] = [],
): Minimap {
  const ratio = window.devicePixelRatio || 1;
  const canvas = document.createElement('canvas');
  canvas.className = touch ? 'minimap touch' : 'minimap';
  canvas.width = canvas.height = SIZE_PX * ratio;
  canvas.setAttribute('role', 'button');
  canvas.setAttribute('aria-label', 'Map of the area around you; opens the whole-room map');
  canvas.tabIndex = 0;
  container.append(canvas);
  const ctx = canvas.getContext('2d')!;

  // The whole room, drawn once at map scale onto its own canvas; each frame shows the part around you.
  let [minX, minZ, maxX, maxZ] = topview ? topview.bounds : [Infinity, Infinity, -Infinity, -Infinity];
  const grow = (x: number, z: number) => {
    minX = Math.min(minX, x);
    minZ = Math.min(minZ, z);
    maxX = Math.max(maxX, x);
    maxZ = Math.max(maxZ, z);
  };
  for (const [x, , z] of navmesh.vertices) grow(x, z);
  // Linked rooms widen the map so they fit beside this one.
  const linkedOutline = (room: LinkedRoom): [number, number][] => {
    const pts: [number, number][] = room.navmesh.vertices.map(([x, , z]) => [x, z]);
    if (room.topview) {
      const [x0, z0, x1, z1] = room.topview.bounds;
      pts.push([x0, z0], [x1, z0], [x0, z1], [x1, z1]);
    }
    return pts.map(([x, z]) => place(room.placement, x, z));
  };
  for (const room of linked) for (const [x, z] of linkedOutline(room)) grow(x, z);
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
  const linkedPlans = linked.map((room) => {
    const image = new Image(); // a missing plan just leaves that room's floor
    if (room.topview) {
      image.onload = () => drawBase(currentPois);
      image.src = room.topview.url;
    }
    return image;
  });
  /** Linked rooms, dimmed, in their own metres through their placement: under this room, which stays on top. */
  const paintLinked = (b: CanvasRenderingContext2D, dots: boolean, smooth: boolean) => {
    linked.forEach((room, i) => {
      const { cos, sin, tx, tz } = room.placement;
      b.save();
      b.transform(PX_PER_M * cos, PX_PER_M * sin, -PX_PER_M * sin, PX_PER_M * cos, (tx - minX) * PX_PER_M, (tz - minZ) * PX_PER_M);
      const plan = linkedPlans[i];
      if (room.topview && plan.complete && plan.naturalWidth > 0) {
        const [x0, z0, x1, z1] = room.topview.bounds;
        b.globalAlpha = NEXT_ROOM_PLAN_ALPHA;
        b.imageSmoothingEnabled = smooth;
        b.drawImage(plan, x0, z0, x1 - x0, z1 - z0);
        b.globalAlpha = 1;
      }
      b.fillStyle = NEXT_ROOM_FLOOR;
      b.beginPath();
      for (const { v } of room.navmesh.polygons) {
        v.forEach((k, j) => {
          const [x, , z] = room.navmesh.vertices[k];
          if (j === 0) b.moveTo(x, z);
          else b.lineTo(x, z);
        });
        b.closePath();
      }
      b.fill();
      if (dots) {
        b.fillStyle = NEXT_ROOM_POI;
        for (const poi of room.pois) {
          b.beginPath();
          b.arc(poi.position[0], poi.position[2], 3 / PX_PER_M, 0, Math.PI * 2);
          b.fill();
        }
      }
      b.restore();
    });
  };
  /** Paints the room in base pixels through b's current transform; the map card paints it at its own size. */
  const paintRoom = (b: CanvasRenderingContext2D, dots: boolean, smooth = false) => {
    paintLinked(b, dots, smooth);
    if (topview && plan.complete && plan.naturalWidth > 0) {
      const [x0, y0] = toBase(topview.bounds[0], topview.bounds[1]);
      const [x1, y1] = toBase(topview.bounds[2], topview.bounds[3]);
      // Crisp flat colours on the minimap; smoothed on the turned, enlarged map card, where 5 cm cells show as steps.
      b.imageSmoothingEnabled = smooth;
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
    if (!dots) return;
    for (const poi of currentPois) {
      const [px, py] = toBase(poi.position[0], poi.position[2]);
      b.fillStyle = poi.portal ? DOORWAY : POI;
      b.beginPath();
      b.arc(px, py, 4, 0, Math.PI * 2);
      b.fill();
    }
  };
  const drawBase = (list: Poi[]) => {
    currentPois = list;
    const b = base.getContext('2d')!;
    b.setTransform(ratio, 0, 0, ratio, 0, 0);
    b.clearRect(0, 0, baseW, baseH);
    paintRoom(b, true);
    card?.repaint();
  };
  let card: ReturnType<typeof mountMapCard> | undefined;
  drawBase(pois);
  if (topview) {
    plan.onload = () => {
      drawBase(currentPois);
      card?.setOutline([...planOutline(plan, topview.bounds, toBase), ...poiOutline(), ...linkedBase()]);
    };
    plan.src = topview.url;
  }

  let path: Vec3[] | null = null;
  const linkedBase = () => linked.flatMap((room) => linkedOutline(room).map(([x, z]) => toBase(x, z)));
  const poiOutline = () => currentPois.map(({ position: [x, , z] }) => toBase(x, z));
  // Until the plan arrives (or without one), the walkable floor stands in for the room's outline.
  const outline = [...navmesh.vertices.map(([x, , z]) => toBase(x, z)), ...poiOutline(), ...linkedBase()];
  // Linked rooms' names and places, labelled in grey on the map card (not tappable: routes stay in this room).
  const linkedLabels = linked.flatMap((room) => {
    const pts = room.navmesh.vertices.map(([x, , z]) => place(room.placement, x, z));
    const [cx, cz] = [pts.reduce((s, p) => s + p[0], 0) / pts.length, pts.reduce((s, p) => s + p[1], 0) / pts.length];
    return [
      { name: room.name, x: cx, z: cz, room: true },
      ...room.pois.map((poi) => {
        const [x, z] = place(room.placement, poi.position[0], poi.position[2]);
        return { name: poi.name, x, z, room: false };
      }),
    ];
  });
  card = mountMapCard(
    container,
    touch,
    paintRoom,
    outline,
    actions,
    () => currentPois,
    (px, py) => [minX + px / PX_PER_M, minZ + py / PX_PER_M],
    linkedLabels,
  );
  const mapCard = card;
  canvas.addEventListener('click', () => mapCard.toggle());
  canvas.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' || event.key === ' ') mapCard.toggle();
  });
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
      if (path) drawRoute(ctx, path, toMap);
      ctx.restore();
      drawYou(ctx, SIZE_PX / 2, SIZE_PX / 2, heading(camera));
      mapCard.draw(camera, path, toBase);
    },
    route(points) {
      path = points;
    },
    setPois: drawBase,
    toggleCard: () => mapCard.toggle(),
  };
}

/**
 * The whole room on a card in the middle of the screen, live: your arrow and the route move as you walk.
 * Tap walkable floor or a POI to mark a spot, then auto-walk or teleport there. Only ×, N or the minimap
 * close it, so you can keep exploring with it open. The map is turned so the room's long side runs across:
 * a wide rectangle, cropped to the room.
 */
function mountMapCard(
  container: HTMLElement,
  touch: boolean,
  paintRoom: (ctx: CanvasRenderingContext2D, dots: boolean, smooth: boolean) => void,
  outline: [number, number][],
  actions: MapCardActions,
  pois: () => Poi[],
  fromBase: (px: number, py: number) => [number, number],
  linkedLabels: { name: string; x: number; z: number; room: boolean }[] = [],
) {
  const ratio = window.devicePixelRatio || 1;
  let { angle, box } = alignedBox(outline, CARD_MARGIN_M * PX_PER_M);
  // The area the card is centred in: on phones it keeps clear of the joystick and the minimap corners.
  const area = document.createElement('div');
  area.className = touch ? 'map-card-area touch' : 'map-card-area';
  area.hidden = true;
  const card = document.createElement('section');
  card.className = 'map-card';
  card.setAttribute('aria-label', 'Map of the whole room');
  card.innerHTML = `
    <header><h2>Room map</h2><div class="map-card-tools"><button class="zoom-in" aria-label="Zoom in">+</button><button class="zoom-out" aria-label="Zoom out">−</button><button class="zoom-reset" aria-label="Show the whole room">⟲</button><button class="close" aria-label="Close the map">×</button></div></header>
    <div class="map-card-frame"><canvas></canvas></div>
    <ul class="map-card-legend">
      <li><i style="background:${YOU}"></i>You</li>
      <li><i style="background:${POI}"></i>Place</li>
      <li><i style="background:${DOORWAY}"></i>Doorway</li>
      <li><i style="background:${ROUTE}"></i>Route</li>${linkedLabels.length ? `<li><i style="background:${NEXT_ROOM_POI}"></i>Next room</li>` : ''}
    </ul>
    <p class="map-card-hint"></p>
    <div class="map-card-actions"><button class="walk">Auto-walk</button><button class="teleport">Teleport</button></div>`;
  area.append(card);
  container.append(area);
  const $ = <T extends Element>(selector: string) => card.querySelector(selector) as T;
  const canvas = $<HTMLCanvasElement>('canvas');
  const hint = $<HTMLParagraphElement>('.map-card-hint');
  const buttons = $<HTMLDivElement>('.map-card-actions');

  // Base pixels -> card CSS pixels: turned so the room lies wide, cropped to it, scaled to fit (fitted), then
  // zoomed and panned (view). Only the room is redrawn bigger: dots, labels and the arrow keep their size.
  let fitted = new DOMMatrix();
  let toCard = new DOMMatrix();
  let view: View = { zoom: 1, x: 0, y: 0 };
  let cardW = 0;
  let cardH = 0;
  let dirty = false; // the room needs repainting for a new zoom; done on the next frame
  const setView = (next: View) => {
    view = next;
    toCard = new DOMMatrix().translate(view.x, view.y).scale(view.zoom).multiply(fitted);
    dirty = true;
  };
  let marked: { spot: Vec3; poi: Poi | null } | null = null;
  const showMarked = () => {
    const verb = touch ? 'Tap' : 'Click';
    hint.textContent = !marked
      ? `${verb} the blue floor or a place to mark a spot.`
      : marked.poi
        ? `Marked: ${marked.poi.name}`
        : 'Marked: a spot on the floor';
    buttons.hidden = !marked;
  };
  const fit = () => {
    const room = area.getBoundingClientRect();
    const chrome = 170; // header, legend, hint, buttons and padding around the map
    const [w, h] = [box.maxX - box.minX, box.maxY - box.minY];
    const scale = Math.min(
      Math.min(room.width - 40, CARD_MAX_W_PX) / w,
      Math.min(room.height - chrome, window.innerHeight * CARD_MAX_H_FRACTION) / h,
    );
    fitted = new DOMMatrix()
      .scale(scale)
      .translate(-box.minX, -box.minY)
      .rotate((angle * 180) / Math.PI);
    [cardW, cardH] = [w * scale, h * scale];
    setView({ zoom: 1, x: 0, y: 0 });
    canvas.style.width = `${w * scale}px`;
    canvas.style.height = `${h * scale}px`;
    canvas.width = roomCanvas.width = Math.round(w * scale * ratio);
    canvas.height = roomCanvas.height = Math.round(h * scale * ratio);
    repaint();
  };
  // The room at card size, painted when the card opens or the room changes, not every frame: sharp, not enlarged.
  const roomCanvas = document.createElement('canvas');
  const repaint = () => {
    if (area.hidden) return;
    const r = roomCanvas.getContext('2d')!;
    r.setTransform(1, 0, 0, 1, 0, 0);
    r.clearRect(0, 0, roomCanvas.width, roomCanvas.height);
    r.setTransform(new DOMMatrix().scale(ratio).multiply(toCard));
    paintRoom(r, false, true);
    dirty = false;
  };
  const zoomBy = (factor: number, cx = cardW / 2, cy = cardH / 2) => setView(zoomView(view, factor, cx, cy, cardW, cardH));
  $('.zoom-in').addEventListener('click', () => zoomBy(ZOOM_STEP));
  $('.zoom-out').addEventListener('click', () => zoomBy(1 / ZOOM_STEP));
  $('.zoom-reset').addEventListener('click', () => setView({ zoom: 1, x: 0, y: 0 }));
  const toggle = () => {
    area.hidden = !area.hidden;
    if (area.hidden) return;
    if (document.pointerLockElement) document.exitPointerLock(); // a cursor to tap the map with
    marked = null;
    showMarked();
    fit();
  };
  $('.close').addEventListener('click', toggle);
  window.addEventListener('resize', () => {
    if (!area.hidden) fit();
  });
  document.addEventListener('keydown', (event) => {
    if (event.target instanceof HTMLInputElement) return;
    if (event.code === 'KeyN' || (event.code === 'Escape' && !area.hidden)) toggle();
  });

  let toBaseNow: ((x: number, z: number) => [number, number]) | null = null;
  const onCard = (x: number, z: number): [number, number] => {
    const [px, py] = toBaseNow!(x, z);
    const p = toCard.transformPoint({ x: px, y: py });
    return [p.x, p.y];
  };
  // Pinch or wheel zooms, a drag pans; only a tap that barely moved marks a spot.
  const fingers = new Map<number, { x: number; y: number }>();
  let travelled = 0;
  const local = (event: PointerEvent | WheelEvent) => {
    const rect = canvas.getBoundingClientRect();
    return { x: event.clientX - rect.left, y: event.clientY - rect.top };
  };
  canvas.addEventListener('pointerdown', (event) => {
    if (fingers.size === 0) travelled = 0;
    fingers.set(event.pointerId, local(event));
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener('pointermove', (event) => {
    const last = fingers.get(event.pointerId);
    if (!last) return;
    const now = local(event);
    if (fingers.size === 1) {
      travelled += Math.hypot(now.x - last.x, now.y - last.y);
      setView(clampView({ ...view, x: view.x + now.x - last.x, y: view.y + now.y - last.y }, cardW, cardH));
    } else {
      travelled = Infinity; // a pinch is never a tap
      const other = [...fingers.entries()].find(([id]) => id !== event.pointerId)![1];
      const before = Math.hypot(last.x - other.x, last.y - other.y);
      const after = Math.hypot(now.x - other.x, now.y - other.y);
      if (before > 0) zoomBy(after / before, (now.x + other.x) / 2, (now.y + other.y) / 2);
    }
    fingers.set(event.pointerId, now);
  });
  const lift = (event: PointerEvent) => fingers.delete(event.pointerId);
  canvas.addEventListener('pointerup', lift);
  canvas.addEventListener('pointercancel', lift);
  canvas.addEventListener(
    'wheel',
    (event) => {
      event.preventDefault(); // zoom the map, not the page
      const at = local(event);
      zoomBy(Math.exp(-event.deltaY * 0.0015), at.x, at.y);
    },
    { passive: false },
  );
  canvas.addEventListener('click', (event) => {
    if (!toBaseNow || travelled > TAP_SLOP_PX) return; // the end of a drag or pinch
    const rect = canvas.getBoundingClientRect();
    const [cx, cy] = [event.clientX - rect.left, event.clientY - rect.top];
    // A place first: they often stand on desks or walls, off the floor.
    let nearest: Poi | null = null;
    let best = POI_TAP_PX;
    for (const poi of pois()) {
      const [px, py] = onCard(poi.position[0], poi.position[2]);
      const d = Math.hypot(px - cx, py - cy);
      if (d < best) [nearest, best] = [poi, d];
    }
    const spot = nearest ? actions.nearPoi(nearest) : null;
    if (nearest && spot) {
      marked = { spot, poi: nearest };
    } else {
      const b = toCard.inverse().transformPoint({ x: cx, y: cy });
      const floor = actions.snap(...fromBase(b.x, b.y));
      if (floor) marked = { spot: floor, poi: null }; // a tap off the floor keeps the last mark
    }
    showMarked();
  });
  $('.walk').addEventListener('click', () => marked && actions.walk(marked.spot, marked.poi));
  $('.teleport').addEventListener('click', () => marked && actions.teleport(marked.spot, marked.poi));

  return {
    toggle,
    repaint,
    /** A better outline of the room (the plan's drawn pixels), once it's known. */
    setOutline(points: [number, number][]) {
      ({ angle, box } = alignedBox(points, CARD_MARGIN_M * PX_PER_M));
      if (!area.hidden) fit();
    },
    draw(camera: THREE.Camera, path: Vec3[] | null, toBase: (x: number, z: number) => [number, number]) {
      toBaseNow = toBase;
      if (area.hidden) return;
      if (dirty) repaint();
      const ctx = canvas.getContext('2d')!;
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(roomCanvas, 0, 0);
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      if (path) drawRoute(ctx, path, onCard);
      ctx.font = '600 11px system-ui, sans-serif';
      ctx.textBaseline = 'middle';
      ctx.lineJoin = 'round';
      for (const label of linkedLabels) {
        const [px, py] = onCard(label.x, label.z);
        ctx.font = label.room ? '700 14px system-ui, sans-serif' : '600 11px system-ui, sans-serif';
        const width = ctx.measureText(label.name).width;
        const lx = label.room ? px - width / 2 : px + 7 + width > cardW ? px - 7 - width : px + 7;
        if (!label.room) {
          ctx.fillStyle = NEXT_ROOM_POI;
          ctx.beginPath();
          ctx.arc(px, py, 3.5, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.strokeStyle = 'rgba(0, 0, 0, 0.8)';
        ctx.lineWidth = 3;
        ctx.strokeText(label.name, lx, py);
        ctx.fillStyle = label.room ? '#ddd' : '#bbb';
        ctx.fillText(label.name, lx, py);
      }
      ctx.font = '600 11px system-ui, sans-serif';
      for (const poi of pois()) {
        const [px, py] = onCard(poi.position[0], poi.position[2]);
        ctx.fillStyle = poi.portal ? DOORWAY : POI;
        ctx.beginPath();
        ctx.arc(px, py, 4.5, 0, Math.PI * 2);
        ctx.fill();
        const width = ctx.measureText(poi.name).width;
        const lx = px + 7 + width > cardW ? px - 7 - width : px + 7; // near the right edge, label on the left
        ctx.strokeStyle = 'rgba(0, 0, 0, 0.8)';
        ctx.lineWidth = 3;
        ctx.strokeText(poi.name, lx, py);
        ctx.fillStyle = '#fff';
        ctx.fillText(poi.name, lx, py);
      }
      if (marked) {
        const [mx, my] = onCard(marked.spot[0], marked.spot[2]);
        ctx.strokeStyle = ROUTE;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.arc(mx, my, 8, 0, Math.PI * 2);
        ctx.stroke();
      }
      const [yx, yy] = onCard(camera.position.x, camera.position.z);
      drawYou(ctx, yx, yy, heading(camera) + angle);
    },
  };
}
