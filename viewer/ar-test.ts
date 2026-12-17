// Throwaway AR test (not part of the app): line up by standing on two POI view spots, then route from wherever the phone is.
// Rooms joined to this one by two or more doors come along, placed by those doors (as on the joined minimap).
import * as THREE from 'three';
import { arrivalPhotoUrl, loadScene, type Poi, type Vec3 } from './src/scene/loader';
import { Pathfinder, routeLength } from './src/nav/pathfinder';
import { createRouteLine } from './src/nav/routeLine';
import { createPins } from './src/poi/pins';
import { EYE_HEIGHT_M, NavmeshGuard } from './src/controls/navmeshGuard';
import { createPoiSearch, type Found } from './src/poi/search';
import { loadLinkedRooms, place, unplace } from './src/scene/linkedRooms';
import { crossRoute, type FindPath } from './src/nav/crossRoute';
import { turnCue } from './src/nav/turnCue';
import { formatDistance } from './src/ui/routeStatus';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const status = $('status');
const info = $('info');
const sceneName = new URLSearchParams(location.search).get('scene') ?? 'clite-ma400';

const bundle = await loadScene(sceneName);
const linked = await loadLinkedRooms(sceneName, bundle.pois);

// Everything below is in this room's frame. A linked room converts to and from its own frame for walking checks.
type Room = { scene: string; guard: NavmeshGuard; pathfinder: Pathfinder; toHome: (v: Vec3) => Vec3; fromHome: (v: Vec3) => Vec3 };
const home: Room = {
  scene: sceneName,
  guard: new NavmeshGuard(bundle.navmesh!, bundle.floor),
  pathfinder: new Pathfinder(bundle.navmesh!, bundle.floor),
  toHome: (v) => v,
  fromHome: (v) => v,
};
const rooms: Room[] = [
  home,
  ...linked.map((r): Room => ({
    scene: r.scene,
    guard: new NavmeshGuard(r.navmesh, r.floor),
    pathfinder: new Pathfinder(r.navmesh, r.floor),
    toHome: ([x, y, z]) => {
      const [a, b] = place(r.placement, x, z);
      return [a, y, b];
    },
    fromHome: ([x, y, z]) => {
      const [a, b] = unplace(r.placement, x, z);
      return [a, y, b];
    },
  })),
];
// Every place in every room, placed into this room's frame; linked ones say which room they're in.
const roomOf = new Map<Poi, Room>();
const allPois: Found[] = [...bundle.pois];
for (const p of bundle.pois) roomOf.set(p, home);
linked.forEach((r, i) => {
  const room = rooms[i + 1];
  for (const p of r.pois) {
    const placed: Found = {
      ...p,
      position: room.toHome(p.position),
      view: p.view && { position: room.toHome(p.view.position), target: room.toHome(p.view.target) },
      room: { scene: r.scene, name: r.name },
    };
    allPois.push(placed);
    roomOf.set(placed, room);
  }
});
const pois = allPois.filter((p) => p.view); // line-up spots need a standing point
const supported = await navigator.xr?.isSessionSupported('immersive-ar').catch(() => false);
status.textContent = supported ? '' : 'AR is not available here. Open this page in Chrome over https.';

/** The walkable floor point nearest (x, z) in `room`. */
function onFloorIn(room: Room, x: number, z: number): Vec3 {
  const [lx, , lz] = room.fromHome([x, 0, z]);
  const p = room.guard.nearestPosition(lx, lz); // at eye height
  return room.toHome([p.x, p.y - EYE_HEIGHT_M, p.z]);
}
/** The room whose floor (x, z) is on, or nearest to. */
function roomAt(x: number, z: number): Room {
  let best = home;
  let bestGap = Infinity;
  for (const room of rooms) {
    const [fx, , fz] = onFloorIn(room, x, z);
    const gap = Math.hypot(fx - x, fz - z);
    if (gap < bestGap) [best, bestGap] = [room, gap];
  }
  return best;
}
const finder = (room: Room): FindPath => (a, b) => room.pathfinder.findPath(room.fromHome(a), room.fromHome(b))?.map(room.toHome) ?? null;
/** A route from where you stand to `goal` in `goalRoom`: straight there, or through the doors between the rooms. */
function routeTo(x: number, z: number, goalRoom: Room, goal: Vec3): Vec3[] | null {
  const room = roomAt(x, z);
  const from = onFloorIn(room, x, z);
  if (room === goalRoom) return finder(room)(from, goal);
  const doors = allPois.flatMap((d) => {
    if (roomOf.get(d) !== room || d.portal?.scene !== goalRoom.scene) return [];
    const arrive = allPois.find((a) => roomOf.get(a) === goalRoom && a.id === d.portal!.arrive);
    if (!arrive) return [];
    return [{ door: onFloorIn(room, d.position[0], d.position[2]), arrive: onFloorIn(goalRoom, arrive.position[0], arrive.position[2]) }];
  });
  return crossRoute(from, goal, finder(room), finder(goalRoom), doors);
}

const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
renderer.xr.enabled = true;
renderer.xr.setReferenceSpaceType('local-floor');
document.body.appendChild(renderer.domElement);
const root = new THREE.Scene();
const camera = new THREE.PerspectiveCamera();
// Scene coordinates live inside `anchor`; "I'm here" sets its yaw + offset so the start view spot lands on the phone.
const anchor = new THREE.Scene();
anchor.visible = false;
root.add(anchor);
const route = createRouteLine(anchor);
// Every POI: its name, a ball on the marked point and a stalk to the floor, so its place is readable.
createPins(anchor, allPois);
// The viewer's labels keep one size on screen; in AR that reads as sliding, so give them a real size.
anchor.traverse((o) => {
  if (o instanceof THREE.Sprite) {
    o.material.sizeAttenuation = true;
    o.scale.multiplyScalar(3); // 15 cm tall
  }
});
const pinGeometry = new THREE.SphereGeometry(0.06, 12, 8);
// A soft halo round each ball: white in the texture, so the sprite's colour tints it.
const halo = document.createElement('canvas');
halo.width = halo.height = 64;
const ctx = halo.getContext('2d')!;
const fade = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
fade.addColorStop(0, 'rgba(255,255,255,1)');
fade.addColorStop(0.35, 'rgba(255,255,255,0.5)');
fade.addColorStop(1, 'rgba(255,255,255,0)');
ctx.fillStyle = fade;
ctx.fillRect(0, 0, 64, 64);
const haloTexture = new THREE.CanvasTexture(halo);
const balls = allPois.map((p) => {
  const ball = new THREE.Mesh(pinGeometry, new THREE.MeshBasicMaterial({ color: 0xffaa00, transparent: true }));
  const glow = new THREE.Sprite(
    new THREE.SpriteMaterial({ map: haloTexture, color: 0xffaa00, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }),
  );
  glow.scale.setScalar(0.45); // metres; a child of the ball, so the destination's is twice as big
  glow.onBeforeRender = () => {
    glow.material.opacity = 0.7 + 0.3 * Math.sin((performance.now() / 1500) * Math.PI * 2); // breathes
  };
  ball.add(glow);
  ball.position.fromArray(p.position);
  const floor = onFloorIn(roomOf.get(p)!, p.position[0], p.position[2])[1];
  const stalk = new THREE.BufferGeometry().setFromPoints([
    ball.position.clone(),
    new THREE.Vector3(p.position[0], floor, p.position[2]),
  ]);
  anchor.add(ball, new THREE.Line(stalk, new THREE.LineBasicMaterial({ color: 0xffaa00 })));
  return { poi: p, ball, glow };
});

// Chevrons on the floor along the route ahead, pointing the way, with a pulse running forward along them.
const CHEVRONS = 24;
const CHEVRON_GAP_M = 0.8;
const CHEVRON_FROM_M = 1; // the first one this far ahead, not under your feet
const chevronGeometry = new THREE.ShapeGeometry(
  new THREE.Shape([[-0.15, -0.1], [0, 0.05], [0.15, -0.1], [0.15, 0], [0, 0.15], [-0.15, 0]].map(([x, y]) => new THREE.Vector2(x, y))),
).rotateX(-Math.PI / 2); // flat on the floor, pointing along -z
const chevrons = new THREE.InstancedMesh(
  chevronGeometry,
  new THREE.MeshBasicMaterial({ side: THREE.DoubleSide, transparent: true, opacity: 0.9, depthWrite: false }),
  CHEVRONS,
);
chevrons.count = 0;
chevrons.frustumCulled = false; // instances span the route; the mesh's own bounds don't
anchor.add(chevrons);
let start: Poi = pois[0];
let second: Poi = pois[Math.min(1, pois.length - 1)];
let first: THREE.Vector3 | null = null; // where the phone was on the first spot
let note = ''; // why the last tap was refused, or how well the two spots matched
let dest: Found | null = pois[Math.min(1, pois.length - 1)] ?? null;
let path: Vec3[] | null = null;
let lastRoute = 0;
let floorY = Infinity; // lowest flat surface seen this session: the real floor, not the phone's guess
let hitSource: XRHitTestSource | null = null;
const yaw = (x: number, z: number) => Math.atan2(x, z);
const LABEL_NEAR_M = 8; // other places' names show only this close, so the view isn't a wall of labels
const GREEN = '#5cf082';
const AMBER = '#ffaa00';

// Labels from createPins: which place each belongs to, to show only the destination's and nearby ones.
const labels: THREE.Sprite[] = [];
anchor.traverse((o) => {
  if (o instanceof THREE.Sprite && o.userData.poi) labels.push(o);
});

/** The destination stands out: big and green. The rest are small and dimmed. Null clears the route. */
function setDest(poi: Found | null) {
  dest = poi;
  path = null;
  route.clear();
  chevrons.count = 0;
  lastRoute = 0;
  for (const { poi: p, ball, glow } of balls) {
    const on = p === poi;
    ball.material.color.set(on ? GREEN : AMBER);
    glow.material.color.set(on ? GREEN : AMBER);
    ball.material.opacity = on ? 1 : 0.6;
    ball.scale.setScalar(on ? 2 : 0.7);
  }
  drawSetupPlan();
}

/** A search box over `list`; tapping it with nothing typed lists every place (the fallback if typing is awkward). */
const nameOf = (poi: Found) => (poi.room ? `${poi.name} · ${poi.room.name}` : poi.name);
function pickField(host: HTMLElement, label: string, list: Found[], onPick: (poi: Found) => void) {
  const search = createPoiSearch(list);
  const wrap = document.createElement('label');
  wrap.textContent = label;
  const input = document.createElement('input');
  input.type = 'search';
  input.autocomplete = 'off';
  input.placeholder = 'Type to search';
  const results = document.createElement('ul');
  wrap.append(input);
  host.append(wrap, results);
  const show = (items: Found[]) =>
    results.replaceChildren(
      ...items.map((poi) => {
        const item = document.createElement('li');
        item.textContent = nameOf(poi);
        // pointerdown, not click: the input's blur would clear the list first.
        item.addEventListener('pointerdown', (event) => {
          event.preventDefault();
          input.value = nameOf(poi);
          results.replaceChildren();
          input.blur();
          onPick(poi);
        });
        return item;
      }),
    );
  input.addEventListener('focus', () => {
    input.select();
    show(list);
  });
  input.addEventListener('input', () => show(input.value.trim() ? search(input.value) : list));
  input.addEventListener('blur', () => results.replaceChildren());
  return {
    input,
    set(poi: Found | null) {
      input.value = poi ? nameOf(poi) : '';
    },
  };
}

// The room from above (topview.png), with marks on it: in setup and, small, in AR.
const plan = new Image();
const topview = bundle.manifest.topview;
const homeBounds = topview?.bounds_xz ?? planBounds(bundle.navmesh!.vertices.map(([x, , z]) => [x, z]));
if (topview) {
  plan.onload = () => drawSetupPlan();
  plan.src = `${bundle.baseUrl}/${topview.file}`;
}
// Linked rooms' plans, dimmed, turned and shifted into place (as on the joined minimap).
const linkedPlans = linked.map((r) => {
  const img = new Image();
  if (r.topview) {
    img.onload = () => drawSetupPlan();
    img.src = r.topview.url;
  }
  const own = r.topview?.bounds ?? planBounds(r.navmesh.vertices.map(([x, , z]) => [x, z]));
  return { img, own, placement: r.placement };
});
const bounds = planBounds([
  [homeBounds[0], homeBounds[1]],
  [homeBounds[2], homeBounds[3]],
  ...linkedPlans.flatMap(({ own: [a, b, c, d], placement }) =>
    [[a, b], [c, b], [a, d], [c, d]].map(([x, z]) => place(placement, x, z)),
  ),
]);
function planBounds(points: [number, number][]): [number, number, number, number] {
  const xs = points.map((p) => p[0]);
  const zs = points.map((p) => p[1]);
  return [Math.min(...xs), Math.min(...zs), Math.max(...xs), Math.max(...zs)];
}
type Mark = { x: number; z: number; color: string; text?: string };
function drawPlan(canvas: HTMLCanvasElement, cssWidth: number, marks: Mark[]) {
  const [x0, z0, x1, z1] = bounds;
  const s = cssWidth / (x1 - x0);
  const ratio = window.devicePixelRatio || 1;
  const [w, h] = [cssWidth, (z1 - z0) * s];
  if (canvas.width !== Math.round(w * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;
  }
  const c = canvas.getContext('2d')!;
  c.setTransform(ratio, 0, 0, ratio, 0, 0);
  c.clearRect(0, 0, w, h);
  for (const { img, own: [a, b, cx, d], placement: p } of linkedPlans) {
    if (!img.complete || img.naturalWidth === 0) continue;
    c.save();
    c.globalAlpha = 0.6;
    c.transform(s * p.cos, s * p.sin, -s * p.sin, s * p.cos, (p.tx - x0) * s, (p.tz - z0) * s);
    c.drawImage(img, a, b, cx - a, d - b);
    c.restore();
  }
  if (plan.complete && plan.naturalWidth > 0) {
    const [a, b, cx, d] = homeBounds;
    c.drawImage(plan, (a - x0) * s, (b - z0) * s, (cx - a) * s, (d - b) * s);
  }
  const r = Math.max(5, cssWidth / 30);
  for (const m of marks) {
    const [px, py] = [(m.x - x0) * s, (m.z - z0) * s];
    c.fillStyle = m.color;
    c.strokeStyle = '#000';
    c.lineWidth = 2;
    c.beginPath();
    c.arc(px, py, r, 0, Math.PI * 2);
    c.fill();
    c.stroke();
    if (m.text) {
      c.fillStyle = '#000';
      c.font = `bold ${Math.round(r * 1.4)}px system-ui`;
      c.textAlign = 'center';
      c.textBaseline = 'middle';
      c.fillText(m.text, px, py + 1);
    }
  }
}
const spotMark = (poi: Poi, text: string, color = '#fff'): Mark => ({ x: poi.view!.position[0], z: poi.view!.position[2], color, text });
const destMark = (): Mark[] => (dest ? [{ x: dest.position[0], z: dest.position[2], color: GREEN }] : []);
// Same query as the landscape rules in ar-test.html.
const landscape = window.matchMedia('(orientation: landscape) and (max-height: 540px)');
const arPlanWidth = () => (document.body.classList.contains('wide') ? 100 : 120);
function drawSetupPlan() {
  // As wide as fits, but never taller than ~60% of the screen (a long room on a phone on its side).
  const [x0, z0, x1, z1] = bounds;
  const across = landscape.matches ? window.innerWidth / 2 - 32 : Math.min(window.innerWidth - 32, 480);
  const width = Math.min(across, window.innerHeight * 0.6 * ((x1 - x0) / (z1 - z0)));
  drawPlan($('setupPlan'), width, [...destMark(), spotMark(start, '1'), spotMark(second, '2')]);
  const apart = Math.hypot(start.view!.position[0] - second.view!.position[0], start.view!.position[2] - second.view!.position[2]);
  $('warn').textContent = apart < 1 ? 'Pick two line-up spots at least 1 m apart.' : '';
}

window.addEventListener('resize', () => drawSetupPlan()); // turning the phone
const destField = pickField($('destPick'), 'Where do you want to go?', allPois, setDest);
const startField = pickField($('startPick'), '① First line-up spot', pois, (p) => ((start = p), drawSetupPlan()));
const secondField = pickField($('secondPick'), '② Second line-up spot', pois, (p) => ((second = p), drawSetupPlan()));
const arField = pickField($('arPick'), 'Where to?', allPois, setDest);
destField.set(dest);
startField.set(start);
secondField.set(second);
setDest(dest);

// Two taps on two known spots: direction and size come from where you stood, not from how you held the phone.
$('here').onclick = () => {
  const phone = new THREE.Vector3().setFromMatrixPosition(renderer.xr.getCamera().matrixWorld);
  if (anchor.visible) {
    anchor.visible = false; // realign: start over at the first spot
    first = null;
    route.clear();
    path = null;
    note = '';
    return;
  }
  if (!first) {
    first = phone;
    note = '';
    return;
  }
  const [ax, , az] = start.view!.position;
  const [bx, , bz] = second.view!.position;
  const walked = Math.hypot(phone.x - first.x, phone.z - first.z);
  const mapped = Math.hypot(bx - ax, bz - az);
  const ratio = walked / mapped;
  // Far off means a wrong spot (or a tap without walking), not a slightly wrong scene scale.
  if (!(ratio > 0.75 && ratio < 1.33)) {
    note = `You moved ${walked.toFixed(1)} m, the spots are ${mapped.toFixed(1)} m apart. Check the spot and tap again.`;
    return;
  }
  anchor.rotation.y = yaw(phone.x - first.x, phone.z - first.z) - yaw(bx - ax, bz - az);
  anchor.scale.setScalar(ratio);
  // Pin the midpoints together, so a sloppy stance is shared between both spots.
  const mid = new THREE.Vector3((ax + bx) / 2, 0, (az + bz) / 2)
    .multiplyScalar(ratio)
    .applyAxisAngle(new THREE.Vector3(0, 1, 0), anchor.rotation.y);
  anchor.position.set((first.x + phone.x) / 2 - mid.x, Number.isFinite(floorY) ? floorY : 0, (first.z + phone.z) / 2 - mid.z);
  anchor.visible = true;
  note = `Size match ${Math.round(ratio * 100)}%${Number.isFinite(floorY) ? '' : ', floor not found'}`;
  lastRoute = 0; // redraw from the new position at once
};

$('go').onclick = async () => {
  if ($('warn').textContent) return;
  first = null;
  note = '';
  anchor.visible = false;
  setDest(dest);
  arField.set(dest);
  const session = await navigator.xr!.requestSession('immersive-ar', {
    requiredFeatures: ['local-floor'],
    optionalFeatures: ['dom-overlay', 'hit-test'],
    domOverlay: { root: $('overlay') },
  } as XRSessionInit);
  $('overlay').style.display = 'flex';
  session.addEventListener('end', () => {
    $('overlay').style.display = 'none';
    turn = 0;
    document.body.classList.remove('turned', 'wide');
    destField.set(dest); // a destination picked in AR is the one set up next time
  });
  await renderer.xr.setSession(session);
  floorY = Infinity;
  hitSource = null;
  // A ray 45 degrees below where the phone looks, so an upright phone still sees the floor.
  const space = await session.requestReferenceSpace('viewer');
  const offsetRay = new XRRay({ x: 0, y: 0, z: 0 }, { x: 0, y: -1, z: -1 });
  hitSource = (await session.requestHitTestSource?.({ space, offsetRay })?.catch(() => undefined)) ?? null;
};
$('exit').onclick = () => void renderer.xr.getSession()?.end();
$('cancel').onclick = () => {
  setDest(null);
  arField.set(null);
};
$('again').onclick = () => {
  setDest(null);
  arField.set(null);
  arField.input.focus();
};

/** The door photo for a line-up spot, if we have one (only doorways do). */
function showPhoto(poi: Poi | null) {
  const img = $<HTMLImageElement>('photo');
  if (!poi) return void (img.style.display = 'none');
  const url = arrivalPhotoUrl(roomOf.get(poi)!.scene, poi.id);
  if (img.dataset.for !== poi.id) {
    img.dataset.for = poi.id;
    img.style.display = 'none';
    img.onload = () => (img.style.display = 'block');
    img.onerror = () => (img.style.display = 'none');
    img.src = url;
  }
}

const placer = new THREE.Object3D();
const shade = new THREE.Color();
function layChevrons(path: Vec3[], scale: number, now: number) {
  let n = 0;
  let along = 0;
  let nextAt = CHEVRON_FROM_M / scale;
  for (let i = 1; i < path.length && n < CHEVRONS; i++) {
    const [a, b] = [path[i - 1], path[i]];
    const [dx, dz] = [b[0] - a[0], b[2] - a[2]];
    const len = Math.hypot(dx, dz);
    while (len > 1e-6 && nextAt <= along + len && n < CHEVRONS) {
      const t = (nextAt - along) / len;
      placer.position.set(a[0] + dx * t, a[1] + (b[1] - a[1]) * t + 0.03, a[2] + dz * t);
      placer.rotation.set(0, Math.atan2(-dx, -dz), 0);
      placer.updateMatrix();
      chevrons.setMatrixAt(n, placer.matrix);
      chevrons.setColorAt(n, shade.set(GREEN).multiplyScalar(0.45 + 0.55 * (0.5 + 0.5 * Math.sin(now / 150 - n * 0.9))));
      n++;
      nextAt += CHEVRON_GAP_M / scale;
    }
    along += len;
  }
  chevrons.count = n;
  chevrons.instanceMatrix.needsUpdate = true;
  if (chevrons.instanceColor) chevrons.instanceColor.needsUpdate = true;
}

// Held on its side with the screen still portrait (auto-rotate off): turn the overlay ourselves, from the camera's roll.
let turn = 0; // degrees: 0, 90 (screen's right edge up) or -90
function orient(cam: THREE.Camera) {
  const q = new THREE.Quaternion().setFromRotationMatrix(cam.matrixWorld);
  const right = new THREE.Vector3(1, 0, 0).applyQuaternion(q).y;
  const up = new THREE.Vector3(0, 1, 0).applyQuaternion(q).y;
  // 1.5× margins so it doesn't flicker near 45°; flat (facing the floor or ceiling) keeps what it had.
  const next = Math.abs(right) > 1.5 * Math.abs(up) ? (right > 0 ? 90 : -90) : Math.abs(up) > 1.5 * Math.abs(right) ? 0 : turn;
  if (next !== turn) {
    turn = next;
    document.body.style.setProperty('--turn', `${turn}deg`);
  }
  document.body.classList.toggle('turned', turn !== 0);
  document.body.classList.toggle('wide', turn !== 0 || landscape.matches);
}

/** Every frame: line-up steps, or (lined up) the route from where the phone is, the chevrons and the next turn. */
function guide(now: number) {
  const cam = renderer.xr.getCamera();
  const phone = new THREE.Vector3().setFromMatrixPosition(cam.matrixWorld);
  orient(cam);
  $('here').textContent = anchor.visible ? 'Line up again' : "I'm here";
  if (!anchor.visible) {
    $('cancel').hidden = $('again').hidden = true;
    const spot = first ? second : start;
    const blink = Math.sin(now / 200) > 0 ? GREEN : '#fff';
    drawPlan($('arPlan'), arPlanWidth(), [...destMark(), spotMark(start, '1', first ? '#888' : blink), ...(first ? [spotMark(second, '2', blink)] : [])]);
    showPhoto(spot);
    let step = first
      ? `Step 2 of 2: walk to "${second.name}" (② on the map), then tap "I'm here".`
      : `Step 1 of 2: stand on "${start.name}" (① on the map), then tap "I'm here".`;
    if (first) {
      const mapped = Math.hypot(second.view!.position[0] - start.view!.position[0], second.view!.position[2] - start.view!.position[2]);
      step += `\nWalked ${formatDistance(Math.hypot(phone.x - first.x, phone.z - first.z))} of about ${formatDistance(mapped)}`;
    }
    info.textContent = note ? `${step}\n${note}` : step;
    return;
  }
  showPhoto(null);
  const here = anchor.worldToLocal(phone.clone());
  const scale = anchor.scale.x;
  drawPlan($('arPlan'), arPlanWidth(), [...destMark(), { x: here.x, z: here.z, color: '#4af' }]);
  for (const label of labels) {
    const poi = label.userData.poi as Poi;
    label.visible = poi === dest || Math.hypot(poi.position[0] - here.x, poi.position[2] - here.z) * scale < LABEL_NEAR_M;
  }
  if (!dest) {
    chevrons.count = 0;
    $('cancel').hidden = $('again').hidden = true;
    info.textContent = 'Lined up. Search for a place above.';
    return;
  }
  const goal = onFloorIn(roomOf.get(dest)!, dest.position[0], dest.position[2]);
  if (now - lastRoute > 500) {
    lastRoute = now;
    path = routeTo(here.x, here.z, roomOf.get(dest)!, goal) ?? path;
    if (path) route.show(path);
  }
  const arrived = Math.hypot(here.x - goal[0], here.z - goal[2]) < 1;
  if (path && !arrived) layChevrons(path, scale, now);
  else chevrons.count = 0;
  $('again').hidden = !arrived;
  $('cancel').hidden = arrived;
  if (arrived) return void (info.textContent = `You've arrived: ${nameOf(dest)}`);
  if (!path) return void (info.textContent = `No walking route to ${nameOf(dest)} from here`);
  const cue = turnCue(path, scale);
  const symbol = cue.startsWith('Turn left') ? '↰' : cue.startsWith('Turn right') ? '↱' : '↑';
  info.textContent = `${symbol} ${cue}\nto ${nameOf(dest)} · ${formatDistance(routeLength(path) * scale)}${note ? ` · ${note}` : ''}`;
}

function findFloor(frame: XRFrame) {
  if (!hitSource) return;
  const pose = frame.getHitTestResults(hitSource)[0]?.getPose(renderer.xr.getReferenceSpace()!);
  if (!pose) return;
  const q = pose.transform.orientation;
  const flat = new THREE.Vector3(0, 1, 0).applyQuaternion(new THREE.Quaternion(q.x, q.y, q.z, q.w)).y > 0.9;
  if (flat) floorY = Math.min(floorY, pose.transform.position.y);
}

renderer.setAnimationLoop((now, frame) => {
  if (frame) findFloor(frame);
  if (renderer.xr.isPresenting) guide(now);
  renderer.render(root, camera);
});
