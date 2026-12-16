// Throwaway AR test (not part of the app): line up by standing on two POI view spots, then route from wherever the phone is.
import * as THREE from 'three';
import { loadScene, type Poi, type Vec3 } from './src/scene/loader';
import { Pathfinder, routeLength } from './src/nav/pathfinder';
import { createRouteLine } from './src/nav/routeLine';
import { createPins } from './src/poi/pins';
import { NavmeshGuard } from './src/controls/navmeshGuard';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const status = $('status');
const info = $('info');
const sceneName = new URLSearchParams(location.search).get('scene') ?? 'clite-ma400';

const bundle = await loadScene(sceneName);
const pois = bundle.pois.filter((p) => p.view);
for (const id of ['start', 'second', 'dest']) {
  $<HTMLSelectElement>(id).innerHTML = pois.map((p, i) => `<option value="${i}">${p.name}</option>`).join('');
}
const supported = await navigator.xr?.isSessionSupported('immersive-ar').catch(() => false);
status.textContent = supported ? '' : 'AR is not available here. Open this page in Chrome over https.';
if (pois.length > 1) $<HTMLSelectElement>('dest').value = $<HTMLSelectElement>('second').value = '1';

const guard = new NavmeshGuard(bundle.navmesh!, bundle.floor);
const pathfinder = new Pathfinder(bundle.navmesh!, bundle.floor);
const onFloor = (x: number, z: number): Vec3 => {
  const p = guard.nearestPosition(x, z);
  return [p.x, p.y - 1.6, p.z]; // nearestPosition returns eye height (EYE_HEIGHT_M = 1.6)
};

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
createPins(anchor, bundle.pois);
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
const balls = bundle.pois.map((p) => {
  const ball = new THREE.Mesh(pinGeometry, new THREE.MeshBasicMaterial({ color: 0xffaa00 }));
  const glow = new THREE.Sprite(
    new THREE.SpriteMaterial({ map: haloTexture, color: 0xffaa00, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }),
  );
  glow.scale.setScalar(0.45); // metres; a child of the ball, so the destination's is twice as big
  glow.onBeforeRender = () => {
    glow.material.opacity = 0.7 + 0.3 * Math.sin((performance.now() / 1500) * Math.PI * 2); // breathes
  };
  ball.add(glow);
  ball.position.fromArray(p.position);
  const floor = onFloor(p.position[0], p.position[2])[1];
  const stalk = new THREE.BufferGeometry().setFromPoints([
    ball.position.clone(),
    new THREE.Vector3(p.position[0], floor, p.position[2]),
  ]);
  anchor.add(ball, new THREE.Line(stalk, new THREE.LineBasicMaterial({ color: 0xffaa00 })));
  return { id: p.id, ball, glow };
});

let start: Poi;
let second: Poi;
let first: THREE.Vector3 | null = null; // where the phone was on the first spot
let note = ''; // why the last tap was refused, or how well the two spots matched
let dest: Poi;
let path: Vec3[] | null = null;
let lastRoute = 0;
let floorY = Infinity; // lowest flat surface seen this session: the real floor, not the phone's guess
let hitSource: XRHitTestSource | null = null;
const yaw = (x: number, z: number) => Math.atan2(x, z);

// Two taps on two known spots: direction and size come from where you stood, not from how you held the phone.
$('here').onclick = () => {
  const phone = new THREE.Vector3().setFromMatrixPosition(renderer.xr.getCamera().matrixWorld);
  if (anchor.visible) {
    anchor.visible = false; // realign: start over at the first spot
    first = null;
    route.clear();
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
  start = pois[+$<HTMLSelectElement>('start').value];
  second = pois[+$<HTMLSelectElement>('second').value];
  const [a, b] = [start.view!.position, second.view!.position];
  if (Math.hypot(a[0] - b[0], a[2] - b[2]) < 1) {
    return void (status.textContent = 'Pick two line-up spots at least 1 m apart.');
  }
  first = null;
  note = '';
  dest = pois[+$<HTMLSelectElement>('dest').value];
  for (const { id, ball, glow } of balls) {
    glow.material.color.set(id === dest.id ? 0x5cf082 : 0xffaa00);
    ball.material.color.set(id === dest.id ? 0x5cf082 : 0xffaa00);
    ball.scale.setScalar(id === dest.id ? 2 : 1);
  }
  path = null;
  anchor.visible = false;
  route.clear();
  const session = await navigator.xr!.requestSession('immersive-ar', {
    requiredFeatures: ['local-floor'],
    optionalFeatures: ['dom-overlay', 'hit-test'],
    domOverlay: { root: $('overlay') },
  } as XRSessionInit);
  $('overlay').style.display = 'flex';
  session.addEventListener('end', () => ($('overlay').style.display = 'none'));
  await renderer.xr.setSession(session);
  floorY = Infinity;
  hitSource = null;
  // A ray 45 degrees below where the phone looks, so an upright phone still sees the floor.
  const space = await session.requestReferenceSpace('viewer');
  const offsetRay = new XRRay({ x: 0, y: 0, z: 0 }, { x: 0, y: -1, z: -1 });
  hitSource = (await session.requestHitTestSource?.({ space, offsetRay })?.catch(() => undefined)) ?? null;
};

/** Every half second: route from where the phone is now, then point the arrow at the next bit of it. */
function guide(now: number) {
  const arrow = $('arrow');
  $('here').textContent = anchor.visible ? 'Line looks off? Line up again' : "I'm here";
  if (!anchor.visible) {
    arrow.style.display = 'none';
    const step = first
      ? `Step 2 of 2: walk to the "${second.name}" spot, then tap "I'm here".`
      : `Step 1 of 2: stand on the "${start.name}" spot, then tap "I'm here".`;
    info.textContent = note ? `${step}\n${note}` : step;
    return;
  }
  const cam = renderer.xr.getCamera();
  const phone = new THREE.Vector3().setFromMatrixPosition(cam.matrixWorld);
  const here = anchor.worldToLocal(phone.clone());
  const goal = onFloor(dest.position[0], dest.position[2]);
  if (now - lastRoute > 500) {
    lastRoute = now;
    path = pathfinder.findPath(onFloor(here.x, here.z), goal) ?? path;
    if (path) route.show(path);
  }
  const arrived = Math.hypot(here.x - goal[0], here.z - goal[2]) < 1;
  arrow.style.display = path && !arrived ? 'block' : 'none';
  if (arrived) return void (info.textContent = `You've arrived: ${dest.name}`);
  if (!path) return void (info.textContent = `No walking route to ${dest.name} from here`);
  info.textContent = `Follow the arrow to ${dest.name}\n${(routeLength(path) * anchor.scale.x).toFixed(1)} m · ${note}`;
  const next = path.find(([x, , z]) => Math.hypot(x - here.x, z - here.z) > 0.6) ?? goal;
  const to = anchor.localToWorld(new THREE.Vector3(...next)).sub(phone);
  const ahead = cam.getWorldDirection(new THREE.Vector3());
  arrow.style.transform = `rotate(${yaw(ahead.x, ahead.z) - yaw(to.x, to.z)}rad)`;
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
