import * as THREE from 'three';
import './ui/styles.css';
import { mountNavmeshOverlay } from './admin/navmeshOverlay';
import { mountPoiEditor } from './admin/poiEditor';
import { mountRouteTool } from './admin/routeTool';
import { mountScaleTool } from './admin/scaleTool';
import { mountScreenTool } from './admin/screenTool';
import { mountSeatTool } from './admin/seatTool';
import { FirstPersonControls, WALK_SPEED_MPS } from './controls/firstPerson';
import { EYE_HEIGHT_M, NavmeshGuard, setEyeHeightFor, toFloor } from './controls/navmeshGuard';
import { WalkSounds } from './controls/sounds';
import { isTouchDevice, mountLandscapeFullscreen, mountTouchButtons, mountTouchControls } from './controls/touch';
import { walkAlong, yawGap, yawTowards } from './nav/autoWalk';
import { Directions } from './nav/directions';
import { Pathfinder, routeLength } from './nav/pathfinder';
import { createRouteLine } from './nav/routeLine';
import { cancelFlight, flyTo } from './poi/flyTo';
import { createPins } from './poi/pins';
import { createPoiSearch, type Found } from './poi/search';
import { loadScene, loadWorlds, type Poi, preloadThumbnails, type Vec3 } from './scene/loader';
import { loadLinkedRooms } from './scene/linkedRooms';
import { createScreen, loadScreen, type Screen } from './scene/screen';
import { loadSeats, seatEye } from './scene/seats';
import { createSplatViewer } from './scene/splatRenderer';
import { mountControlsHint } from './ui/controlsHint';
import { mountReticle } from './ui/reticle';
import { mountFpsCounter } from './ui/fpsCounter';
import { mountLoadingScreen } from './ui/loadingScreen';
import { mountMinimap } from './ui/minimap';
import { mountPoiCard } from './ui/poiCard';
import { mountPortalPrompt, nearestDoor, portalInReach, portalUrl } from './ui/portal';
import { formatDistance, mountRouteStatus } from './ui/routeStatus';
import { mountSearchBar } from './ui/searchBar';
import { mountSeatPicker, type SeatPicker } from './ui/seatPicker';
import { createSplash, mountSplashButton } from './ui/splash';
import { mountWorldCarousel, mountWorldsLink } from './ui/worldCarousel';

const SNAP_M = 0.3; // a map tap this close to walkable floor counts as on it
const LOOK_TAKEOVER_RAD = 0.1; // looking around this much takes the view back from an auto-walk (a nudge doesn't)
const LOOK_AWAY_RAD = (3 * Math.PI) / 4; // 135°: only looking well behind you, away from both the goal and the way ahead, stops it
const TURN_EASE_S = 0.2; // auto-walk turns to face the way it goes in about half a second
const TAP_SLOP_PX = 10; // a touch that moves further than this was a drag (look or walk), not a tap
const TAP_MS = 400;
const TAP_FLOOR_M = 0.75; // a tapped splat point this close (sideways) to walkable floor counts as on it...
const TAP_FLOOR_RISE_M = 0.3; // ...if it's no higher than this above it: not a desk top or a wall
const ROW_TOUR_MPS = 1.2; // row angle views glide along the row at a walk
const ROW_TOUR_MIN_S = 2; // short rows still take long enough to see the stage turn

async function start(app: HTMLElement, sceneName: string, params: URLSearchParams) {
  const admin = params.has('admin');
  setEyeHeightFor(sceneName);
  const loading = mountLoadingScreen(app, sceneName, params.has('via'), params.get('arrive'));
  const bundle = await loadScene(sceneName);
  const seatsLoad = loadSeats(bundle.baseUrl); // most scenes have none
  const screenLoad = loadScreen(bundle.baseUrl);
  const linkedLoad = loadLinkedRooms(sceneName, bundle.pois); // rooms through two or more doors share the map
  const guard = bundle.navmesh ? new NavmeshGuard(bundle.navmesh, bundle.floor) : null;
  // Came through a doorway: land at the POI it names (usually the doorway back) instead of the default spawn.
  const arrival = bundle.pois.find((poi) => poi.id === params.get('arrive') && poi.view);
  let startPosition: THREE.Vector3;
  if (arrival?.view) {
    const [x, y, z] = arrival.view.position;
    startPosition = guard ? guard.nearestPosition(x, z) : new THREE.Vector3(x, y, z);
  } else {
    // Without a navmesh the first camera is at the origin, already at its own height.
    startPosition = guard ? guard.spawnPosition() : new THREE.Vector3();
  }
  const viewer = await createSplatViewer(app, bundle, startPosition, loading.setProgress);
  // Seat state comes first: the map, search and taps all stand you up, and can be used as soon as they appear.
  const [seats, linked, screenSpec] = await Promise.all([seatsLoad, linkedLoad, screenLoad]);
  let screen: Screen | null = null; // the screen video, shown only while seated
  let seated = false;
  let seatPicker: SeatPicker | null = null;
  let pendingSeat: { row: number; seat: number } | null = null; // walking there: sit on arrival
  const standUp = () => {
    if (!seated) return;
    seated = false;
    screen?.hide();
    cancelFlight(); // still flying to the seat: stop there, so it doesn't land you in the seat anyway
    seatPicker?.setSeated(null);
    const camera = viewer.camera;
    if (guard) camera.position.copy(guard.nearestPosition(camera.position.x, camera.position.z));
    const euler = new THREE.Euler().setFromQuaternion(camera.quaternion, 'YXZ');
    camera.quaternion.setFromEuler(euler.set(0, euler.y, 0)); // keep facing the same way, level gaze
  };
  if (arrival) faceArrival(viewer.camera, arrival);
  loading.remove();

  const controls = new FirstPersonControls(viewer.camera, viewer.domElement);
  const sounds = new WalkSounds();
  controls.onStep = () => sounds.step();
  controls.onJump = () => sounds.jump();
  controls.onLand = () => sounds.land();
  document.addEventListener('keydown', (event) => {
    if (event.code === 'KeyM' && !(event.target instanceof HTMLInputElement)) sounds.muted = !sounds.muted;
  });
  const touch = isTouchDevice();
  mountControlsHint(app, viewer.domElement, touch);
  if (!touch) mountReticle(app, viewer.domElement);
  if (params.has('intro')) {
    // Only on arrival from the carousel: drop the flag so a refresh or a shared link skips it.
    params.delete('intro');
    history.replaceState(null, '', `?${params}`);
    const splash = createSplash(app, touch);
    splash.addEventListener('close', () => {
      if (splash.returnValue === 'ok' && !touch) void viewer.domElement.requestPointerLock();
    });
    splash.showModal();
  }
  if (touch) {
    mountTouchControls(app, viewer.domElement, controls);
    mountTouchButtons(app, controls, sounds);
    mountLandscapeFullscreen();
  }
  // The FPS counter, route banner and POI card are mounted before the search bar, so its results draw over them.
  viewer.onFrame(mountFpsCounter(app));
  const pins = createPins(viewer.scene, bundle.pois);
  let livePois = bundle.pois; // the admin POI editor can add doorways while you walk
  // A POI in a linked room we're routing to: its door is on this room's route, and going through carries it on.
  let onward: { scene: string; id: string; walk?: boolean } | null = null; // walk: Auto-walk was pressed, keep walking there
  const portalPrompt = mountPortalPrompt(app, touch, (poi) =>
    location.assign(
      onward?.scene === poi.portal!.scene ? portalUrl(poi, params, onward.id, onward.walk) : portalUrl(poi, params),
    ),
  );
  let search = createPoiSearch(bundle.pois, linked);
  const pathfinder = bundle.navmesh ? new Pathfinder(bundle.navmesh, bundle.floor) : null;
  const plan = bundle.manifest.topview;
  const minimap = bundle.navmesh
    ? mountMinimap(
        app,
        bundle.navmesh,
        bundle.pois,
        touch,
        plan ? { url: `${bundle.baseUrl}/${plan.file}`, bounds: plan.bounds_xz } : null,
        {
          snap: (x, z) => {
            if (!guard) return null;
            const spot = guard.nearestPosition(x, z);
            return Math.hypot(spot.x - x, spot.z - z) <= SNAP_M ? toFloor(spot) : null;
          },
          nearPoi: (poi) => (guard ? routeEnd(poi, guard) : null),
          walk: (to, poi) => autoWalk(to, poi?.name ?? 'the marked spot'),
          teleport: (to, poi) => teleportTo(to, poi),
        },
        linked,
      )
    : null;
  if (minimap) viewer.onFrame(() => minimap.draw(viewer.camera));
  const ribbon = createRouteLine(viewer.scene);
  // Auto-walk: the route still to walk. Steering stops it. Looking around takes over the view but keeps
  // walking, unless you look away from both the goal and the way ahead.
  let autoPath: Vec3[] | null = null;
  let lookedAway = 0;
  controls.onLook = (yaw, pitch) => {
    lookedAway += Math.abs(yaw) + Math.abs(pitch);
  };
  const autoWalk = (to: Vec3, name: string): boolean => {
    standUp();
    pendingSeat = null;
    const from = toFloor(viewer.camera.position);
    const path = pathfinder?.findPath(from, to);
    if (!path || !directions) return false;
    if (to !== routeTarget?.to) {
      routeTarget = null; // a walk from the map card: not the search's route any more
      routeStatus.offerMoves(false);
    }
    destination = name;
    directions.start(from, to);
    autoPath = path;
    lookedAway = 0;
    return true;
  };
  const teleportTo = (to: Vec3, poi: Poi | null) => {
    standUp();
    pendingSeat = null;
    autoPath = null;
    viewer.camera.position.set(to[0], to[1] + EYE_HEIGHT_M, to[2]);
    if (poi) viewer.camera.lookAt(poi.position[0], viewer.camera.position.y, poi.position[2]);
    bob.set(0, 0, 0);
    controls.stop();
    directions?.update(to); // a route in progress redraws from here
  };
  // Where the search's route goes (for a linked room: its door), so the banner can walk or jump you there.
  let routeTarget: { to: Vec3; poi: Poi; label: string } | null = null;
  const walkRoute = () => routeTarget && autoWalk(routeTarget.to, routeTarget.label);
  // Cancelling stops the route, which hides the banner.
  const routeStatus = mountRouteStatus(app, () => directions?.stop(), {
    walk: () => {
      walkRoute();
      if (onward) onward.walk = true;
    },
    teleport: () => routeTarget && teleportTo(routeTarget.to, routeTarget.poi),
  });
  let destination = '';
  const directions = pathfinder
    ? new Directions(
        pathfinder,
        {
          show: (points) => {
            ribbon.show(points);
            minimap?.route(points);
          },
          clear: () => {
            ribbon.clear();
            minimap?.route(null);
          },
        },
        (event) => {
          if (event.kind === 'route') routeStatus.route(destination, event.metres);
          else if (event.kind === 'arrived') {
            routeStatus.arrived(destination);
            const seat = pendingSeat;
            if (seat) sit(seat.row, seat.seat); // walked to the seat: now sit in it
            if (onward && routeTarget) portalPrompt.enter(routeTarget.poi); // at the door to the goal's room: go through
          }
          else {
            routeStatus.hide();
            routeTarget = null;
            pendingSeat = null;
            autoPath = null;
            onward = null;
          }
        },
      )
    : null;
  // Routes go right up to the thing, as near as the navmesh allows.
  const routeEnd = (poi: Poi, g: NavmeshGuard): Vec3 => toFloor(g.nearestPosition(poi.position[0], poi.position[2]));
  let flying = false;
  let trip = 0;
  const goTo = (found: Found) => {
    standUp();
    pendingSeat = null;
    card.hide();
    autoPath = null;
    onward = null;
    let poi: Poi = found;
    let label = found.name;
    if (found.room) {
      // In a linked room: head for the nearest (by walk) door that leads there; going through carries the goal on.
      const door = nearestDoor(livePois, found.room.scene, (d) => {
        const path = guard && pathfinder?.findPath(toFloor(viewer.camera.position), routeEnd(d, guard));
        return path ? routeLength(path) : Infinity;
      });
      if (!door) return;
      poi = door;
      label = `${found.name} (${found.room.name}) via ${door.name}`;
    }
    const carryOn = () => {
      if (found.room) onward = { scene: found.room.scene, id: found.id };
    };
    // With a navmesh, show the way and let the user walk it.
    if (directions && guard) {
      destination = label; // before start(), which reports the first distance straight away
      const to = routeEnd(poi, guard);
      if (directions.start(toFloor(viewer.camera.position), to)) {
        routeTarget = { to, poi, label };
        routeStatus.offerMoves(true);
        return carryOn(); // after start(): a failed start clears it
      }
    }
    carryOn();
    // No navmesh, or no walking route to this POI: nothing to draw, so fly there.
    flying = true;
    const thisTrip = ++trip;
    void flyTo(viewer.camera, poi, guard).then(() => {
      // A newer trip may have cancelled this one; only the latest hands control back.
      if (thisTrip === trip) flying = false;
    });
  };
  const card = mountPoiCard(app, goTo);
  mountSearchBar(app, (query, limit) => search(query, limit), goTo);
  // Came through a door on the way to a POI here: carry on to it. Dropped from the URL so a refresh doesn't.
  const gotoId = params.get('goto');
  if (gotoId) {
    const walk = params.has('walk'); // came by Auto-walk: keep walking
    params.delete('goto');
    params.delete('walk');
    history.replaceState(null, '', `?${params}`);
    const goal = bundle.pois.find((poi) => poi.id === gotoId);
    if (goal) goTo(goal);
    if (goal && walk) walkRoute();
  }

  // Seat view (scenes with a seats.json): sit in a chosen seat facing the stage, look around, stand up to walk.
  const sit = (row: number, seat: number): Promise<boolean> => {
    if (!seats) return Promise.resolve(false);
    pendingSeat = null;
    card.hide();
    directions?.stop();
    autoPath = null;
    seated = true;
    seatPicker?.setSeated({ row, seat });
    screen?.show(); // here, in the click that sat you down, so the browser allows sound
    const eye = seatEye(seats.rows[row - 1], seat, bundle.floor);
    // flyTo without the navmesh guard: seats are off the walkable floor on purpose.
    const seatView: Poi = { id: 'seat', name: 'Seat', position: seats.stage, view: { position: eye, target: seats.stage }, source: 'manual' };
    flying = true;
    const thisTrip = ++trip;
    return flyTo(viewer.camera, seatView, null).then(() => {
      if (thisTrip !== trip) return false;
      flying = false;
      return seated;
    });
  };
  // Row angle views: sit in seat 1, then glide along the row to the last seat facing the stage, still seated.
  // Standing up, another seat or any trip stops it; it ends seated in the last seat.
  const tourRow = async (row: number) => {
    if (!seats || !(await sit(row, 1))) return;
    const r = seats.rows[row - 1];
    const from = new THREE.Vector3(...seatEye(r, 1, bundle.floor));
    const to = new THREE.Vector3(...seatEye(r, r.seats, bundle.floor));
    const stage = new THREE.Vector3(...seats.stage);
    const durationMs = Math.max(ROW_TOUR_MIN_S, from.distanceTo(to) / ROW_TOUR_MPS) * 1000;
    const thisTrip = trip;
    const start = performance.now();
    const step = (now: number) => {
      if (thisTrip !== trip || !seated) return;
      const t = Math.min((now - start) / durationMs, 1);
      viewer.camera.position.lerpVectors(from, to, THREE.MathUtils.smootherstep(t, 0, 1));
      viewer.camera.lookAt(stage);
      const k = r.seats > 1 ? (viewer.camera.position.distanceTo(from) / from.distanceTo(to)) * (r.seats - 1) : 0;
      seatPicker?.setSeated({ row, seat: Math.round(k) + 1 });
      if (t < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  };
  seatPicker = seats
    ? mountSeatPicker(
        app,
        seats,
        touch,
        (row, seat, walk) => {
          if (walk && guard) {
            // Walk to the walkable spot nearest the seat (the aisle or legroom beside it), then sit.
            const [x, , z] = seatEye(seats.rows[row - 1], seat, bundle.floor);
            if (autoWalk(toFloor(guard.nearestPosition(x, z)), `Row ${row}, Seat ${seat}`)) {
              pendingSeat = { row, seat };
              return;
            }
          }
          void sit(row, seat); // View now, or no walking route from here
        },
        (row) => void tourRow(row),
        standUp,
      )
    : null;
  if (seatPicker && screenSpec) screen = createScreen(viewer.scene, screenSpec, bundle.baseUrl, seatPicker.sittingSlot);

  const walkingDistance = (poi: Poi): string => {
    if (!pathfinder || !guard) return '';
    const path = pathfinder.findPath(toFloor(viewer.camera.position), routeEnd(poi, guard));
    return path ? `${formatDistance(routeLength(path))} walk from here` : 'No walking route from here';
  };
  // Tap ahead to walk: the splat under a short tap (phone) or under the reticle (desktop, mouse captured),
  // if it's floor. A drag to look or walk isn't a tap.
  let pressed = { x: 0, y: 0, at: 0 };
  viewer.domElement.addEventListener('pointerdown', (event) => {
    pressed = { x: event.clientX, y: event.clientY, at: performance.now() };
  });
  const isTap = (event: MouseEvent) =>
    Math.hypot(event.clientX - pressed.x, event.clientY - pressed.y) < TAP_SLOP_PX && performance.now() - pressed.at < TAP_MS;
  const walkToTapped = (x: number, y: number) => {
    if (!guard) return;
    const hit = viewer.pickAt(x, y);
    if (!hit) return;
    const spot = toFloor(guard.nearestPosition(hit.x, hit.z));
    const onFloor = Math.hypot(spot[0] - hit.x, spot[2] - hit.z) <= TAP_FLOOR_M && hit.y - spot[1] <= TAP_FLOOR_RISE_M;
    if (onFloor) autoWalk(spot, 'the marked spot'); // walls, desk tops and the ceiling do nothing
  };

  // Capture phase: a click on a pin opens its card instead of capturing the mouse for walking.
  viewer.domElement.addEventListener(
    'click',
    (event) => {
      if (viewer.picking) return; // an admin tool is waiting for this click
      const locked = document.pointerLockElement === viewer.domElement;
      const rect = viewer.domElement.getBoundingClientRect();
      // With the mouse captured there's no cursor, so it's whatever is in the middle of the view.
      const ndc = locked
        ? new THREE.Vector2()
        : new THREE.Vector2(
            ((event.clientX - rect.left) / rect.width) * 2 - 1,
            -((event.clientY - rect.top) / rect.height) * 2 + 1,
          );
      const poi = pins.at(ndc, viewer.camera);
      if (!poi) {
        // With a card open, the first tap only closes it. Unlocked desktop clicks capture the mouse, as before.
        if (card.open) card.hide();
        else if (locked) walkToTapped(rect.width / 2, rect.height / 2);
        else if (touch && isTap(event)) walkToTapped(event.clientX - rect.left, event.clientY - rect.top);
        return;
      }
      event.stopImmediatePropagation();
      if (locked) document.exitPointerLock(); // free the cursor for the card's buttons
      card.show(poi, walkingDistance(poi));
    },
    true,
  );

  if (admin) {
    mountNavmeshOverlay(viewer, bundle.navmesh, bundle.floor);
    mountRouteTool(viewer, guard && pathfinder ? { guard, pathfinder } : null);
    mountScaleTool(viewer, bundle);
    mountSeatTool(viewer, bundle, seats);
    mountScreenTool(viewer, bundle, screenSpec);
    mountPoiEditor(viewer, bundle, (pois) => {
      pins.update(pois);
      search = createPoiSearch(pois, linked);
      livePois = pois;
      minimap?.setPois(pois);
    });
  } else {
    mountWorldsLink(app); // shares the top right corner with the admin panels
  }

  const bob = new THREE.Vector3(); // head-bob + jump offset currently baked into the camera position
  viewer.onFrame((dt) => {
    if (flying || seated) {
      bob.set(0, 0, 0); // flyTo owns the camera (or you're seated); a couple of cm left from the last step don't matter
      controls.stop();
      return;
    }
    const position = viewer.camera.position;
    position.sub(bob); // walk from where the body is, not the bobbing head
    const eyeY = position.y;
    let delta = controls.desiredMove(dt);
    if (autoPath && controls.steering) autoPath = null;
    if (autoPath) {
      // Walk the route from where we actually are, so sliding along a wall doesn't add up.
      const from = toFloor(position);
      const ahead = walkAlong([from, ...autoPath.slice(1)], WALK_SPEED_MPS * Math.min(dt, 0.1));
      delta = new THREE.Vector3(ahead[0][0] - from[0], 0, ahead[0][2] - from[2]);
      const yaw = ahead.length > 1 ? yawTowards(ahead[0], ahead[1]) : yawTowards(from, ahead[0]);
      const facing = new THREE.Euler().setFromQuaternion(viewer.camera.quaternion, 'YXZ').y;
      const toGoal = yawTowards(from, ahead[ahead.length - 1]);
      const looking = lookedAway > LOOK_TAKEOVER_RAD;
      const away = (y: number | null) => y === null || yawGap(facing, y) > LOOK_AWAY_RAD;
      if (looking && away(yaw) && away(toGoal)) {
        autoPath = null; // turned away: the walker has something else in mind
        delta.set(0, 0, 0);
      } else if (!looking && yaw !== null) {
        const euler = new THREE.Euler().setFromQuaternion(viewer.camera.quaternion, 'YXZ');
        const turn = Math.atan2(Math.sin(yaw - euler.y), Math.cos(yaw - euler.y)); // the short way round
        euler.y += turn * (1 - Math.exp(-dt / TURN_EASE_S));
        viewer.camera.quaternion.setFromEuler(euler);
      }
      if (autoPath) autoPath = ahead.length > 1 ? ahead : null;
    }
    if (delta.lengthSq() > 0) {
      const before = position.clone();
      position.copy(guard ? guard.tryMove(position, delta) : position.clone().add(delta));
      directions?.update(toFloor(position));
      bob.copy(controls.headBob(position.distanceTo(before), dt));
    } else {
      bob.set(0, 0, 0);
    }
    // A step up or down eases the head over ~0.1 s instead of snapping a whole riser in one frame.
    const floorY = guard?.floorHeightAt(position.x, position.z) ?? null;
    if (floorY !== null) position.y = easeTowards(eyeY, floorY + EYE_HEIGHT_M, dt);
    bob.y += controls.airborne(dt); // after the move: tryMove resets the camera to eye height
    portalPrompt.offer(portalInReach(livePois, position.x, position.z));
    position.add(bob);
  });
}

const STEP_EASE_S = 0.04; // time constant: ~90% of a step in 0.1 s

function easeTowards(from: number, to: number, dt: number): number {
  return to + (from - to) * Math.exp(-dt / STEP_EASE_S);
}

/** Arriving at a doorway, face away from it into the room; arriving at anything else, face it. Level gaze. */
function faceArrival(camera: THREE.PerspectiveCamera, poi: Poi): void {
  const [x, , z] = poi.position;
  const ahead = poi.portal
    ? new THREE.Vector3(2 * camera.position.x - x, camera.position.y, 2 * camera.position.z - z)
    : new THREE.Vector3(x, camera.position.y, z);
  camera.lookAt(ahead);
}

async function chooseWorld(app: HTMLElement) {
  const loading = mountLoadingScreen(app, 'worlds');
  const worlds = await loadWorlds();
  await preloadThumbnails(worlds, loading.setProgress);
  loading.remove();
  mountWorldCarousel(app, worlds);
  const splash = createSplash(app, isTouchDevice());
  mountSplashButton(app, splash);
  if (!seenSplash()) splash.showModal(); // first visit only; the button brings it back
}

/** Whether this browser has opened the chooser before. Storage can be blocked; then it's "no". */
function seenSplash(): boolean {
  try {
    if (localStorage.getItem('atomspace.splashSeen')) return true;
    localStorage.setItem('atomspace.splashSeen', '1');
  } catch {
    // private mode or blocked storage: show it each time
  }
  return false;
}

const app = document.getElementById('app')!;
const params = new URLSearchParams(location.search);
const scene = params.get('scene');

if (!scene) {
  chooseWorld(app).catch((err) => {
    console.error(err);
    app.textContent = 'No worlds found. Add ?scene=<name> to the URL.';
  });
} else {
  start(app, scene, params).catch((err) => {
    console.error(err);
    app.textContent = `Could not load scene "${scene}": ${err.message}`;
  });
}
