import * as THREE from 'three';
import type { Vec3 } from './loader';

/** bundle/screen.json: a projection screen's corners as seen from the audience (world metres) and the video for it. */
export interface ScreenSpec {
  format_version: 1;
  top_left: Vec3;
  top_right: Vec3;
  bottom_left: Vec3;
  video: string;
}

const OFFSET_M = 0.02; // in front of the real screen, so its splat doesn't flicker through
const DIM_OPACITY = 0.7; // house lights down: the hall 70% darker, rows and stage still faint
const DIM_FADE_S = 1.5;
const DIM_KEY = 'atomspace.dimLights';
const MIN_SIDE_M = 0.2;

const isVec3 = (v: unknown): v is Vec3 =>
  Array.isArray(v) && v.length === 3 && v.every((n) => typeof n === 'number' && Number.isFinite(n));

/** The screen file as typed data, or null if it isn't one. Also used by the dev server before saving. */
export function parseScreen(data: unknown): ScreenSpec | null {
  const d = data as Partial<ScreenSpec> | null;
  if (!d || d.format_version !== 1 || !isVec3(d.top_left) || !isVec3(d.top_right) || !isVec3(d.bottom_left)) return null;
  if (typeof d.video !== 'string' || !/^[A-Za-z0-9_.-]+\.mp4$/.test(d.video)) return null;
  const tl = new THREE.Vector3(...d.top_left);
  if (tl.distanceTo(new THREE.Vector3(...d.top_right)) < MIN_SIDE_M) return null;
  if (tl.distanceTo(new THREE.Vector3(...d.bottom_left)) < MIN_SIDE_M) return null;
  return { format_version: 1, top_left: d.top_left, top_right: d.top_right, bottom_left: d.bottom_left, video: d.video };
}

/**
 * The picture's four corners (TL, TR, BL, BR): the screen rectangle shrunk to the video's aspect and centred,
 * so the video is letterboxed rather than stretched, moved OFFSET_M towards the audience.
 */
export function pictureCorners(spec: ScreenSpec, videoAspect: number): THREE.Vector3[] {
  const tl = new THREE.Vector3(...spec.top_left);
  const across = new THREE.Vector3(...spec.top_right).sub(tl);
  const down = new THREE.Vector3(...spec.bottom_left).sub(tl);
  const [w, h] = [across.length(), down.length()];
  const [pw, ph] = w / h > videoAspect ? [h * videoAspect, h] : [w, w / videoAspect];
  const toward = new THREE.Vector3().crossVectors(down, across).normalize().multiplyScalar(OFFSET_M); // TL→BL × TL→TR faces the audience
  const origin = tl
    .clone()
    .addScaledVector(across, (w - pw) / 2 / w)
    .addScaledVector(down, (h - ph) / 2 / h)
    .add(toward);
  const a = across.clone().setLength(pw);
  const d = down.clone().setLength(ph);
  return [origin, origin.clone().add(a), origin.clone().add(d), origin.clone().add(a).add(d)];
}

/** The scene's screen.json, or null when it has none or it is malformed. */
export async function loadScreen(baseUrl: string): Promise<ScreenSpec | null> {
  try {
    const res = await fetch(`${baseUrl}/screen.json`);
    if (!res.ok) return null;
    const spec = parseScreen(await res.json());
    if (!spec) console.warn('screen.json is malformed; the screen video is off');
    return spec;
  } catch {
    return null; // a host may answer a missing file with an HTML page
  }
}

export interface Screen {
  /** Shows the video and plays it, with sound if the browser allows, else muted with the sound button offered. */
  show(): void;
  /** Pauses and hides it; showing again carries on from there. */
  hide(): void;
}

/**
 * The video on the screen, shown only while seated. `soundSlot` holds its sound button.
 * Drawn over the splat (depthTest off, like the markers): nothing in an auditorium stands between seats and screen.
 */
export function createScreen(scene: THREE.Scene, spec: ScreenSpec, baseUrl: string, soundSlot: HTMLElement): Screen {
  const video = document.createElement('video');
  video.src = `${baseUrl}/${spec.video}`;
  video.preload = 'none'; // 18 MB only for those who sit down
  video.loop = true;
  video.playsInline = true;
  video.crossOrigin = 'anonymous';
  const texture = new THREE.VideoTexture(video);
  texture.colorSpace = THREE.SRGBColorSpace;

  const geometry = new THREE.BufferGeometry();
  const place = (aspect: number) => {
    const [tl, tr, bl, br] = pictureCorners(spec, aspect);
    geometry.setAttribute('position', new THREE.Float32BufferAttribute([tl, tr, bl, br].flatMap((v) => v.toArray()), 3));
    geometry.computeBoundingSphere();
  };
  place(16 / 9);
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute([0, 1, 1, 1, 0, 0, 1, 0], 2));
  geometry.setIndex([0, 2, 1, 1, 2, 3]);
  video.addEventListener('loadedmetadata', () => {
    if (video.videoWidth && video.videoHeight) place(video.videoWidth / video.videoHeight);
  });
  const mesh = new THREE.Mesh(
    geometry,
    new THREE.MeshBasicMaterial({ map: texture, side: THREE.DoubleSide, toneMapped: false, transparent: true, depthTest: false, depthWrite: false }),
  );
  mesh.renderOrder = 998; // under the admin markers
  mesh.visible = false;
  scene.add(mesh);

  // House lights: a dark shell around the camera, drawn after the room but before the screen, so only the room dims.
  const shade = new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0, side: THREE.BackSide, depthTest: false, depthWrite: false });
  const dimmer = new THREE.Mesh(new THREE.SphereGeometry(0.5, 16, 8), shade);
  dimmer.renderOrder = 997;
  dimmer.frustumCulled = false;
  dimmer.visible = false;
  dimmer.onBeforeRender = (_r, _s, camera) => {
    dimmer.position.setFromMatrixPosition(camera.matrixWorld);
    dimmer.updateMatrixWorld();
  };
  scene.add(dimmer);
  let dimWanted = localStorage.getItem(DIM_KEY) !== 'off';
  let fade = 0;
  const fadeTo = (target: number) => {
    const from = shade.opacity;
    const start = performance.now();
    const run = ++fade;
    dimmer.visible = true;
    const step = (now: number) => {
      if (run !== fade) return; // a newer fade took over
      const t = Math.min((now - start) / (DIM_FADE_S * 1000), 1);
      shade.opacity = from + (target - from) * t * t * (3 - 2 * t);
      if (t < 1) requestAnimationFrame(step);
      else dimmer.visible = target > 0;
    };
    requestAnimationFrame(step);
  };

  const sound = document.createElement('button');
  sound.type = 'button';
  sound.className = 'screen-sound';
  sound.hidden = true;
  const label = () => (sound.textContent = video.muted ? '🔊 Turn sound on' : '🔇 Mute screen');
  sound.addEventListener('click', () => {
    video.muted = !video.muted;
    label();
    if (video.paused) void video.play().catch(() => {});
  });
  const dim = document.createElement('button');
  dim.type = 'button';
  dim.className = 'screen-sound';
  dim.hidden = true;
  const dimLabel = () => (dim.textContent = dimWanted ? '💡 Lights up' : '🌙 Dim lights');
  dim.addEventListener('click', () => {
    dimWanted = !dimWanted;
    localStorage.setItem(DIM_KEY, dimWanted ? 'on' : 'off');
    dimLabel();
    fadeTo(dimWanted ? DIM_OPACITY : 0);
  });
  soundSlot.append(sound, dim);

  return {
    show() {
      mesh.visible = true;
      sound.hidden = false;
      dim.hidden = false;
      dimLabel();
      if (dimWanted) fadeTo(DIM_OPACITY);
      video.muted = false;
      label();
      // Started from a click (View now, row angles) sound is allowed; otherwise fall back to muted.
      video.play().catch(() => {
        video.muted = true;
        label();
        void video.play().catch(() => {});
      });
    },
    hide() {
      mesh.visible = false;
      sound.hidden = true;
      dim.hidden = true;
      fadeTo(0);
      video.pause();
    },
  };
}
