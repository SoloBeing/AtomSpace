import * as THREE from 'three';
import type { Poi } from '../scene/loader';

const LABEL_HEIGHT = 0.05; // fraction of the view: readable from across a room and not huge up close
const FONT_PX = 40;
const PADDING_PX = 16;
const LIFT_M = 0.2; // the label floats above the point it marks
const GLOW_M = 0.5; // a doorway's glow, across: small enough to mark the spot, not flood the door
const GLOW_PERIOD_MS = 2000;

export interface Pins {
  update(pois: Poi[]): void;
  /** The POI whose label is under this point of the view (normalised device coordinates), nearest first. */
  at(ndc: THREE.Vector2, camera: THREE.Camera): Poi | null;
}

function labelSprite(text: string): THREE.Sprite {
  const canvas = document.createElement('canvas');
  const context = canvas.getContext('2d')!;
  const font = `600 ${FONT_PX}px system-ui, sans-serif`;
  context.font = font;
  canvas.width = Math.ceil(context.measureText(text).width) + 2 * PADDING_PX;
  canvas.height = FONT_PX + 2 * PADDING_PX;
  context.font = font; // resizing a canvas resets its state
  context.fillStyle = 'rgba(17, 17, 17, 0.8)';
  context.beginPath();
  context.roundRect(0, 0, canvas.width, canvas.height, PADDING_PX);
  context.fill();
  context.fillStyle = '#fff';
  context.textBaseline = 'middle';
  context.fillText(text, PADDING_PX, canvas.height / 2);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const material = new THREE.SpriteMaterial({
    map: texture,
    depthTest: false,
    depthWrite: false,
    sizeAttenuation: false,
  });
  const sprite = new THREE.Sprite(material);
  sprite.scale.set((LABEL_HEIGHT * canvas.width) / canvas.height, LABEL_HEIGHT, 1);
  sprite.renderOrder = 10; // after the splats, which are drawn as transparent
  return sprite;
}

/** Soft round light, bright in the middle and fading to nothing at the edge. Shared by every doorway. */
let glowTexture: THREE.CanvasTexture | null = null;
function glowSprite(): THREE.Sprite {
  if (!glowTexture) {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 64;
    const context = canvas.getContext('2d')!;
    const gradient = context.createRadialGradient(32, 32, 0, 32, 32, 32);
    gradient.addColorStop(0, 'rgba(122, 229, 130, 1)'); // the doorway green from the minimap
    gradient.addColorStop(0.4, 'rgba(122, 229, 130, 0.45)');
    gradient.addColorStop(1, 'rgba(122, 229, 130, 0)');
    context.fillStyle = gradient;
    context.fillRect(0, 0, 64, 64);
    glowTexture = new THREE.CanvasTexture(canvas);
  }
  const material = new THREE.SpriteMaterial({
    map: glowTexture,
    blending: THREE.AdditiveBlending,
    depthTest: false,
    depthWrite: false,
  });
  const sprite = new THREE.Sprite(material);
  sprite.scale.set(GLOW_M, GLOW_M, 1);
  sprite.renderOrder = 9; // under the label
  sprite.raycast = () => {}; // clicks go to the label, not the light around it
  sprite.userData.glow = true;
  // Breathes between half and full brightness so a doorway catches the eye without flashing.
  sprite.onBeforeRender = () => {
    material.opacity = 0.75 + 0.25 * Math.sin((performance.now() / GLOW_PERIOD_MS) * Math.PI * 2);
  };
  return sprite;
}

/** Billboard pins with name labels at each POI position; doorways also glow. */
export function createPins(scene: THREE.Scene, pois: Poi[]): Pins {
  const group = new THREE.Group();
  scene.add(group);

  const clear = () => {
    for (const sprite of group.children as THREE.Sprite[]) {
      if (!sprite.userData.glow) sprite.material.map?.dispose(); // the glow texture is shared
      sprite.material.dispose();
    }
    group.clear();
  };

  const update = (next: Poi[]) => {
    clear();
    for (const poi of next) {
      const sprite = labelSprite(poi.name);
      sprite.position.fromArray(poi.position);
      sprite.position.y += LIFT_M;
      sprite.userData.poi = poi;
      group.add(sprite);
      if (poi.portal) {
        const glow = glowSprite();
        glow.position.fromArray(poi.position);
        group.add(glow);
      }
    }
  };

  const raycaster = new THREE.Raycaster();
  update(pois);
  return {
    update,
    at: (ndc, camera) => {
      raycaster.setFromCamera(ndc, camera); // also gives sprites the camera they need to be hit
      const hit = raycaster.intersectObjects(group.children, false)[0];
      return hit ? (hit.object.userData.poi as Poi) : null;
    },
  };
}
