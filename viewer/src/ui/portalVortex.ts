/**
 * A swirling portal with the next room seen through it. The sparks are drawn once into a few images
 * and set spinning with CSS transforms, which the browser animates off the main thread, so the
 * portal stays smooth while the room is still being loaded and processed.
 */

const GREEN = [92, 240, 130] as const; // the route's chevron green
const PUSH_MS = 700;
// Spark rings, each spun by CSS at its own speed (see .vortex-ring in styles.css); a reversed one churns it.
const RINGS = [
  { sparks: 360, spread: 0.06, speed: 1 },
  { sparks: 300, spread: 0.09, speed: 1.4 },
  { sparks: 160, spread: 0.12, speed: -0.6 },
];
const MOTE_LAYERS = 3;
const MOTES_PER_LAYER = 40;

export interface Vortex {
  /** 0..1: the portal opens wider as the room loads. */
  setProgress(fraction: number): void;
  /** Rushes through the portal, then calls `done`. */
  pushThrough(done: () => void): void;
}

const gauss = () => (Math.random() + Math.random() + Math.random() - 1.5) / 1.5;

/** A square canvas `px` wide with the portal's radius at a quarter of its width (room for glow and motes). */
function layer(px: number, paint: (ctx: CanvasRenderingContext2D, centre: number, radius: number) => void) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = px;
  const ctx = canvas.getContext('2d')!;
  ctx.globalCompositeOperation = 'lighter';
  paint(ctx, px / 2, px / 4);
  return canvas;
}

function ring(px: number, sparks: number, spread: number, speed: number) {
  return layer(px, (ctx, c, r) => {
    ctx.lineCap = 'round';
    for (let i = 0; i < sparks; i++) {
      const angle = Math.random() * Math.PI * 2;
      const light = Math.random() ** 3;
      const trail = (0.04 + Math.random() * 0.1) * Math.sign(speed); // streaks trail behind the spin
      const [g0, g1, g2] = GREEN.map((v) => Math.round(v + (255 - v) * light));
      ctx.strokeStyle = `rgba(${g0}, ${g1}, ${g2}, ${0.35 + 0.5 * light})`;
      ctx.lineWidth = (0.6 + Math.random() * 1.8) * (px / 900);
      ctx.beginPath();
      ctx.arc(c, c, r * (1 + gauss() * spread), angle - trail, angle, trail < 0);
      ctx.stroke();
    }
  });
}

function motes(px: number) {
  return layer(px, (ctx, c, r) => {
    ctx.fillStyle = `rgba(${GREEN.join(',')}, 0.55)`;
    for (let i = 0; i < MOTES_PER_LAYER; i++) {
      const angle = Math.random() * Math.PI * 2;
      const distance = r * (1.25 + Math.random() * 0.75);
      ctx.beginPath();
      ctx.arc(c + Math.cos(angle) * distance, c + Math.sin(angle) * distance, 1.3 * (px / 900), 0, Math.PI * 2);
      ctx.fill();
    }
  });
}

/** `imageUrls`: the first that loads is shown through the portal. */
export function mountVortex(container: HTMLElement, imageUrls: string[]): Vortex {
  const root = document.createElement('div');
  root.className = 'vortex';
  // Layers are 4 portal radii wide; sized once from the screen, so they stay sharp without redrawing.
  const px = Math.round(Math.min(window.innerWidth, window.innerHeight) * 0.9 * (window.devicePixelRatio || 1));

  const view = document.createElement('div');
  view.className = 'vortex-view'; // the next room, seen through the portal
  const photo = new Image();
  photo.onload = () => {
    view.style.backgroundImage = `url("${photo.src}")`;
  };
  const rest = [...imageUrls];
  photo.onerror = () => {
    if (rest.length > 0) photo.src = rest.shift()!;
  };
  photo.src = rest.shift() ?? ''; // none load: a dark portal

  const glow = document.createElement('div');
  glow.className = 'vortex-glow';
  root.append(view, glow);
  RINGS.forEach(({ sparks, spread, speed }, i) => {
    const canvas = ring(px, sparks, spread, speed);
    canvas.className = `vortex-ring vortex-ring-${i + 1}`;
    root.append(canvas);
  });
  for (let i = 0; i < MOTE_LAYERS; i++) {
    const canvas = motes(px);
    canvas.className = 'vortex-motes';
    canvas.style.animationDelay = `${(-i * 3) / MOTE_LAYERS}s`; // staggered, so the inflow never pauses
    root.append(canvas);
  }
  container.prepend(root);

  let pushing = false;
  let open = 0;
  return {
    setProgress: (fraction) => {
      // The splat loader counts each stage (download, then processing) from 0, so only ever grow.
      open = Math.max(open, Math.min(fraction, 1));
      root.style.setProperty('--open', String(open));
    },
    pushThrough: (done) => {
      if (pushing) return;
      pushing = true;
      if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return done();
      root.classList.add('through');
      setTimeout(done, PUSH_MS);
    },
  };
}
