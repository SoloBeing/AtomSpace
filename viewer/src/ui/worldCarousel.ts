import { thumbnailUrl, type World } from '../scene/loader';
import { openArIntro } from './arIntro';

/** The index of the value closest to target. */
export function nearestIndex(values: number[], target: number): number {
  let best = 0;
  values.forEach((value, i) => {
    if (Math.abs(value - target) < Math.abs(values[best] - target)) best = i;
  });
  return best;
}

/** Which way a wheel event moves the carousel. Sideways scrolling is left to the track itself. */
export function wheelStep(deltaX: number, deltaY: number): -1 | 0 | 1 {
  if (deltaY === 0 || Math.abs(deltaX) >= Math.abs(deltaY)) return 0;
  return deltaY > 0 ? 1 : -1;
}

function createCard(world: World): HTMLAnchorElement {
  // A plain link, so opening a world is a fresh page: it can be shared, and Back returns here.
  const card = document.createElement('a');
  card.className = 'world-card';
  card.href = `?scene=${encodeURIComponent(world.scene)}&intro=1`; // intro: show the how-to splash on arrival
  const image = document.createElement('img');
  image.src = thumbnailUrl(world);
  image.alt = '';
  image.decoding = 'async';
  image.addEventListener('error', () => image.remove()); // the card's own background stands in
  const meta = document.createElement('div');
  meta.className = 'world-card-meta';
  const name = document.createElement('span');
  name.className = 'world-card-title';
  name.textContent = world.name;
  card.append(image, meta);
  return card;
}

/** The card, plus an AR button beside it (a button can't sit inside the card's link) for rooms with AR. */
function createSlot(world: World, card: HTMLAnchorElement, container: HTMLElement): HTMLDivElement {
  const slot = document.createElement('div');
  slot.className = 'world-slot';
  slot.append(card);
  if (world.ar) {
    const ar = document.createElement('button');
    ar.type = 'button';
    ar.className = 'world-ar';
    ar.textContent = 'AR';
    ar.setAttribute('aria-label', `AR navigation in ${world.name}`);
    ar.addEventListener('click', () => openArIntro(container, world));
    slot.append(ar);
  }
  return slot;
}

function createArrow(label: string, symbol: string, onClick: () => void): HTMLButtonElement {
  const arrow = document.createElement('button');
  arrow.type = 'button';
  arrow.setAttribute('aria-label', label);
  arrow.textContent = symbol;
  arrow.addEventListener('click', onClick);
  return arrow;
}

// One wheel flick sends many events, so one step per this long. Trackpads coast for a while.
const WHEEL_STEP_MS = 350;
// While go() animates the track, its scroll events report the cards it's passing, not the target.
const GO_SETTLE_MS = 500;

/** Full-screen chooser: swipe, scroll, or use the arrows or dots, then open a world. */
export function mountWorldCarousel(container: HTMLElement, worlds: World[]): void {
  const root = document.createElement('main');
  root.className = 'worlds';

  const backdrop = document.createElement('div');
  backdrop.className = 'worlds-backdrop';
  backdrop.setAttribute('aria-hidden', 'true');
  const backdropImg = document.createElement('img');
  backdropImg.alt = '';
  backdropImg.addEventListener('error', () => {
    backdropImg.removeAttribute('src');
  });
  backdrop.append(backdropImg);

  const header = document.createElement('header');
  header.className = 'worlds-header';
  const eyebrow = document.createElement('p');
  eyebrow.className = 'worlds-eyebrow';
  eyebrow.textContent = 'Explore Spaces';
  const title = document.createElement('h1');
  title.textContent = 'Choose a World';
  const subtitle = document.createElement('p');
  subtitle.className = 'worlds-subtitle';
  subtitle.textContent = 'Swipe, scroll, or use arrow keys — press Enter to step inside';
  header.append(eyebrow, title, subtitle);

  const track = document.createElement('div');
  track.className = 'worlds-track';
  const cards = worlds.map(createCard);
  const slots = worlds.map((world, i) => createSlot(world, cards[i], container));
  track.append(...slots);

  const counter = document.createElement('span');
  counter.className = 'worlds-counter';
  counter.setAttribute('aria-live', 'polite');

  let active = 0;
  let settlingUntil = 0;
  const setActive = (index: number) => {
    active = index;
    cards.forEach((card, i) => card.classList.toggle('active', i === index));
    dots.forEach((dot, i) => {
      if (i === index) dot.setAttribute('aria-current', 'true');
      else dot.removeAttribute('aria-current');
    });
    previous.disabled = index === 0;
    next.disabled = index === cards.length - 1;
    const total = String(worlds.length).padStart(2, '0');
    const current = String(index + 1).padStart(2, '0');
    counter.textContent = `${current} / ${total}`;
    const thumb = thumbnailUrl(worlds[index]);
    if (backdropImg.getAttribute('src') !== thumb) {
      backdropImg.src = thumb;
    }
  };
  const go = (index: number) => {
    const target = Math.max(0, Math.min(index, cards.length - 1));
    const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
    cards[target].scrollIntoView({ behavior: still ? 'auto' : 'smooth', block: 'center', inline: 'nearest' });
    cards[target].focus({ preventScroll: true });
    settlingUntil = performance.now() + GO_SETTLE_MS;
    setActive(target);
  };

  const previous = createArrow('Previous world', '▲', () => go(active - 1));
  const next = createArrow('Next world', '▼', () => go(active + 1));
  const carousel = document.createElement('div');
  carousel.className = 'worlds-carousel';
  carousel.append(previous, track, next);

  const dots = worlds.map((world, i) => {
    const dot = document.createElement('button');
    dot.type = 'button';
    dot.setAttribute('aria-label', `Show ${world.name}`);
    dot.addEventListener('click', () => go(i));
    return dot;
  });
  const dotRow = document.createElement('div');
  dotRow.className = 'worlds-dots';
  dotRow.append(...dots);

  const footer = document.createElement('div');
  footer.className = 'worlds-footer';
  footer.append(dotRow, counter);

  root.append(backdrop, header, carousel, footer);
  container.append(root);

  let nextWheelStep = 0;
  root.addEventListener('wheel', (event) => {
    const step = wheelStep(event.deltaX, event.deltaY);
    if (step === 0 || event.timeStamp < nextWheelStep) return;
    nextWheelStep = event.timeStamp + WHEEL_STEP_MS;
    go(active + step);
  });

  track.addEventListener('scroll', () => {
    if (performance.now() < settlingUntil) return;
    const centers = slots.map((slot) => slot.offsetTop + slot.offsetHeight / 2); // slots are the track's children
    setActive(nearestIndex(centers, track.scrollTop + track.clientHeight / 2));
  });
  root.addEventListener('keydown', (event) => {
    if (event.key === 'ArrowUp' || event.key === 'ArrowLeft') go(active - 1);
    else if (event.key === 'ArrowDown' || event.key === 'ArrowRight') go(active + 1);
  });

  setActive(0);
  cards[0].focus({ preventScroll: true }); // arrow keys and Enter work straight away
}

/** The way back to the chooser from inside a world. */
export function mountWorldsLink(container: HTMLElement): void {
  const link = document.createElement('a');
  link.className = 'worlds-link';
  link.href = location.pathname;
  link.textContent = '‹ Worlds';
  container.append(link);
}
