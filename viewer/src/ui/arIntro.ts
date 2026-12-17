import type { World } from '../scene/loader';

const STEPS = [
  'Search for where you want to go.',
  'Line up: stand on spot 1, then walk to spot 2, both shown on the plan.',
  'Follow the chevrons on the real floor; turns are called out as you walk.',
];

/** The AR navigation page for a room, beside this page. */
export function arUrl(scene: string): string {
  return `ar-test.html?scene=${encodeURIComponent(scene)}`;
}

async function arSupported(): Promise<boolean> {
  return (await navigator.xr?.isSessionSupported('immersive-ar').catch(() => false)) ?? false;
}

/** Intro to a room's AR navigation, in the how-to splash's look; its button opens the AR page. */
export function openArIntro(container: HTMLElement, world: World): void {
  const dialog = document.createElement('dialog');
  dialog.className = 'splash ar-intro';
  dialog.setAttribute('aria-labelledby', 'ar-intro-title');

  const title = document.createElement('h2');
  title.id = 'ar-intro-title';
  title.textContent = `AR Navigation · ${world.name}`;

  const steps = document.createElement('ol');
  steps.append(
    ...STEPS.map((step) => {
      const item = document.createElement('li');
      item.textContent = step;
      return item;
    }),
  );

  const note = document.createElement('p');
  note.className = 'ar-intro-note';
  note.textContent = 'Checking this device…';

  const start = document.createElement('a');
  start.className = 'ar-intro-start';
  start.textContent = 'Start AR navigation';
  start.setAttribute('aria-disabled', 'true');

  const close = document.createElement('button');
  close.type = 'button';
  close.className = 'ar-intro-close';
  close.setAttribute('aria-label', 'Close');
  close.textContent = '×';
  close.addEventListener('click', () => dialog.close());

  dialog.addEventListener('click', (event) => {
    if (event.target === dialog) dialog.close(); // a click on the backdrop lands on the dialog itself
  });
  dialog.addEventListener('close', () => dialog.remove());

  dialog.append(close, title, steps, note, start);
  container.append(dialog);
  dialog.showModal();

  void arSupported().then((ok) => {
    if (ok) {
      note.textContent = 'Stand where you can see the floor, with the room lit.';
      start.href = arUrl(world.scene);
      start.removeAttribute('aria-disabled');
    } else {
      note.textContent = 'AR needs Chrome on an Android phone with ARCore. Open this page there to start.';
    }
  });
}
