import { MOUSE_CONTROLS, TOUCH_CONTROLS } from './controlsHint';

const TIPS = [
  'Click a pin to see what it is; Directions shows the way there.',
  'Search this space from the box in the top-left corner.',
  'Walk up to a glowing doorway and press E to enter the next room.',
];

const TOUCH_TIPS = [
  'Tap a pin to see what it is; Directions shows the way there.',
  'Search this space from the box in the top-left corner.',
  'Walk up to a glowing doorway and tap the button that appears to enter the next room.',
];

/** How to move and what to try, in the carousel's look. A native dialog: it traps focus and Esc closes it. */
export function createSplash(container: HTMLElement, touch: boolean): HTMLDialogElement {
  const dialog = document.createElement('dialog');
  dialog.className = 'splash';
  dialog.setAttribute('aria-labelledby', 'splash-title');

  const title = document.createElement('h2');
  title.id = 'splash-title';
  title.textContent = 'How to Explore';

  const list = document.createElement('dl');
  for (const [keys, action] of touch ? TOUCH_CONTROLS : MOUSE_CONTROLS) {
    const term = document.createElement('dt');
    term.append(
      ...keys.map((key) => {
        const cap = document.createElement('kbd');
        cap.textContent = key;
        return cap;
      }),
    );
    const description = document.createElement('dd');
    description.textContent = action;
    list.append(term, description);
  }

  const tips = document.createElement('ul');
  tips.append(
    ...(touch ? TOUCH_TIPS : TIPS).map((tip) => {
      const item = document.createElement('li');
      item.textContent = tip;
      return item;
    }),
  );

  const close = document.createElement('button');
  close.type = 'button';
  close.textContent = 'Got it';
  close.addEventListener('click', () => dialog.close('ok')); // returnValue tells Esc apart from "Got it"

  dialog.append(title, list, tips, close);
  container.append(dialog);
  return dialog;
}

/** The button in the carousel's top-right corner that opens the splash again. */
export function mountSplashButton(container: HTMLElement, splash: HTMLDialogElement): void {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'splash-open';
  button.textContent = '? How to Play';
  button.addEventListener('click', () => splash.showModal());
  container.append(button);
}
