/** A dot in the middle of the view while the mouse is captured: that's where a click lands. */
export function mountReticle(container: HTMLElement, lockTarget: HTMLElement): void {
  const reticle = document.createElement('div');
  reticle.className = 'reticle';
  reticle.setAttribute('aria-hidden', 'true');
  container.append(reticle);
  document.addEventListener('pointerlockchange', () => {
    reticle.classList.toggle('on', document.pointerLockElement === lockTarget);
  });
}
