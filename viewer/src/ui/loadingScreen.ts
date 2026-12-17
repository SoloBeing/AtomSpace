import { arrivalPhotoUrl, loadWorlds, thumbnailUrl } from '../scene/loader';
import { mountVortex } from './portalVortex';

export interface LoadingScreen {
  setProgress(percent: number): void;
  remove(): void;
}

/**
 * Full-screen title and progress bar, covering the page until `what` has loaded. `throughPortal`
 * gives arriving through a doorway its own look, so it reads as moving on, not starting over:
 * a swirling portal with the next room seen through it, which you rush through once it has loaded.
 * `arrive` is the doorway you come in by: its photo (bundle/arrivals/<id>.jpg) shows if there is one.
 */
export function mountLoadingScreen(
  container: HTMLElement,
  what = 'scene',
  throughPortal = false,
  arrive: string | null = null,
): LoadingScreen {
  const root = document.createElement('div');
  root.className = throughPortal ? 'loading portal' : 'loading';
  const title = document.createElement('h1');
  title.textContent = throughPortal ? 'Entering the next room' : 'AtomSpace';
  const bar = document.createElement('div');
  bar.className = 'loading-bar';
  bar.setAttribute('role', 'progressbar');
  bar.setAttribute('aria-label', `Loading ${what}`);
  bar.setAttribute('aria-valuemin', '0');
  bar.setAttribute('aria-valuemax', '100');
  const fill = document.createElement('div');
  bar.append(fill);
  const status = document.createElement('p');
  status.textContent = `Loading ${what}…`;
  root.append(title, bar, status);
  container.append(root);
  const vortex = throughPortal ? mountVortex(root, [
        ...(arrive ? [arrivalPhotoUrl(what, arrive)] : []),
        thumbnailUrl({ scene: what, name: what }),
      ]) : null;
  if (throughPortal) {
    void loadWorlds()
      .then((worlds) => {
        const world = worlds.find((w) => w.scene === what);
        if (world) title.textContent = `Entering ${world.name}`;
      })
      .catch(() => {}); // no worlds.json: keep the generic title
  }

  return {
    setProgress: (percent) => {
      const value = Math.round(Math.min(percent, 100));
      fill.style.width = `${value}%`;
      bar.setAttribute('aria-valuenow', String(value));
      vortex?.setProgress(value / 100);
      // The file is down at 100%, but the splats still have to be processed before they appear.
      status.textContent = value < 100 ? `Loading ${what}… ${value}%` : `Preparing ${what}…`;
    },
    remove: () => {
      if (!vortex) return root.remove();
      root.classList.add('leaving'); // the words go first, then you rush through the portal
      vortex.pushThrough(() => root.remove());
    },
  };
}

