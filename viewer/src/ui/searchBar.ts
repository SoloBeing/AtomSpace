import type { Found, PoiSearch } from '../poi/search';

/** Search input with a live results list; keyboard and click both select a result. */
export function mountSearchBar(container: HTMLElement, search: PoiSearch, onSelect: (poi: Found) => void): void {
  const root = document.createElement('div');
  root.className = 'search';
  const input = document.createElement('input');
  input.type = 'search';
  input.placeholder = 'Search this space (Ctrl+K)';
  input.setAttribute('aria-label', 'Search this space');
  const list = document.createElement('ul');
  root.append(input, list);
  container.append(root);

  let results: Found[] = [];
  let active = 0;

  const render = () => {
    list.replaceChildren(
      ...results.map((poi, i) => {
        const item = document.createElement('li');
        item.textContent = poi.room ? `${poi.name} · ${poi.room.name}` : poi.name;
        item.classList.toggle('active', i === active);
        // mousedown, not click: the input's blur would otherwise clear the list first.
        item.addEventListener('mousedown', (event) => {
          event.preventDefault();
          select(poi);
        });
        return item;
      }),
    );
  };

  const setResults = (next: Found[]) => {
    results = next;
    active = 0;
    render();
  };

  const select = (poi: Found) => {
    input.value = '';
    setResults([]);
    input.blur();
    onSelect(poi);
  };

  // Ctrl+K (⌘K on a Mac) jumps to the search box from anywhere, freeing the mouse if it's captured.
  document.addEventListener('keydown', (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
      event.preventDefault(); // the browser's own Ctrl+K goes to its address bar
      if (document.pointerLockElement) document.exitPointerLock();
      input.focus();
      input.select();
    }
  });
  input.addEventListener('input', () => setResults(search(input.value)));
  input.addEventListener('blur', () => setResults([]));
  input.addEventListener('keydown', (event) => {
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      if (results.length === 0) return;
      event.preventDefault();
      active = (active + (event.key === 'ArrowDown' ? 1 : -1) + results.length) % results.length;
      render();
    } else if (event.key === 'Enter' && results[active]) {
      select(results[active]);
    } else if (event.key === 'Escape') {
      input.blur();
    }
  });
}
