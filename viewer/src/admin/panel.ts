/** A titled box in the admin column; created on first use, stacked in call order. */
export function adminPanel(title: string): HTMLElement {
  let column = document.querySelector<HTMLElement>('.admin');
  if (!column) {
    column = document.createElement('div');
    column.className = 'admin';
    // Collapses the column to this one button, so whatever is under it (the seat picker) can be reached.
    const toggle = document.createElement('button');
    toggle.className = 'admin-toggle';
    toggle.textContent = 'Hide admin panels';
    toggle.setAttribute('aria-expanded', 'true');
    toggle.addEventListener('click', () => {
      const collapsed = column!.classList.toggle('collapsed');
      toggle.textContent = collapsed ? 'Show admin panels' : 'Hide admin panels';
      toggle.setAttribute('aria-expanded', String(!collapsed));
    });
    column.append(toggle);
    document.getElementById('app')!.append(column);
  }
  const panel = document.createElement('section');
  const heading = document.createElement('h2');
  heading.textContent = title;
  panel.append(heading);
  column.append(panel);
  return panel;
}

/** A line of text in a panel, e.g. why its tool isn't available for this scene. */
export function adminNote(panel: HTMLElement, text: string): void {
  const note = document.createElement('p');
  note.textContent = text;
  panel.append(note);
}
