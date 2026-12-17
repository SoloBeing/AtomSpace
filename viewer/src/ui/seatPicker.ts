import type { Seats } from '../scene/seats';

export interface SeatPicker {
  /** Shows "Row r, Seat s" with a Stand up button, or the picker again when null. */
  setSeated(seat: { row: number; seat: number } | null): void;
  /** Shown only while seated: extra controls go here (the screen's sound button). */
  readonly sittingSlot: HTMLElement;
}

/** "Seat view": choose a row and a seat, then walk there or view it now, seated facing the stage; Stand up to walk again. */
export function mountSeatPicker(
  container: HTMLElement,
  seats: Seats,
  touch: boolean,
  onView: (row: number, seat: number, walk: boolean) => void,
  onTour: (row: number) => void,
  onStandUp: () => void,
): SeatPicker {
  const box = document.createElement('section');
  box.className = touch ? 'seat-picker touch' : 'seat-picker';
  box.setAttribute('aria-label', 'Seat view');

  const title = document.createElement('h2');
  title.textContent = 'Seat view';

  const choose = document.createElement('div');
  choose.className = 'seat-picker-choose';
  const field = (text: string, select: HTMLSelectElement) => {
    const label = document.createElement('label');
    label.textContent = text;
    label.append(select);
    return label;
  };
  const rowSelect = document.createElement('select');
  const seatSelect = document.createElement('select');
  const options = (select: HTMLSelectElement, count: number) => {
    select.replaceChildren(
      ...Array.from({ length: count }, (_, i) => new Option(String(i + 1), String(i + 1))),
    );
  };
  options(rowSelect, seats.rows.length);
  const fillSeats = () => {
    const keep = Number(seatSelect.value) || 1;
    options(seatSelect, seats.rows[Number(rowSelect.value) - 1].seats);
    seatSelect.value = String(Math.min(keep, seatSelect.options.length));
  };
  fillSeats();
  rowSelect.addEventListener('change', fillSeats);
  const button = (text: string, walk: boolean) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = text;
    b.addEventListener('click', () => onView(Number(rowSelect.value), Number(seatSelect.value), walk));
    return b;
  };
  const tour = document.createElement('button');
  tour.type = 'button';
  tour.textContent = 'View row angles';
  tour.title = 'Glide from seat 1 to the last seat of this row, seated, facing the stage';
  tour.addEventListener('click', () => onTour(Number(rowSelect.value)));
  choose.append(field('Row', rowSelect), field('Seat', seatSelect), button('Walk there', true), button('View now', false), tour);

  const sitting = document.createElement('div');
  sitting.className = 'seat-picker-sitting';
  sitting.hidden = true;
  const where = document.createElement('p');
  const stand = document.createElement('button');
  stand.type = 'button';
  stand.textContent = 'Stand up';
  stand.addEventListener('click', onStandUp);
  const hint = document.createElement('p');
  hint.className = 'seat-picker-hint';
  hint.textContent = touch ? 'Drag to look around' : 'Look around with the mouse';
  const slot = document.createElement('div');
  sitting.append(where, hint, slot, stand);

  box.append(title, choose, sitting);
  container.append(box);

  return {
    sittingSlot: slot,
    setSeated(seat) {
      choose.hidden = !!seat;
      sitting.hidden = !seat;
      if (seat) where.textContent = `Row ${seat.row}, Seat ${seat.seat}`;
    },
  };
}
