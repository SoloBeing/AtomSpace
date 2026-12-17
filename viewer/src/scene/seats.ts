import type { FloorHeights } from '../nav/floorHeights';
import type { Vec3 } from './loader';

/** A row of seats: the first and last seat as clicked on the seat cushions, with the rest spaced evenly between. */
export interface SeatRow {
  first: Vec3;
  last: Vec3;
  seats: number;
}

/** bundle/seats.json: where an audience sits, row 1 first, and the point on the stage they look at. World metres. */
export interface Seats {
  format_version: 1;
  stage: Vec3;
  rows: SeatRow[];
}

const MAX_SEATS_PER_ROW = 200;
/** Seated eye height above the floor under the seat. */
export const SEATED_EYE_M = 1.2;
// Without floor heights: eye above the clicked cushion (cushions ~0.5 m up).
export const SEATED_EYE_ABOVE_SEAT_M = 0.7;

const isVec3 = (v: unknown): v is Vec3 =>
  Array.isArray(v) && v.length === 3 && v.every((n) => typeof n === 'number' && Number.isFinite(n));

/** The seats file as typed data, or null if it isn't one. Also used by the dev server before saving. */
export function parseSeats(data: unknown): Seats | null {
  const d = data as Partial<Seats> | null;
  if (!d || d.format_version !== 1 || !isVec3(d.stage) || !Array.isArray(d.rows) || d.rows.length === 0) return null;
  const rowsOk = d.rows.every(
    (r) =>
      r &&
      isVec3(r.first) &&
      isVec3(r.last) &&
      Number.isInteger(r.seats) &&
      r.seats >= 1 &&
      r.seats <= MAX_SEATS_PER_ROW,
  );
  return rowsOk ? { format_version: 1, stage: d.stage, rows: d.rows } : null;
}

/** Where seat `seat` (1-based) of a row is: evenly spaced from the first seat to the last. */
export function seatPosition(row: SeatRow, seat: number): Vec3 {
  const t = row.seats > 1 ? (seat - 1) / (row.seats - 1) : 0;
  return [0, 1, 2].map((i) => row.first[i] + (row.last[i] - row.first[i]) * t) as Vec3;
}

/** The camera position for sitting in a seat: SEATED_EYE_M above the floor there, if `floor` knows it. */
export function seatEye(row: SeatRow, seat: number, floor: FloorHeights | null = null): Vec3 {
  const [x, y, z] = seatPosition(row, seat);
  const ground = floor?.at(x, z);
  return [x, ground != null ? ground + SEATED_EYE_M : y + SEATED_EYE_ABOVE_SEAT_M, z];
}

/** The scene's seats.json, or null when it has none (most scenes) or it is malformed. */
export async function loadSeats(baseUrl: string): Promise<Seats | null> {
  try {
    const res = await fetch(`${baseUrl}/seats.json`);
    if (!res.ok) return null;
    const seats = parseSeats(await res.json());
    if (!seats) console.warn('seats.json is malformed; seat view is off');
    return seats;
  } catch {
    return null; // a host may answer a missing file with an HTML page, which isn't JSON
  }
}
