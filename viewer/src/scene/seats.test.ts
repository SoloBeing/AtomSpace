import { describe, expect, it } from 'vitest';
import { parseSeats, seatEye, seatPosition, SEATED_EYE_ABOVE_SEAT_M, SEATED_EYE_M } from './seats';

const row = { first: [0, 0.5, 0] as [number, number, number], last: [4, 1.5, 0] as [number, number, number], seats: 5 };

describe('seats', () => {
  it('spaces seats evenly from the first to the last', () => {
    expect(seatPosition(row, 1)).toEqual([0, 0.5, 0]);
    expect(seatPosition(row, 3)).toEqual([2, 1, 0]);
    expect(seatPosition(row, 5)).toEqual([4, 1.5, 0]);
  });

  it('puts a one-seat row on its first seat', () => {
    expect(seatPosition({ ...row, seats: 1 }, 1)).toEqual([0, 0.5, 0]);
  });

  it('raises the eye above the seat', () => {
    expect(seatEye(row, 1)[1]).toBeCloseTo(0.5 + SEATED_EYE_ABOVE_SEAT_M);
    expect(seatEye(row, 1, { at: () => 0.1 })[1]).toBeCloseTo(0.1 + SEATED_EYE_M); // floor known: from the floor
    expect(seatEye(row, 1, { at: () => null })[1]).toBeCloseTo(0.5 + SEATED_EYE_ABOVE_SEAT_M);
  });

  it('accepts a valid file and rejects broken ones', () => {
    const good = { format_version: 1, stage: [0, 1, -5], rows: [row] };
    expect(parseSeats(good)).toEqual(good);
    expect(parseSeats({ ...good, rows: [] })).toBeNull();
    expect(parseSeats({ ...good, stage: [0, 1] })).toBeNull();
    expect(parseSeats({ ...good, rows: [{ ...row, seats: 0 }] })).toBeNull();
    expect(parseSeats({ ...good, rows: [{ ...row, seats: 2.5 }] })).toBeNull();
    expect(parseSeats({ ...good, rows: [{ ...row, first: [0, Number.NaN, 0] }] })).toBeNull();
    expect(parseSeats(null)).toBeNull();
  });
});
