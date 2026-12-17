import { describe, expect, it } from 'vitest';
import { turnCue } from './turnCue';

describe('turnCue', () => {
  it('names the side and distance of the next real bend', () => {
    // Walk 3 m ahead (-z), then go left (-x).
    expect(turnCue([[0, 0, 0], [0, 0, -3], [-2, 0, -3]])).toBe('Turn left in 3.0 m');
    expect(turnCue([[0, 0, 0], [0, 0, -3], [2, 0, -3]])).toBe('Turn right in 3.0 m');
  });

  it('says "now" right at the bend and scales to real metres', () => {
    expect(turnCue([[0, 0, 0], [0, 0, -0.5], [-2, 0, -0.5]])).toBe('Turn left now');
    expect(turnCue([[0, 0, 0], [0, 0, -3], [-2, 0, -3]], 2)).toBe('Turn left in 6.0 m');
  });

  it('ignores gentle bends', () => {
    expect(turnCue([[0, 0, 0], [0, 0, -3], [-0.5, 0, -6]])).toBe('Straight on 6.0 m');
  });
});
