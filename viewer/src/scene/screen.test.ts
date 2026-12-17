import { describe, expect, it } from 'vitest';
import { parseScreen, pictureCorners, type ScreenSpec } from './screen';

// A 4 m × 2 m screen on the wall z = 0, audience at +z: seen from them, left is -x.
const spec: ScreenSpec = { format_version: 1, top_left: [-2, 3, 0], top_right: [2, 3, 0], bottom_left: [-2, 1, 0], video: 'screen.mp4' };

describe('screen', () => {
  it('letterboxes a 16:9 video into a 2:1 screen, centred, just in front of it', () => {
    const [tl, tr, bl, br] = pictureCorners(spec, 16 / 9);
    const width = 2 * (16 / 9);
    expect(tr.x - tl.x).toBeCloseTo(width); // full height, narrower than the screen
    expect(tl.y - bl.y).toBeCloseTo(2);
    expect(tl.x).toBeCloseTo(-width / 2); // centred
    expect(br.x).toBeCloseTo(width / 2);
    for (const c of [tl, tr, bl, br]) expect(c.z).toBeCloseTo(0.02); // towards the audience
  });

  it('fits a wide video by width', () => {
    const [tl, tr, bl] = pictureCorners(spec, 3);
    expect(tr.x - tl.x).toBeCloseTo(4);
    expect(tl.y - bl.y).toBeCloseTo(4 / 3);
  });

  it('accepts a valid file and rejects broken ones', () => {
    expect(parseScreen(spec)).toEqual(spec);
    expect(parseScreen({ ...spec, video: '../x.mp4' })).toBeNull();
    expect(parseScreen({ ...spec, video: 'screen.webm' })).toBeNull();
    expect(parseScreen({ ...spec, top_right: [-2, 3, 0.1] })).toBeNull(); // corners on top of each other
    expect(parseScreen({ ...spec, bottom_left: [1, 2] })).toBeNull();
    expect(parseScreen(null)).toBeNull();
  });
});
