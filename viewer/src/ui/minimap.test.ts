import { describe, expect, it } from 'vitest';
import { alignedBox, centredOn, clampView, zoomView } from './minimap';

describe('centredOn', () => {
  // You stand at (3, -2) on a 100 px map at 10 px per metre.
  const toMap = centredOn(3, -2, 10, 100);

  it('puts you in the middle', () => {
    expect(toMap(3, -2)).toEqual([50, 50]);
  });

  it('draws north-up: a metre further along -z is 10 px higher', () => {
    expect(toMap(3, -3)).toEqual([50, 40]);
  });

  it('draws east to the right: a metre along +x is 10 px right', () => {
    expect(toMap(4, -2)).toEqual([60, 50]);
  });
});

describe('alignedBox', () => {
  const rectangle = (w: number, h: number, turn: number): [number, number][] =>
    [[0, 0], [w, 0], [w, h], [0, h]].map(([x, y]) => [
      5 + x * Math.cos(turn) - y * Math.sin(turn),
      7 + x * Math.sin(turn) + y * Math.cos(turn),
    ]);

  it('lays a tilted long room across, cropped to it', () => {
    const { box } = alignedBox(rectangle(10, 2, 0.5), 0);
    expect(box.maxX - box.minX).toBeCloseTo(10);
    expect(box.maxY - box.minY).toBeCloseTo(2);
  });

  it('turns a tall room on its side', () => {
    const { box } = alignedBox(rectangle(2, 10, 0.2), 1);
    expect(box.maxX - box.minX).toBeCloseTo(12);
    expect(box.maxY - box.minY).toBeCloseTo(4);
  });
});

describe('zoomView', () => {
  const whole = { zoom: 1, x: 0, y: 0 };

  it('keeps the point under the fingers still', () => {
    const v = zoomView(whole, 2, 100, 50, 400, 200);
    expect(v.zoom).toBe(2);
    expect(100 * v.zoom + v.x).toBeCloseTo(100); // the map point at card (100, 50) is still there
    expect(50 * v.zoom + v.y).toBeCloseTo(50);
  });

  it('stays between the whole room and 6x', () => {
    expect(zoomView(whole, 0.5, 0, 0, 400, 200)).toEqual(whole);
    expect(zoomView(whole, 100, 0, 0, 400, 200).zoom).toBe(6);
  });

  it("can't be panned past the room's edges", () => {
    expect(clampView({ zoom: 2, x: 50, y: -999 }, 400, 200)).toEqual({ zoom: 2, x: 0, y: -200 });
  });
});
