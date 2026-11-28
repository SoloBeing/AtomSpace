import { describe, expect, it } from 'vitest';
import { bundleFiles, type Manifest, parseWorlds } from './loader';

describe('parseWorlds', () => {
  it('reads the list', () => {
    const worlds = [{ scene: 'friend-terrace', name: "Friend's Terrace" }];
    expect(parseWorlds({ format_version: 1, worlds })).toEqual(worlds);
  });

  it('refuses an empty list, so the page can say what to do', () => {
    expect(() => parseWorlds({ format_version: 1, worlds: [] })).toThrow();
  });

  it('refuses anything else, such as an HTML fallback page', () => {
    expect(() => parseWorlds('<!doctype html>')).toThrow();
  });

  it('refuses a scene name that the scene server would not accept', () => {
    expect(() => parseWorlds({ worlds: [{ scene: '../secret', name: 'x' }] })).toThrow();
  });
});

describe('bundleFiles', () => {
  const manifest = {
    files: { splat: 'scene.splat', navmesh: 'navmesh.json', pois: 'pois.json' },
    topview: { file: 'topview.png', bounds_xz: [0, 0, 1, 1] },
  } as unknown as Manifest;

  it('lists everything the viewer loads for a scene', () => {
    expect(bundleFiles(manifest)).toEqual(['scene.splat', 'navmesh.json', 'pois.json', 'topview.png', 'thumbnail.jpg']);
  });

  it('leaves out what an unscaled scene does not have', () => {
    const bare = { files: { splat: 'scene.splat', navmesh: null, pois: 'pois.json' } } as unknown as Manifest;
    expect(bundleFiles(bare)).toEqual(['scene.splat', 'pois.json', 'thumbnail.jpg']);
  });
});
