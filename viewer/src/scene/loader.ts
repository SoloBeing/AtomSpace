import { type FloorHeights, loadFloorHeights } from '../nav/floorHeights';

export type Vec3 = [number, number, number];

export interface Manifest {
  format_version: 1;
  scene: string;
  created_at: string;
  track: 'fallback' | 'fast';
  keyframes: number;
  world_from_recon: number[];
  scale: {
    source: 'user' | 'sensor' | 'unscaled';
    factor: number;
    reference?: { a: Vec3; b: Vec3; distance_m: number };
  };
  files: { splat: string; navmesh: string | null; pois: string };
  /** Plan view for the minimap; bounds are [min_x, min_z, max_x, max_z] in world metres. */
  topview?: { file: string; bounds_xz: [number, number, number, number] };
}

export interface Navmesh {
  format_version: 1;
  units: 'm';
  agent: { radius_m: number; height_m: number; max_climb_m: number };
  vertices: Vec3[];
  polygons: { v: number[]; n?: number[] }[];
  /** Height grid of a stepped or tiered floor (bundle floor.bin, int16 cm); absent on flat floors, which are at y = 0. */
  floor?: { file: string; origin_xz: [number, number]; cell_m: number; width: number; height: number };
}

export interface Poi {
  id: string;
  name: string;
  aliases?: string[];
  category?: string;
  position: Vec3;
  view?: { position: Vec3; target: Vec3 };
  /** A doorway to another scene; `arrive` is the POI id there to land at. */
  portal?: { scene: string; arrive?: string };
  source: 'manual' | 'auto';
}

export interface SceneBundle {
  baseUrl: string;
  manifest: Manifest;
  navmesh: Navmesh | null;
  /** Exact floor heights on a stepped floor; null on a flat one, where the navmesh heights are exact. */
  floor: FloorHeights | null;
  pois: Poi[];
  splatUrl: string;
}

/** An entry in worlds.json, which sits beside the scene folders. */
export interface World {
  scene: string;
  name: string;
  /** The room has a working AR navigation page; its card then offers it. */
  ar?: boolean;
}

const SCENES_BASE_URL = import.meta.env.VITE_SCENES_BASE_URL ?? '/scenes';

async function fetchJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText} for ${url}`);
  return res.json() as Promise<T>;
}

export function parseWorlds(data: unknown): World[] {
  const worlds = (data as { worlds?: unknown } | null)?.worlds;
  if (!Array.isArray(worlds) || worlds.length === 0) throw new Error('worlds.json lists no worlds');
  for (const world of worlds as Partial<World>[]) {
    const badAr = world.ar !== undefined && typeof world.ar !== 'boolean';
    if (typeof world.name !== 'string' || !/^[A-Za-z0-9_-]+$/.test(world.scene ?? '') || badAr) {
      throw new Error(`Bad entry in worlds.json: ${JSON.stringify(world)}`);
    }
  }
  return worlds as World[];
}

export async function loadWorlds(): Promise<World[]> {
  return parseWorlds(await fetchJson<unknown>(`${SCENES_BASE_URL}/worlds.json`));
}

export function thumbnailUrl(world: World): string {
  return `${SCENES_BASE_URL}/${encodeURIComponent(world.scene)}/bundle/thumbnail.jpg`;
}

/** The photo of doorway `poiId` in `scene`, shown on the way in. */
export function arrivalPhotoUrl(scene: string, poiId: string): string {
  return `${SCENES_BASE_URL}/${encodeURIComponent(scene)}/bundle/arrivals/${encodeURIComponent(poiId)}.jpg`;
}

/** Fetches each world's thumbnail so the carousel opens complete. A missing one doesn't count as a failure. */
export async function preloadThumbnails(worlds: World[], onProgress: (percent: number) => void): Promise<void> {
  let done = 0;
  await Promise.all(
    worlds.map(
      (world) =>
        new Promise<void>((resolve) => {
          const image = new Image();
          image.onload = image.onerror = () => {
            onProgress((++done / worlds.length) * 100);
            resolve();
          };
          image.src = thumbnailUrl(world);
        }),
    ),
  );
}

export async function loadScene(name: string): Promise<SceneBundle> {
  const baseUrl = `${SCENES_BASE_URL}/${encodeURIComponent(name)}/bundle`;
  const manifest = await fetchJson<Manifest>(`${baseUrl}/manifest.json`);
  const [navmesh, poisFile] = await Promise.all([
    manifest.files.navmesh ? fetchJson<Navmesh>(`${baseUrl}/${manifest.files.navmesh}`) : Promise.resolve(null),
    fetchJson<{ format_version: 1; pois: Poi[] }>(`${baseUrl}/${manifest.files.pois}`),
  ]);
  const floor = navmesh?.floor ? await loadFloorHeights(`${baseUrl}/${navmesh.floor.file}`, navmesh.floor) : null;
  return { baseUrl, manifest, navmesh, floor, pois: poisFile.pois, splatUrl: `${baseUrl}/${manifest.files.splat}` };
}
