# Architecture

## Goal

Floor plans are hard to read, and they don't look anything like the place you're standing in. So what if a building came with a link instead? Open it and you're inside a walkable, photorealistic 3D copy. Look around in first person, search for a room or an item, and fly straight to it.

That's where AtomSpace is today. The bigger goal is Google Maps for indoors: hold up your phone and follow walking directions through its camera to wherever you're headed.

## Scope

| Built today | Long-term |
|---|---|
| Video ingestion with blur and duplicate filtering, and sensor capture: ARKit poses + LiDAR depth via Stray Scanner | ARKit/ARCore and LiDAR fast track for capture |
| MapAnything reconstruction + bundle adjustment (poses + dense points) | AI auto-tagging of POIs |
| 3D Gaussian splat for visuals | Multi-level navmesh, including stairs |
| Navmesh for collision, A* walking routes with a floor ribbon | VPS indexer (`vps_index.bin`) |
| Free-roam viewer with dead-stop collision | In-person AR HUD |
| Manual POI tagging + fuzzy search + fly-to | |
| Doorway portals between scenes | |

## Long-term architecture

This is the complete product we're aiming for. Everything marked `planned` hasn't been built yet, and its design may change.

```
CAPTURE    any phone video  ·  iPhone LiDAR via Stray Scanner  ·  ARCore (planned)  ·  sensor capture: ARKit/ARCore + LiDAR (planned)
    │
    ▼
BUILD      ingest → reconstruct → splat
           scale → navmesh, multi-level with stairs (planned)
           POIs: manual, AI auto-tagging (planned)
           VPS indexer (planned)
    │
    ▼
BUNDLE     manifest.json · scene.splat · navmesh.json · pois.json
           vps_index.bin (planned)
    │
    ├──────────────────────────────┐
    ▼                              ▼
WEB VIEWER                     IN-PERSON AR (planned)
explore from anywhere          navigate on site
free roam · search · fly-to    VPS: find the phone's position
A* route ribbon · portals       A* route to the destination
                               AR HUD: directions through the camera
```

The same bundle serves both sides, so a scene built for the web viewer can later guide people through the real building. Navmesh polygons store their neighbours, which is what the viewer's A* routes run on.

## Current pipeline

```
[0] CAPTURE        smartphone video, 1080p, slow layered loops, finish where you started
        │ .mp4
        ▼
[1] INGEST         probe metadata → choose track → slice frames → drop blurry → drop near-duplicates
        │          fast track (poses AND depth present): copies the recording's sidecars
        │          into raw/, slices by frame index with the filters on a 6 fps-equivalent
        │          stride, and records each keyframe's source_index
        │ frames/*.jpg (≤ profile.max_keyframes) + ingest.json
        ▼
[2] RECONSTRUCT    fast track: the device's poses, intrinsics and depth go to MapAnything
        │          as inputs (OpenCV cam2world, is_metric_scale set), so it completes what
        │          the sensor could not reach instead of solving the room from scratch.
        │          Bundle adjustment then refines poses with the measured intrinsics held
        │          fixed. Gates on camera shift and frame scale decide whether the scene may
        │          be called metric; logs/sensor_track.json and recon/world_up.json record it.
                   default track:    fallback (default): MapAnything (Apache-2.0 weights) → poses, intrinsics,
        │          dense points in one pass → COLMAP bundle adjustment (SIFT) sharpens the poses
        │          fast track (planned): ARKit/ARCore poses + LiDAR depth from capture sidecars
        │ recon/transforms.json + recon/dense_points.ply   (recon space, roughly metric)
        ├───────────────────────────────┐
        ▼                               ▼
[3] SPLAT                         [4] SCALE (user)
    gsplat, seeded from               two points + real distance → recon/scale.json
    dense points                        │
        │ bundle/scene.splat            ▼
        │                         [5] NAVMESH
        │                             floor RANSAC (camera up picks the floor), or the
        │                             recorded gravity on the sensor track → align
        │                             +Y up → occupancy grid (ankle → head height) →
        │                             eroded by 0.15 m agent radius → outlines → triangles
        │                               │ bundle/navmesh.json + recon/world.json
        └───────────────┬───────────────┘
                        ▼
[6] BUNDLE         manifest.json + empty pois.json if new; everything validated against schemas/
                        │
                        ▼
[7] VIEWER         Three.js + gaussian-splats-3d
                   WASD free-roam · navmesh dead stop · POI pins · search · fly-to
                   A* directions · doorway portals to other scenes · footstep sounds
                   admin (?admin): scale tool, POI editor, route tool, navmesh overlay
```

## Coordinate spaces

- **Recon space:** whatever MapAnything produced. Arbitrary orientation, roughly metric scale. The splat stays in this space.
- **World space:** meters, +Y up, floor at y = 0. Navmesh and POIs live here.
- **`manifest.world_from_recon`:** a 4x4 matrix (column-major) holding the scale factor and floor alignment. The viewer applies it to the splat so everything lines up. Changing the scale never requires retraining the splat.

## Metric scale

MapAnything's output is only roughly metric, so scale comes from the user: click two points with a known real distance (a door is about 2 m) in the viewer's scale tool, or pass them to `atomspace scale`. Until then the scene is `unscaled`, has no navmesh, and can still be viewed (`bundle` stands it upright around the first camera, so the scale tool has a usable view). On the fast track, sensor poses will already be metric (`source: "sensor"`).

## Collision

There's no physics engine. Each frame the controls propose a move, and `NavmeshGuard.tryMove` checks whether the new position is still on the navmesh. If it isn't, the camera doesn't move at all: a dead stop, with no sliding along walls. On the navmesh, the camera is snapped to floor height + 1.6 m.

## GPU profiles

Processing targets NVIDIA RTX 20-series or newer cards. `splat` runs from 4 GB of VRAM (8 GB recommended); `reconstruct` needs 12 GB, so smaller cards run it on Kaggle or Colab. `gpu.resolve_profile()` picks limits by detected VRAM:

| Profile | Keyframes | Splat resolution | Max Gaussians |
|---|---|---|---|
| `vram_4gb` | 101 | 1/2 | 1.5M |
| `vram_8gb` | 101 | 1/2 | 1.5M |
| `vram_12gb` | 101 | 1/2 | 3M |
| `vram_24gb` | 200 | full | 6M |
| `vram_40gb` | 400 | full | 6M |

Keyframes stop at 101 below 24 GB because that's what MapAnything fits on a 15 GB Kaggle T4. GPU stages write duration and peak VRAM to `scenes/<name>/logs/` so the limits can be tuned on real scenes. Reconstruct has run on a Kaggle T4 (101 keyframes) and on a Colab A100 80 GB (400 keyframes, 28.3 GiB peak); the 200-keyframe profile is untested.

## Decisions

| Decision | Reason |
|---|---|
| MapAnything + bundle adjustment instead of MASt3R or COLMAP alone | MASt3R's licence is non-commercial; COLMAP + GLOMAP failed on one of our own rooms; bundle adjustment removes the streaks a feed-forward model's poses leave in the splat |
| User-supplied metric scale | Simple and reliable; no dependency on phone sensors |
| Pure-vision track is the default | Works with any phone; the sensor track will be a speedup when data exists |
| Dead-stop collision instead of wall sliding | Predictable, trivial to implement, no physics engine |
| Profiles by VRAM, not by GPU model | Limits follow available memory, so bigger cards get better quality |
| WSL2, no Docker | CUDA extensions build cleanly with gcc; no Docker GPU setup on Windows |
| Navmesh polygons store neighbours | A* routes run on any scene's navmesh without extra data |
| Sensor geometry is given to MapAnything, not reconciled afterwards | It accepts `camera_poses`, `intrinsics` and `depth_z` per view; the accuracy improves with them, and the previous design's similarity fit existed only because MASt3R refused known poses (`assert False, 'inverse kinematic chain not yet implemented'`, sparse_ga.py:247) |
| Unmeasured depth is passed as zero | The model defines validity as `depth > 0`, normalises over non-zero pixels, and its training sparsifies real depth by zeroing it. There is no input mask key, and NaN would spread through the `depth_z` to `depth_along_ray` norm |
| Depth is resampled nearest-neighbour | Any smoother interpolation blends a measured pixel with the zero beside it and hands the model a surface the sensor never saw |
| Bundle adjustment holds the device's intrinsics fixed on this track | Sharing one camera would replace a measured principal point with the image centre and re-solve a measured focal, bending reprojections toward the frame edges |
| The gate covers BA's frame scale, not just camera shift | The remap divides that scale out, so without it a mis-sized room ships stamped metric; a near-uniform error barely moves a camera |
| The fast track needs poses *and* depth | Stray Scanner cannot record one without the other, so poses alone means an incomplete folder, and the vision path handles it rather than failing mid-run |
| A rotation flag is refused on the fast track | ffmpeg applies it to the frames while the odometry intrinsics and depth maps stay in the sensor's own orientation |
| Lens distortion is ignored | MapAnything's intrinsics are strict pinhole and COLMAP is seeded PINHOLE; this carries the vision path's existing assumption rather than adding a new one |
