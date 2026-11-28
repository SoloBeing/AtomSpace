# File structure

```
AtomSpace/
├── README.md
├── LICENSE                       # MIT, our own code only
├── THIRD_PARTY_NOTICES.md        # dependency licenses, images and sample data
├── .gitignore                    # ignores scene working data, build artifacts
├── .gitattributes                # Git LFS for *.splat/*.ply/*.mp4/*.mov; LF endings for *.sh
│
├── env/                          # GPU machine setup (WSL2 / Linux)
│   ├── README.md                 # step-by-step setup + troubleshooting
│   ├── environment.yml           # conda: python 3.11, CUDA 12.8 toolkit, ffmpeg, cmake
│   ├── requirements-gpu.txt      # torch/torchvision from the cu128 index (Turing → Blackwell)
│   ├── setup_wsl.sh              # checks GPU (≥ sm_75, ≥ 4 GB), installs MapAnything + pycolmap, builds gsplat
│   └── smoke_test.py             # GPU/arch/profile check, gsplat forward+backward, MapAnything + pycolmap import
│
├── docs/images/                  # README figures
├── test/testroom/frames/         # sample data: 101 keyframes, see test/README.md
│
├── pipeline/                     # Python: video → scene bundle
│   ├── pyproject.toml            # package metadata, dependencies, defines the `atomspace` command
│   ├── atomspace/
│   │   ├── cli.py                # run | ingest | reconstruct | splat | scale | navmesh | bundle
│   │   ├── config.py             # VRAM profiles, stage settings, ScenePaths (every file location)
│   │   ├── gpu.py                # VRAM detection, profile selection, gpu_stage() logging
│   │   ├── bundle.py             # writes manifest.json, validates bundle against schemas/
│   │   ├── ingest/
│   │   │   ├── stray.py          # Stray Scanner recordings: odometry, depth, confidence
│   │   │   ├── probe.py          # ffprobe metadata + sensor sidecar detection
│   │   │   ├── route.py          # fallback (default) vs fast track
│   │   │   ├── slice.py          # ffmpeg frame extraction
│   │   │   ├── blur.py           # Laplacian-variance sharpness filter
│   │   │   └── dedupe.py         # motion-based keyframe selection, capped by profile
│   │   ├── reconstruct/
│   │   │   ├── mapanything_sfm.py  # MapAnything poses + dense points, COLMAP bundle adjustment
│   │   │   ├── lidar.py          # depth unprojection, intrinsics rescale, point colours
│   │   │   ├── cloud.py          # voxel thinning for the merged sensor cloud
│   │   │   ├── sensor_track.py   # fast track: ARKit/ARCore poses + LiDAR depth
│   │   │   ├── export.py         # Reconstruction → transforms.json + dense_points.ply
│   │   │   └── scale.py          # user scale reference → recon-to-meters factor
│   │   ├── splat/
│   │   │   ├── train.py          # gsplat training within profile limits
│   │   │   └── compress.py       # 3DGS .ply → web .splat
│   │   └── navmesh/
│   │       ├── floor.py          # RANSAC floor + align to +Y up
│   │       ├── obstacles.py      # occupancy grid between ankle and head height; walked floor kept free
│   │       └── polygonize.py     # 0.15 m erosion → outlines → triangles → navmesh dict
│   └── tests/                    # blur, dedupe, floor, gpu, ingest, navmesh, reconstruct, splat
│
├── viewer/                       # Three.js web client (runs on any machine)
│   ├── package.json              # three, @mkkellogg/gaussian-splats-3d, fuse.js, vite
│   ├── package-lock.json
│   ├── vite.config.ts            # dev server also serves scenes/<name>/bundle/* and saves POIs
│   ├── tsconfig.json
│   ├── index.html
│   └── src/                      # *.test.ts files sit beside the code they test
│       ├── main.ts               # ?scene=<name> loads a bundle; &admin enables admin tools
│       ├── vite-env.d.ts         # VITE_SCENES_BASE_URL (CDN base in production)
│       ├── gaussian-splats-3d.d.ts  # types for the parts of the splat library we use
│       ├── scene/
│       │   ├── loader.ts         # fetches manifest, navmesh, pois; bundle types
│       │   └── splatRenderer.ts  # splat viewer placed by world_from_recon
│       ├── controls/
│       │   ├── firstPerson.ts    # WASD + mouse look, Shift to sprint, Space to jump, proposes moves
│       │   ├── touch.ts          # phone controls: left thumb walks, right thumb looks
│       │   ├── navmeshGuard.ts   # lookahead dead stop + floor snap
│       │   └── sounds.ts         # synthesised footstep, jump and landing sounds
│       ├── nav/
│       │   ├── pathfinder.ts     # A* over navmesh polygons
│       │   ├── directions.ts     # route from where you stand to a POI, updated as you walk
│       │   └── routeLine.ts      # route ribbon on the floor
│       ├── poi/
│       │   ├── search.ts         # fuzzy search (name, aliases, category)
│       │   ├── flyTo.ts          # camera flight to a POI
│       │   └── pins.ts           # 3D pins with labels
│       ├── admin/
│       │   ├── panel.ts          # shared admin side panel
│       │   ├── scaleTool.ts      # two points + distance → `atomspace scale` command
│       │   ├── poiEditor.ts      # place, name and save POIs, incl. doorway portals (needs `npm run dev`)
│       │   ├── routeTool.ts      # click anywhere to see the walking route there
│       │   └── navmeshOverlay.ts # draws the navmesh over the splat
│       └── ui/
│           ├── searchBar.ts
│           ├── poiCard.ts        # POI details and walking distance
│           ├── routeStatus.ts    # distance left / arrived banner
│           ├── portal.ts         # offers to walk through a doorway into another scene
│           ├── worldCarousel.ts  # chooser at the bare address, and the link back to it
│           ├── loadingScreen.ts  # shown while a scene loads
│           ├── controlsHint.ts   # controls hint
│           ├── fpsCounter.ts     # on-screen FPS counter
│           └── styles.css
│
├── scenes/worlds.json            # the worlds offered in the carousel
├── scenes/<name>/                # one folder per captured space
│   ├── ingest.json               # video metadata, track, keyframe list
│   ├── raw/                      # input video                               (gitignored)
│   ├── frames/                   # keyframes                                 (gitignored)
│   ├── recon/                    # transforms.json, dense_points.ply (LFS), scale.json,
│   │                             # world.json; everything else here is gitignored
│   ├── logs/                     # per-stage duration + peak VRAM            (gitignored)
│   └── bundle/                   # what the viewer loads
│       ├── manifest.json
│       ├── scene.splat
│       ├── navmesh.json          # absent until metric scale is set
│       ├── pois.json
│       └── thumbnail.jpg         # optional: a screenshot for the carousel card
│
├── schemas/                      # contract between pipeline and viewer
│   ├── manifest.schema.json
│   ├── navmesh.schema.json
│   └── pois.schema.json
│
└── docs/
    ├── architecture.md
    └── file_structure.md
```
