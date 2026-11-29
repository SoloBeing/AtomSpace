# <img src="docs/images/logo.png" alt="AtomSpace logo" height="80" align="absmiddle"> AtomSpace

Got a phone and a room? Walk around filming for a minute or two, run one command, and step inside your own space in the browser. AtomSpace is still in its early stages, so expect a few rough edges!

**[Try it now :D!](https://atomspace-deploy.vercel.app/)**

Or watch a 26-second walk through Clite first (click to play): labels on things, the minimap, and a route to the projector.

[![Walking through Clite in the live app](docs/images/walkthrough.jpg)](docs/videos/walkthrough.mp4)

## What you can do

The live demo is three rooms of our college, each filmed on a phone and joined by their doorways: Clite, Lab and Classroom.

- **Walk around** in first person, with collision, so you stay on the floor and out of the furniture.
- **Click a point of interest** (a pin with a label) to see what it is and how far away it is.
- **Search** for something by name, like "projector" or "bag rack". Typos are fine.
- **Get directions:** a trail of green arrows leads you around desks and shelves to whatever you picked, and updates as you walk.
- **Check the minimap** in the corner to see where you are and which way you're facing.
- **Walk up to a glowing doorway** and it offers to take you into the next room.

A few things worth knowing:

- Each room is a 47–60 MB download, so it takes about 20–30 seconds to open on home Wi-Fi.
- If the loading screen gets stuck, refresh the page. A dropped download doesn't recover on its own yet.
- On a laptop with two graphics cards, make sure the browser uses the fast one. On Windows: Settings → System → Display → Graphics → your browser → High performance. On the built-in graphics we saw about 25 FPS instead of 90–110.

## Setup

### Requirements

- **Viewer and CPU stages:** Node 20+, Python 3.10+, any modern browser.
- **GPU stages (`reconstruct`, `splat`):** an NVIDIA GPU of the Turing generation or newer (e.g. T4, RTX 20 series and up, A100). We ran them in the cloud: a free Kaggle T4 (16 GB) handles 101 keyframes, and a Colab A100 (40 or 80 GB) handles 400, which is what the live rooms use. `reconstruct` needs at least 12 GB; `splat` alone runs from 4 GB. See [env/README.md](env/README.md).

### Clone

```bash
sudo apt install -y git-lfs    # do this first, or large files arrive as small text pointers
git clone https://github.com/SoloBeing/AtomSpace.git
cd AtomSpace
```

### GPU machine

Follow [env/README.md](env/README.md). In short:

```bash
bash env/setup_wsl.sh          # conda environment, MapAnything, pycolmap, gsplat
conda activate atomspace
python env/smoke_test.py
```

`setup_wsl.sh` needs conda, so it doesn't work on Kaggle or Colab. For those, see [Reconstruct on a cloud GPU](env/README.md#reconstruct-on-a-cloud-gpu).

Heads-up: we haven't re-run `setup_wsl.sh` since switching reconstruction to MapAnything. The cloud route above is the one we've tested end to end (Kaggle T4 and Colab A100).

### Viewer

```bash
cd viewer
npm install
npm run dev
```

Open `http://localhost:5173/?scene=<name>`. Add `&admin` for the admin tools: the scale tool, the POI editor (including doorways to other scenes), a route tester and a navmesh overlay. Saving POIs only works on the dev server.

## Reconstruct the sample scene

[`test/clite101/frames/`](test/README.md) holds 101 keyframes from the video of Clite, the first room in the live demo, so you can skip capture and ingest:

```bash
cp -r test/clite101/frames scenes/clite101/
atomspace reconstruct clite101
atomspace splat clite101
atomspace bundle clite101
cd viewer && npm install && npm run dev
```

Then open `http://localhost:5173/?scene=clite101`. `scenes/clite101/ingest.json` is already in the repository and lists the keyframes.

Expect a recognisable Clite that's a little softer than the live demo, which was built from 400 keyframes of the same video. On a free Kaggle T4, `reconstruct` and `splat` took about 23 minutes together in our run. The scene opens without collision until you set its scale (see below).

## Reconstruct your own space

Walk the room slowly in layered loops at different heights, finish where you started, and add close-ups of important objects. Use 1080p, with HDR, beauty modes and heavy stabilisation turned off.

```bash
atomspace run myroom path/to/video.mp4   # ingest, reconstruct, splat, bundle

# optional: metric scale, then collision
atomspace scale myroom --a 0.1 0.0 2.3 --b 0.1 1.1 2.3 --distance 2.0
atomspace navmesh myroom && atomspace bundle myroom
```

`--a` and `--b` are two points in reconstruction space, and `--distance` is their real separation in metres. The viewer's scale tool (`&admin`) picks them by clicking. Each stage reruns on its own: `atomspace {ingest,reconstruct,splat,scale,navmesh,bundle} <scene>`.

## Controls

| Action | Laptop | Phone |
|---|---|---|
| Walk | W A S D | Left thumb |
| Sprint | Hold Shift | Not available |
| Jump | Space | Not available |
| Look | Click the scene, then move the mouse | Right thumb |
| Mute sounds | M | Not available |
| Free the cursor | Esc | Not needed |

## Deploy

The viewer is static, so any static host works, and no special headers are needed.

```bash
cd viewer && npm run build
```

Serve `viewer/dist/` with each scene at `/scenes/<name>/bundle/`, or set `VITE_SCENES_BASE_URL` at build time to host scenes elsewhere.

To offer a choice of worlds, add `worlds.json` beside the scene folders. Visitors to the bare address then get a carousel, while `?scene=<name>` still opens a scene directly:

```json
{
  "format_version": 1,
  "worlds": [{ "scene": "clite101", "name": "Clite" }]
}
```

A world's card shows `bundle/thumbnail.jpg` from its scene, or a plain background if there isn't one. Without `worlds.json`, visitors need `?scene=<name>` in the URL.

## Tests

```bash
cd pipeline && pip install -e ".[dev]" && pytest -q     # 48 tests, no GPU needed (one is skipped without PyTorch)
cd viewer && npx tsc --noEmit && npx vitest run         # 57 tests
```

## Real video vs our 3D model

Each video plays through the 400 frames we kept from one room's phone video. On the left is the real frame. On the right is our splat, rendered from a camera moved 0.5 m to the right and 0.3 m up: a spot the phone never was. So you're seeing the room as a 3D model from a new angle, not a copy of the video. Things very close to the moved camera can smear, because the phone never saw them from that side.

Click a picture to open its video.

**Clite**



https://github.com/user-attachments/assets/db15ac3f-2413-43d3-b45a-a9c7592cb3ec



**Lab**



https://github.com/user-attachments/assets/3c434a2f-aae2-4cca-ba92-dcd4fff4cd60



**Classroom**



https://github.com/user-attachments/assets/aa4cd167-7fd5-4605-afe4-8a163d3106f2



## License

AtomSpace's own code is under the [MIT License](LICENSE).

Reconstruction uses MapAnything with its Apache-2.0 weights, so no part of the pipeline is non-commercial. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for every dependency's license, and for the images and sample data, which the MIT License doesn't cover.
