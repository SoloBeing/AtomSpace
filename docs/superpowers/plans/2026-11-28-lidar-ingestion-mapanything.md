# LiDAR Ingestion (MapAnything) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ingest a Stray Scanner recording (ARKit poses + LiDAR depth) and hand all of it to MapAnything as input, producing a metric, gravity-aligned scene bundle with no manual scale step.

**Architecture:** A `Track.FAST` route through the existing stages. Ingest copies the recording's sidecars and slices by frame index so each keyframe keeps the number naming its pose and depth map. Reconstruct builds MapAnything views carrying `img`, `intrinsics`, `depth_z`, `camera_poses` and `is_metric_scale`, runs inference and the existing bundle adjustment with ARKit's intrinsics held fixed, then merges the measured LiDAR cloud with MapAnything's. Downstream stages are unchanged except that the floor's normal comes from recorded gravity.

**Tech Stack:** Python 3.10+, numpy, scipy, opencv-python, Pillow, pytest. MapAnything and pycolmap on the GPU machine only. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-11-28-lidar-ingestion-design.md`

## Global Constraints

- Quality first, efficiency second; neither traded against correctness.
- The plain-video path must keep working bit-for-bit unchanged. Everything here is additive.
- Depth: 16-bit PNG, 256x192, **millimetres**. Confidence: 0/1/2, 0 unreliable. Colour: 1920x1440. Sensor range about 5 m.
- `odometry.csv` header, verbatim: `timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy, distortion_center_x, distortion_center_y`. Seconds, metres, **colour-frame pixels**.
- ARKit is +Y up / -Z forward; `export.py` applies `CV_TO_GL` itself, so readers produce **OpenCV cam2world** — which is also what MapAnything requires.
- MapAnything view keys, and only these: `img`, `data_norm_type` (both required), `depth_z`, `ray_directions`, `intrinsics`, `camera_poses`, `is_metric_scale`, `true_shape`, `idx`, `instance`. `depth_z` requires `intrinsics`; `intrinsics` and `ray_directions` conflict; if any view has `camera_poses`, view 0 must.
- **Unmeasured depth is zero, never NaN.** The model defines validity as `depth > 0` and normalises over non-zero pixels; NaN would propagate through the `depth_z` → `depth_along_ray` norm.
- **Nothing is rescaled for us.** `preprocess_input_views_for_inference` reads `view["img"].shape[-2:]`; `intrinsics` and `depth_z` must already match that resolution.
- Pixel-centre convention when rescaling a principal point: `c' = (c + 0.5) * s - 0.5`.
- ffmpeg 5+ for `-fps_mode`; `env/environment.yml` must pin it.
- All tests in this plan run without a GPU, without `mapanything`, and without `pycolmap`.

## Review Focus

Input classes the spec implies that no happy path exercises. Each has its test in the owning task.

1. **Resampling invents measurements** — 256x192 depth scaled up to the model's resolution must not turn a zero into a surface, or the model is told a wall exists where the sensor saw nothing. *(Task 2)*
2. **Frame counts disagree** between the colour stream, `odometry.csv` and `depth/`, so every pose attaches to the wrong image. *(Task 5)*
3. **The pose convention is wrong** — if Stray Scanner's quaternion is world-to-camera, geometry comes out inside-out and nothing downstream objects. *(Tasks 1 and 3)*
4. **Nothing in range** — a hall deeper than 5 m, or one keyframe pointed out of a window, which must not kill a capture that otherwise worked. *(Tasks 2 and 10)*
5. **A rotated capture** — a container rotation flag ffmpeg applies to frames but not to depth maps or intrinsics. *(Task 5)*

---

## File Structure

| File | Responsibility |
|---|---|
| `pipeline/atomspace/ingest/stray.py` | **Create (port).** Stray Scanner's on-disk format: recording discovery, odometry, depth, confidence. |
| `pipeline/atomspace/reconstruct/lidar.py` | **Create (port + extend).** Intrinsics rescale, depth unprojection, point colours, depth resampling for the model. |
| `pipeline/atomspace/reconstruct/cloud.py` | **Create.** `voxel_downsample`, which died with `mast3r_sfm.py`. |
| `pipeline/atomspace/reconstruct/sensor_track.py` | **Replace.** View construction and fast-track orchestration. |
| `pipeline/atomspace/reconstruct/mapanything_sfm.py` | **Modify.** Fixed-intrinsics bundle adjustment; return its statistics. |
| `pipeline/atomspace/ingest/{probe,route,slice,__init__}.py` | **Modify (port).** Recording detection, track choice, strided extraction, fast-track ingest. |
| `pipeline/atomspace/navmesh/{floor,__init__}.py` | **Modify (port).** Known-normal floor fit, wired on the sensor track. |
| `pipeline/atomspace/reconstruct/{scale,export}.py` | **Modify (port).** Report-gated metric scale; `world_up.json` staleness. |
| `pipeline/scripts/make_stray_fixture.py`, `test/strayroom/` | **Create (port).** Synthetic recording. |
| `pipeline/tests/test_{stray,lidar,cloud,route,sensor_track}.py` | **Create.** |
| `pipeline/tests/test_{ingest,floor,navmesh,reconstruct}.py` | **Modify.** |

Ported files come from `fork/lidar-ingestion`; read them with `git show fork/lidar-ingestion:<path>`. Port means bring across and re-verify, not copy blind.

**`reconstruct/align.py` is deliberately not ported.** It fitted two independently solved
trajectories onto each other, which is the step MapAnything's pose input removes. Its one
remaining use — checking BA's output still sits on ARKit's frame — cannot fail, because
`bundle_adjust` *constructs* its output through exactly such a fit. Do not bring it across out
of habit; `BAStats.frame_scale` is the number that check was reaching for.

**A note on the port tasks (1, 3, 4, 6).** Their tests come across with their code, so they
pass on the first run and there is no red-to-green cycle to watch. That is the nature of a
port, not a skipped discipline: the cycle was run when the code was first written, on the
branch being ported from. Every genuinely new behaviour in this plan — Tasks 2, 5, 7, 8 and 9
— has a failing test of its own to watch first.

---

### Task 1: Stray Scanner format reader

**Files:** Create `pipeline/atomspace/ingest/stray.py`, `pipeline/tests/test_stray.py`

**Interfaces — Produces:**
- `Recording(root, video: Path | None, odometry, depth: Path | None, confidence: Path | None)`
- `find_recording(path) -> Recording | None` (strict: needs `rgb.mp4` + `odometry.csv`)
- `find_sidecars(path) -> Recording | None` (needs `odometry.csv` only; for stages after ingest)
- `Odometry(timestamps, frames, cam_to_world, intrinsics)` — `(N,)`, `(N,)` int, `(N,4,4)` OpenCV cam2world, `(N,3,3)`
- `read_odometry(path) -> Odometry`, `read_depth_m(path) -> (H,W) float32 metres`, `read_confidence(path) -> (H,W) uint8`, `ARKIT_TO_OPENCV`

- [ ] **Step 1: Port the module and its tests** from `fork/lidar-ingestion`. Both files carry over unchanged; the reader already emits OpenCV cam2world, which is what MapAnything wants.

- [ ] **Step 2: Run them**

Run: `cd pipeline && python -m pytest tests/test_stray.py -v`
Expected: PASS, 13 tests, including the hand-computed identity and 90-degree pose cases and the per-row rejection of blank or non-finite values.

- [ ] **Step 3: Commit**

```bash
git add pipeline/atomspace/ingest/stray.py pipeline/tests/test_stray.py
git commit -m "Read Stray Scanner recordings"
```

---

### Task 2: Depth unprojection, colours and model-resolution resampling

**Files:** Create `pipeline/atomspace/reconstruct/lidar.py`, `pipeline/atomspace/reconstruct/cloud.py`, `pipeline/tests/test_lidar.py`, `pipeline/tests/test_cloud.py`

**Interfaces:**
- Consumes: `read_depth_m`, `read_confidence` (Task 1).
- Produces:
  - `scale_intrinsics(K, from_size, to_size) -> (3,3)` — sizes are `(width, height)`
  - `unproject(depth_m, confidence, K_depth, cam_to_world, min_confidence=1, max_range_m=5.0) -> (M,3)`
  - `sample_colors(points, image, K_color, cam_to_world) -> (M,3) uint8 RGB`
  - `depth_for_model(depth_m, confidence, to_size, min_confidence=1, max_range_m=5.0) -> (H,W) float32` — sizes `(width, height)`; unmeasured pixels are **0.0**
  - `MAX_RANGE_M = 5.0`, `MIN_CONFIDENCE = 1`
  - `cloud.voxel_downsample(points, colors, voxel, max_points, seed=0) -> (points, colors)`

- [ ] **Step 1: Port `lidar.py` and `test_lidar.py`** from `fork/lidar-ingestion`, and port `voxel_downsample` out of that branch's `mast3r_sfm.py` into `cloud.py` with its test from `test_reconstruct.py`.

- [ ] **Step 2: Write the failing tests for the new function**

```python
def test_depth_for_model_matches_the_requested_size():
    out = depth_for_model(np.full((24, 32), 2.0, np.float32), np.full((24, 32), 2, np.uint8), (240, 180))
    assert out.shape == (180, 240) and out.dtype == np.float32

def test_depth_for_model_zeroes_what_was_not_measured():
    # confidence 0, beyond range, and an unmeasured 0 all come back as 0.0, never NaN.
    depth = np.array([[2.0, 2.0], [9.0, 0.0]], np.float32)
    confidence = np.array([[2, 0], [2, 2]], np.uint8)
    out = depth_for_model(depth, confidence, (2, 2))
    assert np.isfinite(out).all()
    assert (out > 0).sum() == 1

def test_resampling_never_invents_a_measurement():
    """Upsampling must not bleed a measured pixel into an unmeasured neighbour: the model
    reads depth > 0 as a measurement, so an interpolated edge becomes a surface that was
    never seen."""
    depth = np.zeros((4, 4), np.float32); depth[0, 0] = 2.0
    confidence = np.full((4, 4), 2, np.uint8)
    out = depth_for_model(depth, confidence, (16, 16))
    assert set(np.unique(out)) <= {0.0, 2.0}
    assert (out > 0).sum() == 16  # exactly the one source pixel's block, nothing smeared
```

- [ ] **Step 3: Run to verify they fail**

Run: `cd pipeline && python -m pytest tests/test_lidar.py -k depth_for_model -v` and `-k resampling`
Expected: FAIL, `ImportError: depth_for_model`

- [ ] **Step 4: Implement `depth_for_model` in `lidar.py`**

Apply the same validity filter `unproject` uses, zero everything else, then resize with `cv2.INTER_NEAREST` — the only interpolation that cannot produce a value the source did not contain.

- [ ] **Step 5: Run the file's tests**

Run: `cd pipeline && python -m pytest tests/test_lidar.py tests/test_cloud.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add pipeline/atomspace/reconstruct/lidar.py pipeline/atomspace/reconstruct/cloud.py pipeline/tests/test_lidar.py pipeline/tests/test_cloud.py
git commit -m "Unproject LiDAR depth and resample it for the model"
```

---

### Task 3: Synthetic fixture and the metric guard

**Files:** Create `pipeline/scripts/make_stray_fixture.py`, `test/strayroom/`, and add to `pipeline/tests/test_lidar.py`

**Interfaces:**
- Consumes: Task 1's reader, Task 2's `unproject`/`scale_intrinsics`.
- Produces: `test/strayroom/` — `raw/{odometry.csv,depth/,confidence/}` and `frames/`, a 4 x 3 x 2.6 m box room, 12 poses. No video, so nothing reaches Git LFS.

- [ ] **Step 1: Port the generator** from `fork/lidar-ingestion`, regenerate the fixture, and port the `test/README.md` and `THIRD_PARTY_NOTICES.md` notes saying it is ours and what it cannot prove.

- [ ] **Step 2: Write the failing test** in `test_lidar.py` — it depends only on Tasks 1 and 2, so the anti-goal guard exists before any MapAnything code does.

```python
def test_the_fixture_unprojects_to_a_box_room():
    """Recovering 4 x 3 x 2.6 m from millimetre depth at a seventh of the colour resolution
    is the whole arithmetic chain. Get the intrinsics rescale or the pose convention wrong
    and the box comes out the wrong size while still looking like a room."""
    # unproject every fixture frame with its odometry pose; assert sorted extent
    np.testing.assert_allclose(sorted(extent), [2.6, 3.0, 4.0], atol=0.05)
```

- [ ] **Step 3: Run to verify it fails** before the fixture is generated

Run: `cd pipeline && python -m pytest tests/test_lidar.py -k fixture -v`
Expected: FAIL or skip with the fixture absent; generate it, then it must PASS.

- [ ] **Step 4: Mutation-check the guard.** Temporarily break `scale_intrinsics` three ways — skip the rescale, drop the pixel-centre term, swap width and height — and confirm the test fails each time. Record the measured extents in the commit message. A guard that passes under all three is not a guard.

- [ ] **Step 5: Commit**

```bash
git add pipeline/scripts/make_stray_fixture.py test/strayroom test/README.md THIRD_PARTY_NOTICES.md pipeline/tests/test_lidar.py
git commit -m "Add a synthetic Stray Scanner fixture"
```

---

### Task 4: Strided native-rate frame extraction

**Files:** Modify `pipeline/atomspace/ingest/slice.py`, `pipeline/tests/test_ingest.py`, `env/environment.yml`

**Interfaces — Produces:** `extract_strided_frames(video, out_dir, stride, max_side) -> list[tuple[int, Path]]`, `(source_index, path)` with `source_index = ordinal * stride`. `extract_frames` keeps its signature and behaviour.

- [ ] **Step 1: Port the function and its three tests** from `fork/lidar-ingestion`, including the ffmpeg-version diagnosis and the `ffmpeg>=5` pin in `env/environment.yml`. Keep the `needs_ffprobe` split on the test module.

- [ ] **Step 2: Run them**

Run: `cd pipeline && python -m pytest tests/test_ingest.py -v`
Expected: PASS; tests skip individually if ffmpeg or ffprobe is absent.

- [ ] **Step 3: Commit**

```bash
git add pipeline/atomspace/ingest/slice.py pipeline/tests/test_ingest.py env/environment.yml
git commit -m "Extract frames on a stride of the native frame rate"
```

---

### Task 5: Ingest fast track

**Files:** Modify `pipeline/atomspace/ingest/{probe,route,__init__}.py`, `pipeline/tests/test_ingest.py`; create `pipeline/tests/test_route.py`

**Interfaces:**
- Consumes: `find_recording`, `read_odometry` (Task 1); `extract_strided_frames` (Task 4).
- Produces:
  - `probe_video(video, recording=None) -> VideoMeta`
  - `choose_track(meta) -> Track` — **`Track.FAST` only when `meta.has_ar_poses and meta.has_depth`**
  - `stride_for(fps, target_fps) -> int`, `reconcile_frames(pairs, odometry_rows, stride) -> pairs`
  - `ingest.run(video, ...)` accepts a recording directory; `ingest.json` gains `"source_indices"`

- [ ] **Step 1: Port the modules and both test files** from `fork/lidar-ingestion`, re-merged around upstream's reordering in `ingest.run` — upstream now extracts candidates *before* touching the previous ingest, and that ordering is kept.

- [ ] **Step 2: Change the track rule and write its test.** The fork routes on `has_ar_poses` alone and then raises mid-run when depth is missing; the spec requires both.

```python
def test_poses_without_depth_fall_back_to_the_vision_path():
    """Stray Scanner cannot produce poses without a LiDAR sensor, so this combination means
    something is missing — and a clean fallback beats failing partway through a run."""
    assert choose_track(_meta(has_ar_poses=True, has_depth=False)) is Track.FALLBACK
    assert choose_track(_meta(has_ar_poses=True, has_depth=True)) is Track.FAST
```

- [ ] **Step 3: Run to verify that one fails**, then change `choose_track`, then run the whole file.

Run: `cd pipeline && python -m pytest tests/test_route.py tests/test_ingest.py -v`
Expected: the new test FAILs first; afterwards all PASS, including the rotated-recording refusal (a real Display Matrix via `-display_rotation`), the frame-count mismatch, the sidecar copy and `source_indices` being multiples of the stride.

- [ ] **Step 4: Commit**

```bash
git add pipeline/atomspace/ingest pipeline/tests/test_ingest.py pipeline/tests/test_route.py
git commit -m "Route a Stray Scanner recording through the fast track"
```

---

### Task 6: Gravity-aligned floor

**Files:** Modify `pipeline/atomspace/navmesh/{floor,__init__}.py`, `pipeline/tests/test_floor.py`, `pipeline/tests/test_navmesh.py`

**Interfaces — Produces:** `floor_at_known_normal(points, normal) -> FloorPlane`, keeping `normal` exactly and solving only the offset. `navmesh.run` uses it when `recon/world_up.json` exists. `fit_floor` untouched.

- [ ] **Step 1: Port the function and its tests**, and the `navmesh.run` wiring, merged with upstream's `_move_pois` call.

- [ ] **Step 2: Re-check `MIN_BAND_SHARE` against the new tolerance.** Upstream raised `INLIER_DIST_M` from 0.02 to 0.05 because MapAnything's floor is centimetres thick, which widens every band and changes what counts as the densest one. Run the ported tests; if the sparse-floor case no longer finds the floor, retune `MIN_BAND_SHARE` and say so in the commit message.

- [ ] **Step 3: Run**

Run: `cd pipeline && python -m pytest tests/test_floor.py tests/test_navmesh.py -v`
Expected: PASS, including the test that a *recorded* up direction 3 degrees off the synthetic floor wins over a point fit — the one that proves `world_up.json` is actually read.

- [ ] **Step 4: Commit**

```bash
git add pipeline/atomspace/navmesh pipeline/tests/test_floor.py pipeline/tests/test_navmesh.py
git commit -m "Fit the floor to a known gravity normal"
```

---

### Task 7: Bundle adjustment with measured intrinsics

**Files:** Modify `pipeline/atomspace/reconstruct/mapanything_sfm.py`, `pipeline/tests/test_reconstruct.py`

**Interfaces — Produces:**
- `BAStats(shift_median_m: float, shift_max_m: float, frame_scale: float, views_held: int, views_total: int)`
- `camera_seed(intrinsics: np.ndarray | None, f0: float, frame_size: tuple[int, int]) -> CameraSeed` — a plain dataclass `CameraSeed(camera_mode: str, camera_params: str, refine_focal_length: bool, refine_principal_point: bool)`; `camera_mode` is `"SINGLE"` when `intrinsics is None`, `"PER_IMAGE"` otherwise
- `bundle_adjust(frames_dir, names, c2w, K, frame_size, work_dir, fixed_intrinsics=None) -> (c2w, K, BAStats)`

- [ ] **Step 1: Write the failing tests.** `pycolmap` is absent here, so the decision is tested as data, not through COLMAP.

```python
def test_camera_seed_keeps_measured_intrinsics_fixed():
    """ARKit measures the principal point per frame. The vision path's shared camera would
    substitute the image centre and refine a focal we were handed, which bends geometry at
    the frame edges exactly where the sensor is weakest."""
    K = np.array([[1500.0, 0, 940.0], [0, 1500.0, 700.0], [0, 0, 1]])
    seed = camera_seed(np.repeat(K[None], 3, axis=0), f0=1500.0, frame_size=(1920, 1440))
    assert seed.camera_mode == "PER_IMAGE"
    assert not seed.refine_focal_length and not seed.refine_principal_point
    assert "940" in seed.camera_params and "700" in seed.camera_params

def test_camera_seed_is_unchanged_for_the_vision_path():
    seed = camera_seed(None, f0=1500.0, frame_size=(1920, 1440))
    assert seed.camera_mode == "SINGLE"
    assert seed.refine_focal_length and not seed.refine_principal_point
    assert seed.camera_params == "1500.0,1500.0,960.0,720.0"

def test_ba_stats_round_trip():
    stats = BAStats(0.01, 0.04, 1.002, 98, 101)
    assert json.loads(json.dumps(asdict(stats)))["frame_scale"] == 1.002
```

- [ ] **Step 2: Run to verify they fail**

Run: `cd pipeline && python -m pytest tests/test_reconstruct.py -k "camera_seed or ba_stats" -v`
Expected: FAIL, `ImportError`

- [ ] **Step 3: Implement**

Extract the existing camera construction into `camera_seed`, add the `fixed_intrinsics` branch, and return `BAStats` carrying the median and max camera shift and the frame scale `s` that `bundle_adjust` already computes and currently only prints. Update `mapanything_sfm.reconstruct`'s call site for the new three-value return; it passes `fixed_intrinsics=None`, so the vision path's behaviour is unchanged.

- [ ] **Step 4: Run the whole suite** — this touches shared code.

Run: `cd pipeline && python -m pytest -q`
Expected: PASS, no regressions.

- [ ] **Step 5: Commit**

```bash
git add pipeline/atomspace/reconstruct/mapanything_sfm.py pipeline/tests/test_reconstruct.py
git commit -m "Hold measured intrinsics fixed in bundle adjustment"
```

---

### Task 8: MapAnything view construction

**Files:** Modify `pipeline/atomspace/reconstruct/sensor_track.py`; create `pipeline/tests/test_sensor_track.py`

**Interfaces:**
- Consumes: `Odometry` (Task 1), `scale_intrinsics`, `depth_for_model` (Task 2).
- Produces: `build_views(image_views: list[dict], odometry_rows, capture_size) -> list[dict]` — takes the views `mapanything.utils.image.load_images` produced (so the image half is identical to the vision path's) and adds the sensor keys to each.

- [ ] **Step 1: Write the failing tests.** `load_images` is unavailable here, so the tests pass stand-in view dicts carrying an `img` tensor-shaped array and `data_norm_type`.

```python
def test_views_carry_only_keys_mapanything_accepts():
    views = build_views(image_views, rows, capture_size=(1920, 1440))
    allowed = {"img", "data_norm_type", "depth_z", "intrinsics", "camera_poses",
               "is_metric_scale", "true_shape", "idx", "instance"}
    assert all(set(v) <= allowed for v in views)
    assert all("ray_directions" not in v for v in views)  # conflicts with intrinsics

def test_the_first_view_carries_a_pose():
    # MapAnything refuses the set otherwise: view 0 is the reference frame.
    assert "camera_poses" in build_views(image_views, rows, (1920, 1440))[0]

def test_depth_and_intrinsics_match_the_image_resolution():
    """preprocess_input_views_for_inference reads img.shape[-2:] and rescales nothing, so a
    mismatch here is silently wrong geometry rather than an error."""
    for view in build_views(image_views, rows, (1920, 1440)):
        h, w = view["img"].shape[-2:]
        assert view["depth_z"].shape == (h, w)

def test_intrinsics_are_rescaled_from_capture_to_model_pixels():
    # odometry quotes 1920x1440 pixels; the model view is smaller, so fx scales by w/1920.
    ...

def test_unmeasured_depth_reaches_the_model_as_zero():
    views = build_views(image_views_with_gaps, rows, (1920, 1440))
    assert np.isfinite(views[0]["depth_z"]).all()
    assert (views[0]["depth_z"] == 0).any()

def test_is_metric_scale_is_set():
    assert bool(np.all(build_views(image_views, rows, (1920, 1440))[0]["is_metric_scale"]))
```

- [ ] **Step 2: Run to verify they fail**

Run: `cd pipeline && python -m pytest tests/test_sensor_track.py -v`
Expected: FAIL, `ImportError: build_views`

- [ ] **Step 3: Implement `build_views`**

For each view, read `(h, w)` from `img.shape[-2:]`, rescale that frame's odometry intrinsics from `capture_size` to `(w, h)` with `scale_intrinsics`, build `depth_z` with `depth_for_model` at `(w, h)`, attach the ARKit pose, and set `is_metric_scale`.

- [ ] **Step 4: Run** — Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add pipeline/atomspace/reconstruct/sensor_track.py pipeline/tests/test_sensor_track.py
git commit -m "Build MapAnything views from a sensor capture"
```

---

### Task 9: Sensor track orchestration and quality gates

**Files:** Modify `pipeline/atomspace/reconstruct/{sensor_track,__init__,scale,export}.py`, `pipeline/tests/{test_sensor_track,test_reconstruct}.py`

**Interfaces:**
- Consumes: everything above; `BAStats` (Task 7); `voxel_downsample` (Task 2).
- Produces:
  - `reconstruct(raw_dir, frames, source_indices, capture_size, vision=None) -> (Reconstruction, report)` — `vision` is a callable taking the built views and returning `(Reconstruction, BAStats)`, injected so this is testable without a GPU; `None` means LiDAR only.
  - `WORLD_UP`, `MAX_CAMERA_SHIFT_M = 0.10`, `MAX_FRAME_SCALE_ERROR = 0.05`, `AGREEMENT_LIMIT_M = 0.25`, `cloud_agreement(lidar, other) -> float`
  - `write_world_up(path, up=WORLD_UP)`
  - `metric_factor` consults `logs/sensor_track.json`; `write_reconstruction` clears `recon/world_up.json`.

- [ ] **Step 1: Write the failing tests**

```python
def test_lidar_only_run_is_metric(scene):
    recon, report = reconstruct(raw, frames, idx, capture_size, vision=None)
    assert report["scale_source"] == "sensor" and len(recon.points) > 0

def test_a_large_camera_shift_withholds_metric_scale(scene):
    # BA moved the cameras 0.4 m from the poses it was given: either ARKit drifted badly or
    # BA went wrong, and both are worth refusing over.
    _, report = reconstruct(..., vision=_vision(shift_median_m=0.4))
    assert report["scale_source"] == "unscaled" and "moved" in report["warning"]

def test_a_frame_scale_far_from_one_withholds_metric_scale(scene):
    """The remap divides this out, so without the gate a mis-sized room ships stamped
    metric. A near-uniform scale error barely shows as camera shift."""
    _, report = reconstruct(..., vision=_vision(frame_scale=1.20))
    assert report["scale_source"] == "unscaled" and "size" in report["warning"]

def test_cloud_agreement_warns_without_withholding_scale(scene):
    _, report = reconstruct(..., vision=_vision(points_offset_m=1.5))
    assert report["cloud_agreement_m"] > AGREEMENT_LIMIT_M
    assert report["scale_source"] == "sensor" and report["warning"]

def test_one_out_of_range_keyframe_does_not_abort(scene):
    _, report = reconstruct(...)  # one depth map set beyond 5 m
    assert report["frames_without_depth"] == 1

def test_every_keyframe_out_of_range_is_refused(scene):
    with pytest.raises(RuntimeError, match="in range"): ...

def test_metric_factor_withholds_scale_when_the_report_says_unscaled(tmp_path): ...
def test_write_reconstruction_clears_world_up(tmp_path): ...
```

- [ ] **Step 2: Run to verify they fail**

Run: `cd pipeline && python -m pytest tests/test_sensor_track.py -v`
Expected: FAIL

- [ ] **Step 3: Implement**

`reconstruct` reads the odometry and selects rows by `source_indices`, keyed on the `frame` column so a dropped pose fails by name rather than shifting every pose after it. Order matters: the depth is used twice. `build_views` needs it *before* inference, while the measured cloud is unprojected *after* `vision` returns, using **the poses BA produced** — those are the ones exported, the ones the splat trains from and the ones the navmesh treats as walked, so the measured points must agree with them. Frames with nothing in range are skipped and counted; only all of them failing raises. With `vision`, it merges that cloud, voxel-downsamples at an absolute metric size, computes `cloud_agreement`, and fills a report carrying `frames_without_depth`, `lidar_points`, `vision_points`, `shift_median_m`, `shift_max_m`, `frame_scale`, `views_held`, `cloud_agreement_m`, `scale_source`, `world_up`, `warning`. Either gate tripping sets `scale_source` to `"unscaled"`; cloud agreement only warns.

Then wire `reconstruct/__init__.py`: build views, call MapAnything with `fixed_intrinsics`, write the report to `logs/sensor_track.json` and `recon/world_up.json` **after** `write_reconstruction` (which clears derived files), and port the `scale.py` gate without the dead no-report fallback.

- [ ] **Step 4: Run the whole suite**

Run: `cd pipeline && python -m pytest -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add pipeline/atomspace/reconstruct pipeline/tests
git commit -m "Reconstruct a sensor capture with MapAnything"
```

---

### Task 10: Documentation

**Files:** Modify `docs/architecture.md`, `docs/file_structure.md`, `README.md`

- [ ] **Step 1: Update the docs.** Move the sensor track to "Built today" in the scope table; add the fast track to the pipeline diagram including both gates; add the new modules to the file structure; add a README section on capturing with Stray Scanner and running `atomspace run <scene> <recording-folder>`, stating that ingest and reconstruct must run on the same machine because `scenes/*/raw/` is gitignored, and that reconstruct needs a 12 GB GPU. Record in `docs/architecture.md`'s decision table why `cam2w` seeding was impossible under MASt3R and is native here, and that distortion is deliberately ignored.

- [ ] **Step 2: Verify**

Run: `cd pipeline && python -m pytest -q && cd ../viewer && npx tsc --noEmit && npx vitest run`
Expected: all green.

- [ ] **Step 3: Commit**

```bash
git add docs README.md
git commit -m "Document the sensor capture track"
```

---

## After this plan

Three thresholds ship as marked defaults and need a real reconstruction to calibrate: `MAX_CAMERA_SHIFT_M`, `MAX_FRAME_SCALE_ERROR`, `AGREEMENT_LIMIT_M`. So does the keyframe budget, measured images-only. The first GPU session does all four, alongside the first real capture — reconstructed both ways, sensor and plain video, and compared.
