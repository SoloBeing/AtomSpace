# LiDAR ingestion path — design (MapAnything)

Date: 2026-11-28
Status: approved for planning
Supersedes: `2026-11-27-lidar-ingestion-design.md`, which was written against MASt3R and is
obsolete. That design's shape was forced by a MASt3R limitation that no longer applies; its
constraints, anti-goals and testing approach still hold and are carried forward here.

## What changed, and why it matters

The pipeline now reconstructs with **MapAnything** (`facebook/map-anything-apache`,
Apache-2.0) followed by **COLMAP bundle adjustment**, instead of MASt3R (CC BY-NC-SA).

The previous design was built around a wall: MASt3R's optimiser refuses known camera poses —
`init['cam2w']` reaches `assert False, 'inverse kinematic chain not yet implemented'` — and
its depth seed wanted a per-anchor vector a caller could not construct. So ARKit's poses had
to be adopted *after the fact*, by fitting a similarity transform between two independently
solved camera trajectories.

MapAnything removes the wall. It accepts, per view, any combination of:

| Key | Shape | Note |
|---|---|---|
| `img` | (H, W, 3) | |
| `intrinsics` | (3, 3) | pinhole; cannot be combined with `ray_directions` |
| `depth_z` | (H, W) | Z-depth in the camera frame; requires `intrinsics` |
| `camera_poses` | (4, 4) | **OpenCV cam2world** |
| `is_metric_scale` | (1,) | |

Two constraints: if any view carries `camera_poses` the first view must too, and `depth_z`
requires `intrinsics`. `img` and `data_norm_type` are required on every view, and no key
outside the allowed set may be present. Inputs are selected at inference with the `ignore_*` family
(`ignore_calibration_inputs`, `ignore_depth_inputs`, `ignore_pose_inputs`, …), all defaulting
to False, so provided inputs are used by default.

Everything a LiDAR capture knows is therefore an input rather than something to be
reconciled afterwards: **ARKit's metric poses, ARKit's measured intrinsics, and the sensor's
measured depth**. MapAnything's own paper reports accuracy improving when these auxiliary
inputs are supplied. The model is then completing the parts of the room the sensor could not
reach, rather than solving the whole room from scratch and being corrected.

The pose convention is a free confirmation of an earlier decision: `ingest/stray.py` already
converts ARKit to OpenCV cam2world, which is exactly what MapAnything expects.

## Intent

Unchanged. Ordinary phone video stays the headline capability. This adds a second, optional
capture pathway for an iPhone with LiDAR, recorded with Stray Scanner, because it
reconstructs **better** — and because it removes the manual metric-scale step, which is the
pipeline's weakest link.

That step is not hypothetical overhead: all three scenes on the live deployment carry
`"scale": {"source": "user"}` with factors of 1.154, 1.236 and 1.320. Those are hand-measured
corrections of 15% to 32%, and each is a number someone had to produce by clicking two points
and measuring a real distance. A sensor capture arrives metric.

**Priorities, in order: quality first, efficiency second.** Neither is traded against
correctness.

## Goals

1. MapAnything receives ARKit's poses, ARKit's intrinsics and the LiDAR depth as inputs, with
   `is_metric_scale` set, so its reconstruction is conditioned on measured truth.
2. Dense points are the union of the confidence-filtered LiDAR unprojection and MapAnything's
   output — measured geometry where the sensor reached, completed geometry beyond it.
3. The scene is metric with no human scale step: `scale.source` is `sensor`, factor 1.0.
4. The floor plane's normal comes from ARKit's gravity rather than from a point fit.
5. The run measures and reports both how far bundle adjustment moved the cameras from the
   poses it was given **and** the frame scale its remap divided out, as quality signals and
   an automatic alarm.
6. The plain-video path keeps working, bit-for-bit unchanged, as the default.

## Non-goals

- Android / ARCore.
- A LiDAR-only track that skips MapAnything. The sensor reaches about 5 m; far walls and high
  ceilings need the model.
- Importing finished meshes or splats from Polycam, Scaniverse or similar.
- AR navigation, VPS, multi-floor navmeshes, stairs.
- Changing how the vision-only path reconstructs, scales, or bundles.
- Making the LiDAR pathway the default, or presenting it as the primary way to capture.
- Re-running the three deployed scenes through it.

## Anti-goals

Carried forward from the MASt3R design; all still apply.

- **A plausible but metrically wrong point cloud.** Depth is 256x192 while the colour frame is
  1920x1440, and `odometry.csv` quotes intrinsics in capture pixels. Rescaling wrongly gives a
  cloud that still looks like a room and is simply the wrong size, which then silently poisons
  the navmesh. This is the highest-risk defect and most of the test plan exists to catch it.
- **A pathway that is only better on paper.** If the result is not visibly better than vision
  alone, it has no reason to exist.
- **Breaking the plain-video path.** It is the product; this is an accessory.
- **A path that only works on the one phone we tested on.**
- **Any new manual step.** The pathway removes one; it must not add another.

## Constraints

**Capture.** Stray Scanner 1.4 (free, iOS 18.6+, LiDAR device required). Layout:
`rgb.mp4` (HEVC), `odometry.csv`, `imu.csv`, `depth/`, `confidence/`, optional `distortion/`.
`odometry.csv` header, verbatim:

```
timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy, distortion_center_x, distortion_center_y
```

Timestamps in seconds, positions in metres, intrinsics in **colour-frame pixels**.

**Sensor.** Range about 5 m. Depth: 16-bit PNG, 256x192, millimetres. Confidence: 0/1/2, 0
unreliable. Colour: 1920x1440.

**MapAnything.** Inputs as tabulated above. `preprocess_inputs(views)` then `model.infer(...)`.
Needs **at least 12 GB of VRAM** (`MIN_VRAM_GIB = 11.5`); below that `reconstruct` directs the
user to Kaggle or Colab. The sensor track inherits this — LiDAR does not make the GPU stage
cheaper, because the model still runs.

**Bundle adjustment.** `mapanything_sfm.bundle_adjust` triangulates with poses held fixed,
then refines poses and one shared focal over three rounds (16/8/4 px), and maps BA's frame
back onto the input frame with a similarity fit over the views BA held. Views with fewer than
`MIN_OBSERVATIONS` (30) triangulated points keep their input pose untouched.

**Repository.** `.gitignore` excludes `scenes/*/raw/`, so sidecars do not travel between
machines: ingest and reconstruct run on one box.

**Upstream reality.** `reconstruct.run(paths)` no longer takes a `Profile`.
`NavmeshConfig.agent_radius_m` is now 0.15 and `min_blocked_points` 4.
`floor.INLIER_DIST_M` is now 0.05, because MapAnything's floor is a few centimetres thick.
`navmesh.run` now also moves POIs when the world frame changes, and `write_reconstruction`
sets POIs aside as `pois.old.json`. The ARKitScenes converter has been deleted.

## Approach

```
Stray Scanner folder
        │
        ▼
[1] INGEST (fast track)                                     unchanged from the MASt3R design
    probe sees odometry.csv AND depth/ → Track.FAST (either alone → vision path)
    copy video AND sidecars into scenes/<name>/raw/
    slice rgb.mp4 by frame index, filters on a 6 fps-equivalent stride
    each keyframe carries its source_index
        │
        ▼
[2] RECONSTRUCT (sensor track)                                              NEW SHAPE
    read odometry.csv → ARKit cam_to_world (OpenCV) + per-frame intrinsics
    per keyframe, build a MapAnything view:
        img          the keyframe
        intrinsics   odometry's, rescaled from capture pixels to keyframe pixels
        depth_z      the LiDAR map, confidence-filtered, resampled to the keyframe
        camera_poses ARKit's, already OpenCV cam2world
        is_metric_scale True
    model.infer(...) → a reconstruction already in ARKit's metric frame
    bundle adjustment as the vision path does it
    measure how far BA moved each camera from the pose it was given
    unproject the LiDAR depth with the FINAL poses and union it with MapAnything's cloud
        │
        ▼
    Reconstruction(cam_to_world = BA's, points = LiDAR ∪ MapAnything)
    logs/sensor_track.json, recon/world_up.json
        │
        ▼
[3..] splat → navmesh → bundle, with scale.source = "sensor"
```

### Decisions taken

**The fast track requires poses *and* depth.** A capture with ARKit poses but no depth is a
valid MapAnything view set and would still arrive metric, but Stray Scanner refuses to run
without a LiDAR sensor, so that combination cannot occur with the chosen app. Routing on both
keeps an untestable code path out of the build and, more importantly, means a capture missing
either one falls back to the vision path cleanly instead of failing partway through a run.
When ARCore arrives this is the decision to revisit.

**Everything known is given to the model.** Poses, intrinsics, depth and `is_metric_scale`.
This is the entire point of the rewrite; withholding any of them would be choosing a worse
reconstruction on purpose.

**Bundle adjustment still runs, and is still allowed to refine the poses.** ARKit's poses are
metric and gravity-aligned but drift over a long walk, and BA exists in this pipeline
precisely because a feed-forward model's poses are not sharp enough — the splat streaks
without it. The output poses are therefore BA's, not raw ARKit's.

This is a deliberate reversal of the previous design's "output poses are ARKit's", and the
reason is that the premise changed: ARKit's poses are now an *input to* the reconstruction
rather than a correction applied after it, so there is nothing to protect them from. BA's own
safeguards still apply — a view it cannot hold keeps the pose it was given.

**How far BA moved the cameras is the quality signal**, replacing the previous design's
trajectory residual. It is the honest number here: the input poses are measured truth, so
large movement means either ARKit drifted badly or BA went wrong, and both are worth refusing
over. `bundle_adjust` already computes and prints a median and max camera shift; the sensor
track records them and gates on them.

**A tripped gate withholds metric scale**, exactly as before: the scene is left `unscaled`
rather than have a navmesh carved from geometry the pipeline has just measured as suspect,
and the manual scale tool can still rescue it.

**The LiDAR cloud is still unprojected and merged.** MapAnything's output is a prediction even
where depth was supplied, and the measured points are better than the predicted ones wherever
they exist. Merging also yields the cloud-agreement check below. Voxel downsampling at an
absolute metric size handles the overlap.

**Bundle adjustment keeps ARKit's measured intrinsics on this track.** `bundle_adjust` as the
vision path calls it seeds COLMAP with one shared `PINHOLE` camera at `camera_params =
f0, f0, W/2, H/2`, refines the focal and returns a single `K` for every view. On a capture
whose intrinsics were *measured per frame*, that would discard ARKit's `cx, cy` in favour of
the image centre, refine against that wrong principal point without ever correcting it,
collapse per-frame intrinsics into one, and re-solve a focal length we were handed. An
off-centre principal point silently replaced by the image centre is precisely the top
anti-goal's failure mode, and it would bend worst at the frame edges where the sensor's reach
is already weakest.

So the sensor track calls bundle adjustment with per-image cameras seeded from `odometry.csv`
and both focal and principal point held fixed; only the poses are refined. This is an
*additional* mode on `bundle_adjust`, selected by the sensor track alone, so the vision path's
call is untouched.

**The gate covers the frame scale as well as the camera shift.** `bundle_adjust` ends by
fitting a similarity from BA's frame back onto the input frame, and reports its scale `s`. On
the vision path `s` is meaningless, because the input frame has no scale to be wrong about.
On this track the input poses are metric, so `s` is the only number in the pipeline that can
see BA's triangulated geometry disagreeing with ARKit about how large the room is — and the
remap then divides it out, so the exported scene is stamped metric either way. A near-uniform
scale error about the centroid of a tight walk can show only a small median camera shift, so
the shift does not subsume it. Both numbers are recorded and both can trip the gate.

`bundle_adjust` currently only prints its shift statistics and `s`; it must return them.

**The cloud-agreement check is kept.** Median nearest-neighbour distance from the LiDAR cloud
to MapAnything's. Pose-related errors do not move a camera centre, so a check built only on
cameras cannot see a transposed convention or a mis-scaled unprojection; comparing the two
clouds can. Warns rather than gates, because the threshold is a guess until a real capture
calibrates it.

**`scale.metric_factor` requires the sensor track's report.** The ARKitScenes converter was
the only thing that wrote a fast-track scene without running this stage, and it has been
deleted, so the "no report" fallback has no caller and should go.

**Gravity fixes the floor's normal**, via `floor_at_known_normal` and `recon/world_up.json`,
unchanged from the previous design — but its band width now follows the upstream
`INLIER_DIST_M` of 0.05, so `MIN_BAND_SHARE` needs re-checking against that.

**Unmeasured depth is passed as zero, and the model is built for it.** Read from
`mapanything/models/mapanything/model.py`, three things settle this. The model defines
validity as `valid_pixel_mask = depth_for_curr_view_input > 0`. Its training-time
sparsification simulates sparse sensors by *setting valid pixels to zero*, so it has been
trained on depth maps full of zeros meaning "not measured". And it normalises with
`normalize_depth_using_non_zero_pixels`, which ignores them.

Zero is therefore the supported sentinel, and there is no input mask key to use instead —
`ALLOWED_VIEW_KEYS` is `img, data_norm_type, depth_z, ray_directions, intrinsics,
camera_poses, is_metric_scale, true_shape, idx, instance`, and `non_ambiguous_mask` is an
*output*, not an input. NaN must never be passed: `preprocess_input_views_for_inference`
converts `depth_z` to `depth_along_ray` through `torch.norm`, which would propagate it.

This suits the sensor exactly. `read_depth_m` already yields 0 where ARKit measured nothing,
confidence-0 and beyond-range pixels are zeroed by the same filter the unprojection uses, and
sparse depth with holes is the regime the model was trained for rather than a degraded case.

**Nothing is rescaled for us; every input is pre-matched to the image.**
`preprocess_input_views_for_inference` performs no resizing whatsoever. It reads
`height, width = view["img"].shape[-2:]` and builds ray directions from `intrinsics` at that
size, then converts `depth_z` against those rays. So `img`, `intrinsics` and `depth_z` must
already agree on resolution before the call, and `scale_intrinsics` is applied by us, on the
way in. `img` is a normalised tensor, and `data_norm_type` is required alongside it — both as
`mapanything.utils.image.load_images` produces them, which is the sensor track's starting
point for the image half of each view.

**Lens distortion is ignored, deliberately.** `odometry.csv` carries
`distortion_center_x/y` and a recording may hold a `distortion/` folder, and none of it is
used: MapAnything's `intrinsics` is strict pinhole, COLMAP is seeded `PINHOLE`, and ARKit's
reported intrinsics describe the image as delivered. An unmodelled distortion therefore bends
the unprojection toward the frame edges. This carries forward the vision path's existing
assumption rather than introducing a new one, so it is a known limitation and not a
regression — but if a real capture shows edges bending, this is the first thing to revisit.

**The LiDAR cloud is unprojected with the final poses**, the ones BA produced and the ones
exported, so the measured points stay consistent with the cameras the splat is trained from
and the navmesh treats as walked. Both clouds then sit in the same frame, so cloud agreement
still measures what it exists to measure, with a small BA-movement component inside it.

**The keyframe budget is inherited unchanged.** `Profile.max_keyframes` and `MIN_VRAM_GIB`
were measured images-only, and per-view depth, intrinsics and poses add cost the table does
not account for. Rather than guess a second column, the first GPU run measures it; if a T4
can no longer hold 101 views with the extra inputs, the table grows then.

**`voxel_downsample` has to be ported.** It lived in the deleted `mast3r_sfm.py`;
`mapanything_sfm.py` thins by random subsample instead. The merged metric cloud wants voxel
thinning at an absolute size, so the function moves somewhere shared.

### Left to the builder

- How to resample 256x192 depth up to the model's input resolution without inventing
  measurements at the edges of valid regions. Nearest-neighbour keeps zeros zero and invents
  nothing; anything smoother will bleed measured depth into unmeasured pixels.
- The camera-shift, frame-scale and cloud-agreement thresholds that trip the gate.
- Voxel size for the merged cloud, in metres.
- Whether `min_blocked_points` (4) suits a LiDAR-dense cloud; upstream flags it as tuned for a
  2M-point cloud.
- Whether to discard confidence-1 depth as well as confidence-0.

## Reuse from the previous branch

`lidar-ingestion` on the fork holds work that survives. Port rather than rewrite:

| Module | Action |
|---|---|
| `ingest/stray.py` | as-is — and its OpenCV output is now what MapAnything wants |
| `reconstruct/lidar.py` | as-is — unprojection, intrinsics rescale, point colours |
| `ingest/slice.py` `extract_strided_frames` | as-is |
| `ingest/route.py` `stride_for`, `reconcile_frames` | as-is |
| `ingest/probe.py` recording detection | as-is |
| `ingest/__init__.py` fast-track branch | re-merge around upstream's reordering |
| `navmesh/floor.py` `floor_at_known_normal` | port; re-check against `INLIER_DIST_M` 0.05 |
| `navmesh/__init__.py` gravity wiring | port; merge with `_move_pois` |
| `reconstruct/scale.py` report gate | port, minus the dead fallback |
| `reconstruct/export.py` `world_up.json` staleness | port; merge with the POI set-aside |
| `scripts/make_stray_fixture.py`, `test/strayroom/` | as-is |
| `reconstruct/sensor_track.py` | rewrite around the new approach |
| `mast3r_sfm.py` changes | drop with the file |

**`align.py` is dropped, not ported.** It was built to fit two independently solved
trajectories onto each other, which is the step MapAnything's pose input removes. The one use
left for it — checking that BA's output still sits on ARKit's frame — cannot fail:
`bundle_adjust` *constructs* its output by mapping BA's poses back through exactly such a fit,
and views it could not hold keep their input pose unchanged. A similarity fitted between that
output and ARKit's poses restates the camera-shift number and nothing else. Building a check
that cannot fail is worse than building none.

Its RANSAC fit would genuinely improve `bundle_adjust`'s own frame remap, which uses plain
least squares over the held views. That is a change to the vision path's behaviour, so it is
out of scope here and worth raising separately.

## Testing

Everything below runs without a GPU, alongside the existing CPU suite.

- `odometry.csv` parsing, including malformed and truncated rows.
- ARKit → OpenCV conversion, against hand-computed matrices.
- Depth unprojection against a synthetic plane, including the intrinsics rescale. This is the
  test that guards the top anti-goal; it must be mutation-checked, not merely written.
- Confidence filtering, and the resampling of depth to the model's resolution: unmeasured
  pixels arrive as zero, never NaN, and resampling never turns a zero into a measurement.
- View construction: every view carries exactly the keys MapAnything accepts, the first view
  carries `camera_poses` (its stated constraint), and `depth_z` is never present without
  `intrinsics`.
- Keyframe index mapping survives blur and motion filtering at native rate with a stride.
- The frame/odometry reconciliation guard.
- The quality gate: a large camera shift withholds metric scale, and so does a frame scale
  far from 1.
- Bundle adjustment is called with ARKit's per-frame intrinsics held fixed on this track,
  and the vision path's call is unchanged.

`test/strayroom/` carries over unchanged.

**What still needs a GPU.** The two input-semantics questions this design originally deferred
to a GPU session are answered above, from MapAnything's own source, so the build does not wait
on hardware. What remains for the GPU are the three gate thresholds — camera shift, frame
scale, cloud agreement — which are guesses until a real reconstruction calibrates them, and
the keyframe budget, which was measured images-only. Those ship as marked defaults and are
tuned in the same session as the first real capture.

**A real capture is required before this is called done.** The synthetic fixture is consistent
by construction and cannot confirm the pose convention, the index correspondence, or that the
result beats vision alone. Integration is a full `atomspace run` over a real Stray Scanner
recording, compared side by side against the same room captured as plain video.
