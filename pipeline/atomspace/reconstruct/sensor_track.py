"""The sensor (fast) track: ARKit poses and LiDAR depth from a Stray Scanner recording.

MapAnything accepts known geometry as input — `camera_poses`, `intrinsics` and `depth_z`, in
OpenCV cam2world — so everything the capture already knows is handed to the model rather than
reconciled with its output afterwards. It then completes what the sensor could not reach,
which past about 5 m is most of a large room.

ARKit's poses are metric and gravity-aligned, so a scene built this way needs no scale
reference at all.
"""

import json
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..ingest.stray import find_sidecars, read_confidence, read_depth_m, read_odometry
from .cloud import voxel_downsample
from .export import Reconstruction
from .lidar import MAX_RANGE_M, depth_to_model_view, sample_colors, scale_intrinsics, unproject
from .mapanything_sfm import to_model_pixels

# ARKit's world frame is gravity-aligned, so up is +Y by construction.
WORLD_UP = np.array([0.0, 1.0, 0.0])

# How far bundle adjustment may move a camera from the pose the device measured. Beyond this
# either ARKit drifted badly or BA went wrong, and neither result should be called metric.
MAX_CAMERA_SHIFT_M = 0.10
# BA fits a similarity from its own frame back onto the input frame and divides the scale out.
# On a metric input that scale is the only number that can see BA's triangulated geometry
# disagreeing about the size of the room, and a near-uniform error barely moves a camera.
MAX_FRAME_SCALE_ERROR = 0.05
# Median distance from a measured point to the nearest modelled one. Unlike the two above it
# is built from geometry rather than camera centres, so it can see a transposed pose
# convention or a mis-scaled unprojection. It warns rather than gates: the threshold is a
# guess until a real capture calibrates it, and refusing a good capture is the worse mistake.
AGREEMENT_LIMIT_M = 0.25
AGREEMENT_SAMPLE = 20_000
# The merged cloud is metric, so the voxel is an absolute size rather than a scene fraction.
VOXEL_M = 0.01
MAX_DENSE_POINTS = 3_000_000


def build_views(
    image_views: list[dict],
    cam_to_world: np.ndarray,
    intrinsics: np.ndarray,
    depths: list[tuple[np.ndarray, np.ndarray]],
    capture_size: tuple[int, int],
) -> list[dict]:
    """Adds the sensor's own measurements to the views `load_images` produced.

    `image_views` are those views untouched, so the image half of each is identical to what
    the vision path feeds the model. `depths` pairs each keyframe's depth map with its
    confidence map, straight off the recording. `capture_size` is the recording's
    (width, height), which is what `odometry.csv` quotes its intrinsics in.

    Everything is matched to the image's own resolution here, because
    `preprocess_input_views_for_inference` rescales nothing: it reads `img.shape[-2:]` and
    builds ray directions from `intrinsics` at that size, then converts `depth_z` against
    them. A mismatch is not an error there, only wrong geometry.
    """
    if not (len(image_views) == len(cam_to_world) == len(intrinsics) == len(depths)):
        raise ValueError(
            f"{len(image_views)} image views against {len(cam_to_world)} poses, "
            f"{len(intrinsics)} intrinsics and {len(depths)} depth maps"
        )

    views = []
    for view, pose, K, (depth, confidence) in zip(image_views, cam_to_world, intrinsics, depths):
        model_hw = tuple(view["img"].shape[-2:])
        # `img` arrives batched as (1, 3, H, W) and the model reads the batch size from it, so
        # everything beside it carries the same leading dimension.
        out = dict(view)
        out["intrinsics"] = to_model_pixels(K, capture_size, model_hw)[None]
        out["depth_z"] = depth_to_model_view(depth, confidence, capture_size, model_hw)[None]
        out["camera_poses"] = np.asarray(pose, dtype=np.float64)[None]
        out["is_metric_scale"] = np.array([True])
        views.append(out)
    return views


def reconstruct(
    raw_dir: Path,
    frames: list[Path],
    source_indices: list[int],
    capture_size: tuple[int, int],
    vision: Callable[..., tuple[Reconstruction, "BAStats"]] | None = None,
    image_views: list[dict] | None = None,
) -> tuple[Reconstruction, dict]:
    """Builds a metric reconstruction from the Stray Scanner recording in `raw_dir`.

    `source_indices` are the recording's own frame numbers for `frames`, which ingest keeps
    because blur and motion filtering discard most frames. `capture_size` is the recording's
    (width, height), the resolution `odometry.csv` quotes its intrinsics in. `vision` runs
    MapAnything and bundle adjustment on the built views; it is injected so this stage is
    testable without a GPU, and `None` leaves the scene with only what the sensor measured.
    `image_views` is the image half of each view; left out, it is loaded with MapAnything's
    own `load_images`, which is only importable where the model is installed.
    """
    recording = find_sidecars(raw_dir)
    if recording is None:
        raise RuntimeError(f"{raw_dir} holds no odometry.csv, so it is not a Stray Scanner recording.")
    if recording.depth is None or recording.confidence is None:
        raise RuntimeError(
            f"{raw_dir} has no depth/ or confidence/ folder, so there is no LiDAR geometry to "
            "ingest. Record with a LiDAR device, or use the plain-video track."
        )

    odometry = read_odometry(recording.odometry)
    rows = rows_for(odometry, source_indices)
    cam_to_world = odometry.cam_to_world[rows]
    intrinsics = odometry.intrinsics[rows]
    depths = read_depth_maps(recording, source_indices)

    report = {
        "track": "fast",
        "keyframes": len(frames),
        "frames_without_depth": 0,
        "lidar_points": 0,
        "vision_points": 0,
        "shift_median_m": None,
        "shift_max_m": None,
        "frame_scale": None,
        "views_held": None,
        "cloud_agreement_m": None,
        "scale_source": "sensor",
        "world_up": WORLD_UP.tolist(),
        "warning": None,
    }

    vision_points = vision_colors = None
    final_poses = cam_to_world
    if vision is not None:
        images = image_views if image_views is not None else load_image_views(frames)
        views = build_views(images, cam_to_world, intrinsics, depths, capture_size)
        keyframe_size = _keyframe_size(frames[0])
        modelled, stats = vision(
            views, cam_to_world,
            np.stack([scale_intrinsics(K, capture_size, keyframe_size) for K in intrinsics]),
        )
        final_poses = modelled.cam_to_world
        vision_points, vision_colors = modelled.points, modelled.colors
        report["vision_points"] = len(modelled.points)
        report["shift_median_m"] = round(float(stats.shift_median_m), 6)
        report["shift_max_m"] = round(float(stats.shift_max_m), 6)
        report["frame_scale"] = round(float(stats.frame_scale), 6)
        report["views_held"] = int(stats.views_held)

    # The measured cloud is unprojected with the poses that are actually exported, so it stays
    # consistent with the cameras the splat trains from and the navmesh treats as walked.
    points, colors, skipped = lidar_cloud(
        recording, frames, source_indices, final_poses, intrinsics, capture_size, depths
    )
    _refuse_inverted_poses(points, final_poses)
    report["frames_without_depth"] = skipped
    report["lidar_points"] = len(points)

    if vision_points is not None:
        report["cloud_agreement_m"] = round(cloud_agreement(points, vision_points), 6)
        report["warning"] = quality_warning(report)
        if _is_unreliable(report):
            report["scale_source"] = "unscaled"
        points = np.concatenate([points, vision_points])
        colors = np.concatenate([colors, vision_colors])

    points, colors = voxel_downsample(
        points.astype(np.float32), colors.astype(np.uint8), VOXEL_M, MAX_DENSE_POINTS
    )
    # Reconstruction.intrinsics is consumed in keyframe pixels (export.py reads each frame's
    # own size beside them); odometry.csv quotes the capture, which ingest may have shrunk.
    keyframe_size = _keyframe_size(frames[0])
    recon = Reconstruction(
        image_names=[f.name for f in frames],
        intrinsics=np.stack([scale_intrinsics(K, capture_size, keyframe_size) for K in intrinsics]),
        cam_to_world=final_poses,
        points=points,
        colors=colors,
    )
    return recon, report


def load_image_views(frames: list[Path]) -> list[dict]:
    """The image half of each view, as `mapanything.utils.image.load_images` builds it."""
    from mapanything.utils.image import load_images  # GPU machine only

    return load_images([str(f) for f in frames])


def _keyframe_size(frame: Path) -> tuple[int, int]:
    from PIL import Image, ImageOps

    return ImageOps.exif_transpose(Image.open(frame)).size


# A phone is carried somewhere between a low crouch and a raised arm above the floor it is
# measuring. Well outside that, the poses and the depth disagree about which way is up.
MIN_CAMERA_HEIGHT_M = 0.3
MAX_CAMERA_HEIGHT_M = 2.8


def _refuse_inverted_poses(points: np.ndarray, cam_to_world: np.ndarray) -> None:
    """Catches a transposed pose convention, which no synthetic fixture can.

    If `odometry.csv`'s quaternion were world-to-camera rather than camera-to-world, every
    measured point would be placed through the inverse rotation and the cameras would end up
    inside or below the geometry they recorded. Gravity is +Y here, so the check is simply
    that the phone was above the floor it saw.
    """
    floor = float(np.percentile(points[:, 1], 1))
    heights = cam_to_world[:, 1, 3] - floor
    median = float(np.median(heights))
    if not MIN_CAMERA_HEIGHT_M <= median <= MAX_CAMERA_HEIGHT_M:
        raise RuntimeError(
            f"The cameras sit a median {median:.2f} m above the lowest measured points, which "
            f"is outside the {MIN_CAMERA_HEIGHT_M}-{MAX_CAMERA_HEIGHT_M} m a hand-held phone "
            "can be. The poses and the depth disagree about which way is up, so the pose "
            "convention in odometry.csv is most likely not the camera-to-world this reader "
            "assumes."
        )


def _is_unreliable(report: dict) -> bool:
    """Whether the two reconstructions agree closely enough to call the result metric."""
    return (
        report["shift_median_m"] > MAX_CAMERA_SHIFT_M
        or abs(report["frame_scale"] - 1.0) > MAX_FRAME_SCALE_ERROR
    )


def quality_warning(report: dict) -> str | None:
    if report["shift_median_m"] > MAX_CAMERA_SHIFT_M:
        return (
            f"Bundle adjustment moved the cameras a median {report['shift_median_m']:.3f} m "
            f"from the poses the device measured (limit {MAX_CAMERA_SHIFT_M} m). Either the "
            "capture drifted or the refinement went wrong, so the scene is not being called "
            "metric. Set a scale reference by hand, or recapture."
        )
    if abs(report["frame_scale"] - 1.0) > MAX_FRAME_SCALE_ERROR:
        return (
            f"Bundle adjustment disagreed with the sensor about the size of the room by "
            f"{abs(report['frame_scale'] - 1.0) * 100:.1f}% (frame scale "
            f"{report['frame_scale']:.3f}). That disagreement is divided out of the result, so "
            "the scene would otherwise be stamped metric while being the wrong size. Treating "
            "it as unscaled."
        )
    if report["cloud_agreement_m"] is not None and report["cloud_agreement_m"] > AGREEMENT_LIMIT_M:
        return (
            f"The measured and modelled clouds sit {report['cloud_agreement_m']:.3f} m apart "
            f"where both should see the same surfaces (expected under {AGREEMENT_LIMIT_M} m). "
            "The camera paths agree, so this points at the depth unprojection or the pose "
            "convention rather than at drift. The scene is still marked metric; look at it in "
            "the viewer before trusting it."
        )
    return None


def cloud_agreement(measured: np.ndarray, modelled: np.ndarray, seed: int = 0) -> float:
    """Median distance from a sample of measured points to the nearest modelled one.

    The camera-shift and frame-scale numbers are built from camera centres, which neither a
    transposed pose convention nor a mis-scaled depth unprojection disturbs. This compares the
    geometry those produce, so it can see both.
    """
    if not len(measured) or not len(modelled):
        return float("nan")
    rng = np.random.default_rng(seed)
    sample = measured[rng.choice(len(measured), min(AGREEMENT_SAMPLE, len(measured)), replace=False)]
    distances, _ = cKDTree(modelled).query(sample, k=1)
    return float(np.median(distances))


def rows_for(odometry, source_indices: list[int]) -> np.ndarray:
    """Positions in odometry.csv of the recording frames the keyframes came from.

    Keyed on the file's own `frame` column rather than on row position, so a pose dropped
    mid-recording fails by name instead of silently shifting every pose after it.
    """
    lookup = {int(frame): row for row, frame in enumerate(odometry.frames)}
    missing = [i for i in source_indices if i not in lookup]
    if missing:
        raise RuntimeError(
            f"odometry.csv has no row for frame(s) {missing[:5]}; the recording and the "
            "extracted frames disagree."
        )
    return np.array([lookup[i] for i in source_indices])


def read_depth_maps(recording, source_indices: list[int]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Each keyframe's depth and confidence map, named by its recording frame number."""
    out = []
    for index in source_indices:
        depth_path = recording.depth / f"{index:06d}.png"
        confidence_path = recording.confidence / f"{index:06d}.png"
        for path in (depth_path, confidence_path):
            if not path.is_file():
                raise RuntimeError(f"The recording is missing {path.parent.name}/{path.name}.")
        out.append((read_depth_m(depth_path), read_confidence(confidence_path)))
    return out


def lidar_cloud(recording, frames, source_indices, cam_to_world, intrinsics, capture_size, depths):
    """The measured points, coloured from the keyframe each was seen in."""
    points, colors, skipped = [], [], 0
    for frame, c2w, K_color, (depth, confidence) in zip(frames, cam_to_world, intrinsics, depths):
        image = cv2.imread(str(frame))
        if image is None:
            raise RuntimeError(f"Could not read keyframe {frame}")

        keyframe_size = (image.shape[1], image.shape[0])
        K_depth = scale_intrinsics(K_color, capture_size, (depth.shape[1], depth.shape[0]))
        K_keyframe = scale_intrinsics(K_color, capture_size, keyframe_size)
        try:
            frame_points = unproject(depth, confidence, K_depth, c2w)
        except RuntimeError:
            # Pointed down a corridor or out of a window: this frame measured nothing, which
            # is no reason to discard the frames that did.
            skipped += 1
            continue
        points.append(frame_points)
        colors.append(sample_colors(frame_points, image, K_keyframe, c2w))

    if not points:
        raise RuntimeError(
            f"No depth in range on any of the {len(frames)} keyframes: nothing within "
            f"{MAX_RANGE_M} m at usable confidence. The LiDAR only reaches about 5 m, so a "
            "large space needs passes closer to its surfaces."
        )
    if skipped:
        print(f"{skipped} keyframe(s) measured no depth in range and contributed no points.")
    return np.concatenate(points), np.concatenate(colors), skipped


def write_world_up(path: Path, up: np.ndarray = WORLD_UP) -> None:
    """Records the known up direction so `navmesh` can fix the floor's normal to gravity."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"world_up": list(map(float, up))}, indent=2))
