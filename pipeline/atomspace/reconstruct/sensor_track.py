"""The sensor (fast) track: ARKit poses and LiDAR depth from a Stray Scanner recording.

MapAnything accepts known geometry as input — `camera_poses`, `intrinsics` and `depth_z`, in
OpenCV cam2world — so everything the capture already knows is handed to the model rather than
reconciled with its output afterwards. It then completes what the sensor could not reach,
which past about 5 m is most of a large room.

ARKit's poses are metric and gravity-aligned, so a scene built this way needs no scale
reference at all.
"""

import json
from pathlib import Path

import numpy as np

from .lidar import depth_for_model, scale_intrinsics

# ARKit's world frame is gravity-aligned, so up is +Y by construction.
WORLD_UP = np.array([0.0, 1.0, 0.0])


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
        height, width = view["img"].shape[-2:]
        out = dict(view)
        out["intrinsics"] = scale_intrinsics(K, capture_size, (width, height))
        out["depth_z"] = depth_for_model(depth, confidence, (width, height))
        out["camera_poses"] = pose
        out["is_metric_scale"] = np.array([True])
        views.append(out)
    return views


def write_world_up(path: Path, up: np.ndarray = WORLD_UP) -> None:
    """Records the known up direction so `navmesh` can fix the floor's normal to gravity."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"world_up": list(map(float, up))}, indent=2))
