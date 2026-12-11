import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_POINTS = 50_000
RANSAC_ITERS = 1000
MAX_PLANES = 16  # 8 ran out on a tiered hall: walls and stair slopes came before the front floor
# MapAnything's floor is a few cm thick; at 2 cm it missed the 3% share and desk tops became the floor.
INLIER_DIST_M = 0.05
MIN_PLANE_SHARE = 0.03  # of the sampled points; anything smaller is furniture or noise
MIN_UP_ALIGNMENT = 0.7  # |normal·up| of a horizontal plane; camera tilt can skew up_hint by ~35°, walls stay under this
# With walls, up is known to a degree or two, which rules out the ~30° slope through a flight of steps.
WALL_MAX_UP = 0.34  # |normal·up_hint| under this (over ~70° from up) is a wall
PARALLEL_WALLS = 0.94  # |n1·n2| over this (under ~20° apart): too close to parallel to give an up direction
FLOOR_ALIGNMENT_WITH_WALLS = 0.985  # a floor within ~10° of the walls' up


@dataclass(frozen=True)
class FloorPlane:
    """Plane n·p + offset = 0, with `normal` a unit vector pointing up into the room."""

    normal: np.ndarray
    offset: float


def camera_poses(transforms: Path) -> np.ndarray:
    """(N, 4, 4) camera-to-world matrices from transforms.json, OpenGL axes (column 1 is camera up)."""
    return np.array([f["transform_matrix"] for f in json.loads(transforms.read_text())["frames"]])


def fit_floor(points: np.ndarray, up_hint: np.ndarray, seed: int = 0) -> FloorPlane:
    """RANSAC over large planes; the floor is the lowest roughly horizontal one.

    Geometry alone can't tell floor from ceiling or wall (the whole room lies on one side of
    each), so `up_hint` gives the rough up direction, e.g. the mean camera up over the walk.
    Two walls that aren't parallel give the exact up (their cross product), which keeps the
    slope through a flight of steps from passing as a floor. Expects points in meters.
    """
    rng = np.random.default_rng(seed)
    up = up_hint / np.linalg.norm(up_hint)
    keep = rng.choice(len(points), min(SAMPLE_POINTS, len(points)), replace=False)
    remaining = points[keep]
    min_inliers = max(3, int(MIN_PLANE_SHARE * len(remaining)))

    planes: list[tuple[FloorPlane, int, float]] = []  # plane, inliers, centroid height along up
    for _ in range(MAX_PLANES):
        if len(remaining) < min_inliers:
            break
        inliers = _ransac_inliers(remaining, rng)
        if inliers.sum() < min_inliers:
            break
        plane = _least_squares_plane(remaining[inliers], up)
        planes.append((plane, int(inliers.sum()), float(remaining[inliers].mean(axis=0) @ up)))
        remaining = remaining[~inliers]

    exact_up = _up_from_walls([(p, n) for p, n, _ in planes], up)
    if exact_up is None:
        horizontal = [(p, h) for p, _, h in planes if p.normal @ up >= MIN_UP_ALIGNMENT]
    else:
        horizontal = [(p, h) for p, _, h in planes if abs(p.normal @ exact_up) >= FLOOR_ALIGNMENT_WITH_WALLS]
    if not horizontal:
        raise RuntimeError("No floor found: the capture needs more of the floor in view.")
    # Lowest where its points are: a plane's height at the origin says little once it is tilted.
    return min(horizontal, key=lambda ph: ph[1])[0]


def _up_from_walls(planes: list[tuple[FloorPlane, int]], up: np.ndarray) -> np.ndarray | None:
    """Cross product of the largest wall and the largest one not parallel to it, or None."""
    walls = sorted(((n, p.normal) for p, n in planes if abs(p.normal @ up) < WALL_MAX_UP), key=lambda w: -w[0])
    for _, other in walls[1:]:
        if abs(walls[0][1] @ other) < PARALLEL_WALLS:
            exact = np.cross(walls[0][1], other)
            exact /= np.linalg.norm(exact)
            return exact if exact @ up > 0 else -exact
    return None


def _ransac_inliers(points: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    best = np.zeros(len(points), dtype=bool)
    for _ in range(RANSAC_ITERS):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-9:
            continue
        inliers = np.abs((points - a) @ (normal / length)) < INLIER_DIST_M
        if inliers.sum() > best.sum():
            best = inliers
    return best


def _least_squares_plane(points: np.ndarray, up: np.ndarray) -> FloorPlane:
    center = points.mean(axis=0)
    normal = np.linalg.svd(points - center, full_matrices=False)[2][-1]
    if normal @ up < 0:
        normal = -normal
    return FloorPlane(normal, float(-normal @ center))


def world_from_floor(plane: FloorPlane) -> np.ndarray:
    """4x4 rigid transform mapping the floor normal to +Y and the floor onto y = 0."""
    y = plane.normal
    x = np.cross(np.eye(3)[np.argmin(np.abs(y))], y)
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    world = np.eye(4)
    world[:3, :3] = np.stack([x, y, z])
    world[1, 3] = plane.offset
    return world
