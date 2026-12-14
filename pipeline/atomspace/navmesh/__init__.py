import json

import numpy as np

from ..config import NavmeshConfig, ScenePaths
from ..reconstruct.export import read_ply
from ..reconstruct.scale import metric_factor
from .floor import camera_poses, fit_floor, world_from_floor
from .obstacles import OccupancyGrid, occupancy_grid, tiered_grid
from .polygonize import build_navmesh, safe_cells, walkable_mesh


# A scene is multi-level when the filmer stood on raised floor: at least this many cameras, and this
# share of them. Furniture edges can read as a staircase up to desk height, but nobody walks on desks
# (real rooms: 0 cameras, 1 of 400 in clite-24gb; the synthetic hall: 19 of 28).
MIN_RAISED_CAMERAS = 3
MIN_RAISED_CAMERA_SHARE = 0.02


def run(paths: ScenePaths, cfg: NavmeshConfig = NavmeshConfig(), floors: str | None = None) -> None:
    """`floors` is "flat", "multi" or None to decide from the scene."""
    metric = metric_factor(paths)
    if metric is None:
        raise RuntimeError("No metric scale yet. Set it with the viewer's scale tool or `atomspace scale`.")
    factor, _ = metric
    paths.ensure()

    points, _ = read_ply(paths.dense_points)
    points = points.astype(np.float64) * factor
    poses = camera_poses(paths.transforms)
    plane = fit_floor(points, poses[:, :3, 1].mean(axis=0))
    world_from_scaled = world_from_floor(plane)
    world_from_recon = world_from_scaled @ np.diag([factor, factor, factor, 1.0])
    points_world = points @ world_from_scaled[:3, :3].T + world_from_scaled[:3, 3]
    cameras_world = (poses[:, :3, 3] * factor) @ world_from_scaled[:3, :3].T + world_from_scaled[:3, 3]

    walked = cameras_world[:, [0, 2]]
    grid = None
    if floors != "flat":
        # A phone is held well above the floor it is on, so no floor is higher than the highest camera less this.
        top = max(cameras_world[:, 1].max() - 0.5, cfg.agent_height_m)
        grid = tiered_grid(points_world, cfg, walked, max_floor_y=top)
        under = _floor_under(grid, walked)
        raised = int((under > cfg.ankle_height_m).sum())
        summary = f"{raised} of {len(walked)} cameras over raised floor"
        if floors is None and (raised < MIN_RAISED_CAMERAS or raised < MIN_RAISED_CAMERA_SHARE * len(walked)):
            print(f"Floor: flat ({summary})")
            grid = None
        else:
            print(f"Floor: multi-level ({summary}, up to {under.max(initial=0):.2f} m)")
    if grid is None:
        if floors == "flat":
            print("Floor: flat (forced)")
        grid = occupancy_grid(points_world, cfg, walked_xz=walked)
    # On steps the largest region can be one nobody was in (a corridor seen through a door).
    safe = safe_cells(grid, cfg.agent_radius_m, walked if grid.floor_height is not None else None)
    vertices, triangles = walkable_mesh(safe, grid)
    navmesh = build_navmesh(vertices, triangles, cfg)
    paths.floor.unlink(missing_ok=True)  # a flat rerun must not leave a tiered run's heights behind
    if grid.floor_height is not None:
        navmesh["floor"] = _write_floor(paths, grid)

    _move_pois(paths, world_from_recon)
    # Column-major so the viewer can pass it straight to THREE.Matrix4.fromArray.
    paths.world.write_text(json.dumps({"world_from_recon": world_from_recon.T.flatten().tolist()}, indent=2))
    paths.navmesh.write_text(json.dumps(navmesh))
    area_m2 = safe.sum() * grid.cell_size_m**2
    print(f"Navmesh: {len(navmesh['polygons'])} polygons, {area_m2:.1f} m2 walkable")


def _floor_under(grid: OccupancyGrid, xz: np.ndarray) -> np.ndarray:
    """Floor height under each (x, z) that falls on the grid."""
    cols, rows = np.floor((xz - grid.origin_xz) / grid.cell_size_m).astype(int).T
    height, width = grid.floor_height.shape
    inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    return grid.floor_height[rows[inside], cols[inside]]


def _write_floor(paths: ScenePaths, grid: OccupancyGrid) -> dict:
    """Floor heights as raw little-endian int16 centimetres, row by row (rows along z, columns along x).
    Not a PNG: browsers may nudge canvas pixels against fingerprinting (Brave does), and one step of the
    high byte was 2.56 m of floor."""
    centimetres = np.clip(np.round(grid.floor_height * 100), -32768, 32767).astype("<i2")
    paths.floor.write_bytes(centimetres.tobytes())
    height, width = centimetres.shape
    return {"file": paths.floor.name, "origin_xz": list(grid.origin_xz), "cell_m": grid.cell_size_m,
            "width": int(width), "height": int(height)}


def _move_pois(paths: ScenePaths, world_from_recon: np.ndarray) -> None:
    """POIs are stored in world space; keep them on the same spot of the splat when the frame changes."""
    if not (paths.world.exists() and paths.pois.exists()):
        return
    old = np.array(json.loads(paths.world.read_text())["world_from_recon"]).reshape(4, 4).T
    move = world_from_recon @ np.linalg.inv(old)

    def moved(p: list[float]) -> list[float]:
        return (move[:3, :3] @ p + move[:3, 3]).tolist()

    data = json.loads(paths.pois.read_text())
    for poi in data["pois"]:
        poi["position"] = moved(poi["position"])
        if "view" in poi:
            poi["view"] = {k: moved(v) for k, v in poi["view"].items()}
    paths.pois.write_text(json.dumps(data, indent=2))
