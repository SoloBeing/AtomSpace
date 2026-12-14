from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..config import NavmeshConfig

MAX_GRID_SIDE = 4000  # 200 m at the default cell size; beyond this the scale is almost certainly wrong
MAX_WALK_STEP_M = 2.0  # clite-ma400 keyframes 171->172 are 1.7 m apart across a real aisle
FLOOR_WINDOW_M = 0.05  # MapAnything's floor is a few cm thick
MIN_FLOOR_POINTS = 1  # one point within ankle height was enough for a flat floor before; keep it
KEY_SPAN_M = 1000.0  # sort key spacing per cell, far above any height range
SMOOTH_STEP_M = 0.04  # neighbouring cells closer than this lie on one surface
MIN_SURFACE_CELLS = 10  # smaller surfaces are specks; a house stair tread has only a few dozen level cells


@dataclass
class OccupancyGrid:
    origin_xz: tuple[float, float]
    cell_size_m: float
    observed: np.ndarray  # (H, W) bool: floor was seen here
    blocked: np.ndarray  # (H, W) bool: something between ankle and head height (or, tiered, a drop too tall to step)
    floor_height: np.ndarray | None = None  # (H, W) float floor y per cell from tiered_grid; None means flat at 0


def occupancy_grid(points_world: np.ndarray, cfg: NavmeshConfig, walked_xz: np.ndarray | None = None) -> OccupancyGrid:
    """Projects world points (y up, floor at 0) onto the XZ plane. Points between
    `ankle_height_m` and `agent_height_m` mark cells blocked; floor points mark cells observed.
    Unobserved cells stay unwalkable so holes in the capture don't become paths, except a patch
    entirely enclosed by observed floor: anything standing there would show up as blocked.

    `walked_xz` (N, 2) are camera positions. Whoever filmed stood there, so those cells are floor
    and free even though a phone held ahead of the body rarely sees the ground under its owner.
    """
    y = points_world[:, 1]
    floor = points_world[np.abs(y) < cfg.ankle_height_m][:, [0, 2]]
    obstacles = points_world[(y >= cfg.ankle_height_m) & (y <= cfg.agent_height_m)][:, [0, 2]]
    if len(floor) == 0:
        raise RuntimeError("No points near the floor plane; check the scale reference.")

    # Bounds come from the floor, trimmed so a few stray points can't stretch the grid.
    cell = cfg.cell_size_m
    low = np.percentile(floor, 0.1, axis=0) - 2 * cell
    high = np.percentile(floor, 99.9, axis=0) + 2 * cell
    width, height = np.ceil((high - low) / cell).astype(int)
    if max(width, height) > MAX_GRID_SIDE:
        raise RuntimeError(f"Scene spans {max(width, height) * cell:.0f} m; check the scale reference.")

    observed = _point_counts(floor, low, cell, height, width) > 0
    blocked = _point_counts(obstacles, low, cell, height, width) >= cfg.min_blocked_points
    # A blocked cell with at most one blocked neighbour is a sliver (a mesh fragment, a seat edge) that
    # would otherwise cost a whole agent-sized circle of floor.
    neighbours = cv2.filter2D(blocked.astype(np.uint8), -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT)
    blocked &= neighbours > 2  # the count includes the cell itself

    # A floor seen a little patchily is still floor; blocked cells are applied after this.
    radius = int(np.ceil(cfg.floor_gap_fill_m / (2 * cell)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    observed = cv2.morphologyEx(observed.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)

    if walked_xz is not None and len(walked_xz) > 0:
        walked = np.zeros((height, width), np.uint8)
        pixels = np.floor((walked_xz - low) / cell).astype(int)
        r = int(round(cfg.walked_radius_m / cell))
        steps = np.linalg.norm(np.diff(walked_xz, axis=0), axis=1)
        for i, (col, row) in enumerate(pixels):
            cv2.circle(walked, (int(col), int(row)), r, 1, -1)
            # They walked between keyframes too; a longer jump is a pose glitch, not a path.
            if i and steps[i - 1] < MAX_WALK_STEP_M:
                cv2.line(walked, (int(pixels[i - 1][0]), int(pixels[i - 1][1])), (int(col), int(row)), 1, 2 * r + 1)
        observed |= walked.astype(bool)
        blocked &= ~walked.astype(bool)
    observed = binary_fill_holes(observed)
    return OccupancyGrid((float(low[0]), float(low[1])), cell, observed, blocked)


def _point_counts(xz: np.ndarray, low: np.ndarray, cell: float, height: int, width: int) -> np.ndarray:
    cols, rows = np.floor((xz - low) / cell).astype(int).T
    inside = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
    counts = np.bincount(rows[inside] * width + cols[inside], minlength=height * width)
    return counts.reshape(height, width)


def tiered_grid(
    points_world: np.ndarray,
    cfg: NavmeshConfig,
    walked_xz: np.ndarray | None = None,
    max_floor_y: float | None = None,
) -> OccupancyGrid:
    """For floors with steps or tiers; flat rooms use `occupancy_grid`, which this would only make less stable.

    Projects world points (y up, lowest floor at 0) onto the XZ plane. Each cell's floor is the
    lowest surface seen there, so tiers and steps keep their own height; neighbouring cells within
    `SMOOTH_STEP_M` of each other form one surface, fitted with a plane. Points between
    `ankle_height_m` and `agent_height_m` above the floor mark cells blocked, and so does a height
    change of more than `max_climb_m` between neighbouring cells. Unobserved cells stay unwalkable
    so holes in the capture don't become paths, except a patch entirely enclosed by observed floor:
    anything standing there would show up as blocked.

    `walked_xz` (N, 2) are camera positions. Whoever filmed stood there, so those cells are floor
    and free even though a phone held ahead of the body rarely sees the ground under its owner.
    `max_floor_y` caps how high a floor can be (default `agent_height_m`), so a ceiling seen
    where the floor wasn't can't pass as one.
    """
    y = points_world[:, 1]
    top = cfg.agent_height_m if max_floor_y is None else max_floor_y
    candidates = (y > -cfg.ankle_height_m) & (y < top)
    if not candidates.any():
        raise RuntimeError("No points near the floor plane; check the scale reference.")

    # Bounds come from the floor candidates, trimmed so a few stray points can't stretch the grid.
    cell = cfg.cell_size_m
    xz = points_world[:, [0, 2]]
    low = np.percentile(xz[candidates], 0.1, axis=0) - 2 * cell
    high = np.percentile(xz[candidates], 99.9, axis=0) + 2 * cell
    width, height = np.ceil((high - low) / cell).astype(int)
    if max(width, height) > MAX_GRID_SIDE:
        raise RuntimeError(f"Scene spans {max(width, height) * cell:.0f} m; check the scale reference.")

    fitted, big = _surfaces(_lowest_surface(xz[candidates], y[candidates], low, cell, height, width))
    observed = _reachable(fitted, cfg)
    floor = np.where(observed & big, fitted, np.nan)  # specks take the height of the surface around them
    # A floor seen a little patchily is still floor; blocked cells are applied after this.
    radius = int(np.ceil(cfg.floor_gap_fill_m / (2 * cell)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    observed = cv2.morphologyEx(observed.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)

    walked = np.zeros((height, width), bool)
    if walked_xz is not None and len(walked_xz) > 0:
        canvas = np.zeros((height, width), np.uint8)
        pixels = np.floor((walked_xz - low) / cell).astype(int)
        r = int(round(cfg.walked_radius_m / cell))
        steps = np.linalg.norm(np.diff(walked_xz, axis=0), axis=1)
        for i, (col, row) in enumerate(pixels):
            cv2.circle(canvas, (int(col), int(row)), r, 1, -1)
            # They walked between keyframes too; a longer jump is a pose glitch, not a path.
            if i and steps[i - 1] < MAX_WALK_STEP_M:
                cv2.line(canvas, (int(pixels[i - 1][0]), int(pixels[i - 1][1])), (int(col), int(row)), 1, 2 * r + 1)
        walked = canvas.astype(bool)
        observed |= walked
    observed = binary_fill_holes(observed)
    # Everything else (specks, gaps, walked or filled patches) takes the nearest surface's height.
    floor = floor[tuple(distance_transform_edt(~np.isfinite(floor), return_distances=False, return_indices=True))]

    # Obstacles count from the highest floor within a step: on a riser cell that is the tread above,
    # whose own points would otherwise stand above the lower tread like an obstacle.
    reference = floor.copy()
    for shifted in _neighbours(floor):
        step_up = shifted - floor
        reference = np.where((step_up > 0) & (step_up <= cfg.max_climb_m), np.maximum(reference, shifted), reference)
    cols, rows = np.floor((xz - low) / cell).astype(int).T
    inside = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
    above = y[inside] - reference[rows[inside], cols[inside]]
    standing = (above >= cfg.ankle_height_m) & (above <= cfg.agent_height_m)
    counts = np.bincount(rows[inside][standing] * width + cols[inside][standing], minlength=height * width)
    blocked = counts.reshape(height, width) >= cfg.min_blocked_points
    # A blocked cell with at most one blocked neighbour is a sliver (a mesh fragment, a seat edge) that
    # would otherwise cost a whole agent-sized circle of floor.
    neighbours = cv2.filter2D(blocked.astype(np.uint8), -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT)
    blocked &= neighbours > 2  # the count includes the cell itself

    # A drop too tall to step blocks both of its sides.
    for shifted in _neighbours(np.where(observed, floor, np.nan)):
        with np.errstate(invalid="ignore"):
            blocked |= observed & (np.abs(shifted - floor) > cfg.max_climb_m)
    # Someone walked here, so neither an obstacle nor a drop can be real. shortcut: a walk within
    # walked_radius_m of a real ledge (a stage edge) opens it too; keep the camera off edges if that shows up.
    blocked &= ~walked
    return OccupancyGrid((float(low[0]), float(low[1])), cell, observed, blocked, np.where(observed, floor, 0.0))


def _neighbours(grid: np.ndarray) -> list[np.ndarray]:
    """The grid shifted by one cell in each of the four directions, NaN past the edge."""
    padded = np.pad(grid.astype(float), 1, constant_values=np.nan)
    return [padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]]


def _lowest_surface(xz: np.ndarray, y: np.ndarray, low: np.ndarray, cell: float, height: int, width: int) -> np.ndarray:
    """(H, W) mean height of the lowest `FLOOR_WINDOW_M` slab holding `MIN_FLOOR_POINTS` points, NaN if none."""
    cols, rows = np.floor((xz - low) / cell).astype(int).T
    inside = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
    index, y = rows[inside] * width + cols[inside], y[inside]
    order = np.lexsort((y, index))
    index, y = index[order], y[order]
    key = index * KEY_SPAN_M + (y - y.min())  # sorted; one cell's points never reach the next cell's
    end = np.searchsorted(key, key + FLOOR_WINDOW_M, side="right")
    dense = np.flatnonzero(end - np.arange(len(key)) >= MIN_FLOOR_POINTS)
    cells, first = np.unique(index[dense], return_index=True)  # the lowest dense slab in each cell
    starts = dense[first]
    sums = np.concatenate([[0.0], np.cumsum(y)])
    floor = np.full(height * width, np.nan)
    floor[cells] = (sums[end[starts]] - sums[starts]) / (end[starts] - starts)
    return floor.reshape(height, width)


def _reachable(heights: np.ndarray, cfg: NavmeshConfig) -> np.ndarray:
    """(H, W) bool: cells reachable from the main floor (y = 0) in steps of at most `max_climb_m`.
    A desk top seen where the floor under it wasn't is out of reach, so it stays an obstacle."""
    height, width = heights.shape
    valid = np.isfinite(heights)
    ids = np.arange(height * width).reshape(height, width)
    with np.errstate(invalid="ignore"):
        right = valid[:, :-1] & valid[:, 1:] & (np.abs(heights[:, :-1] - heights[:, 1:]) <= cfg.max_climb_m)
        down = valid[:-1] & valid[1:] & (np.abs(heights[:-1] - heights[1:]) <= cfg.max_climb_m)
    labels = _components(ids, right, down)
    with np.errstate(invalid="ignore"):
        on_floor = labels[valid & (np.abs(heights) < cfg.ankle_height_m)]
    if len(on_floor) == 0:
        raise RuntimeError("No points near the floor plane; check the scale reference.")
    return valid & (labels == np.bincount(on_floor).argmax())


def _components(ids: np.ndarray, right: np.ndarray, down: np.ndarray) -> np.ndarray:
    """Labels of the connected groups of cells joined across the given right and down edges."""
    a = np.concatenate([ids[:, :-1][right], ids[:-1][down]])
    b = np.concatenate([ids[:, 1:][right], ids[1:][down]])
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(ids.size, ids.size))
    return connected_components(graph, directed=False)[1].reshape(ids.shape)


def _surfaces(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Joins neighbouring cells within `SMOOTH_STEP_M` into surfaces (a floor, a tread, a landing) and
    replaces each cell with its surface's best-fit plane. Returns (heights, big): surfaces under
    `MIN_SURFACE_CELLS` (specks, False in big) keep their raw heights.

    Only cells level with all their neighbours join: a cell on a step edge or a wall base reads a little
    off both sides and would otherwise chain a tread to the next one or to a wall, tilting its plane."""
    height, width = raw.shape
    valid = np.isfinite(raw)
    ids = np.arange(height * width).reshape(height, width)
    level = valid.copy()
    with np.errstate(invalid="ignore"):
        for shifted in _neighbours(raw):
            level &= ~(np.abs(shifted - raw) > SMOOTH_STEP_M)  # NaN neighbours (unseen, outside) don't count
        right = level[:, :-1] & level[:, 1:] & (np.abs(raw[:, :-1] - raw[:, 1:]) <= SMOOTH_STEP_M)
        down = level[:-1] & level[1:] & (np.abs(raw[:-1] - raw[1:]) <= SMOOTH_STEP_M)
    labels = _components(ids, right, down)

    rows, cols = np.nonzero(valid)
    label = labels[rows, cols]
    size = np.bincount(label)
    big = size[label] >= MIN_SURFACE_CELLS
    surfaces = raw.copy()
    big_cells = np.zeros_like(valid)
    big_cells[rows[big], cols[big]] = True
    rows, cols, label, values = rows[big], cols[big], label[big], raw[rows[big], cols[big]]

    # Per surface, least squares for h = a (col - mean col) + b (row - mean row) + c.
    count = size[label].astype(float)
    mc = np.bincount(label, cols)[label] / count
    mr = np.bincount(label, rows)[label] / count
    dc, dr = cols - mc, rows - mr
    sums = lambda w: np.bincount(label, w, minlength=len(size))
    cc, cr, rr = sums(dc * dc) + 1e-9, sums(dc * dr), sums(dr * dr) + 1e-9
    ch, rh, h = sums(dc * values), sums(dr * values), sums(values) / np.maximum(size, 1)
    det = cc * rr - cr * cr
    slope_c, slope_r = (ch * rr - rh * cr) / det, (rh * cc - ch * cr) / det
    surfaces[rows, cols] = slope_c[label] * dc + slope_r[label] * dr + h[label]
    return surfaces, big_cells
