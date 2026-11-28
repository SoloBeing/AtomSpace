import cv2
import numpy as np

CELL_M = 0.05  # same as the navmesh grid
FLOOR_BAND_M = (-0.1, 0.15)
FURNITURE_BAND_M = (0.15, 1.6)  # chairs, desks, monitors
WALL_BAND_M = (1.6, 2.2)  # above furniture, below the ceiling and its lights: walls and tall cupboards
MIN_POINTS = 4  # fewer in a cell is floating haze, as for the navmesh's obstacles
EDGE_PERCENTILE = 0.5  # stray points far outside the room don't stretch the image

# RGBA. One flat colour per kind of thing, so the map reads at a glance; outside the room is see-through.
FLOOR = (52, 58, 68, 255)
FURNITURE = (214, 140, 69, 255)
WALL = (190, 198, 208, 255)
NOTHING = (0, 0, 0, 0)


def render_topview(points_world: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Plan view of the room from above, north-up: row 0 is the smallest z, column 0 the smallest x.

    Each cell is coloured by what is there, told apart by height: wall, furniture or bare floor.
    Returns the RGBA image and its floor bounds [min_x, min_z, max_x, max_z] in metres.
    """
    y = points_world[:, 1]
    p = points_world[(y > FLOOR_BAND_M[0]) & (y < WALL_BAND_M[1])]
    lo = np.percentile(p[:, [0, 2]], EDGE_PERCENTILE, axis=0)
    hi = np.percentile(p[:, [0, 2]], 100 - EDGE_PERCENTILE, axis=0)
    p = p[np.all((p[:, [0, 2]] >= lo) & (p[:, [0, 2]] <= hi), axis=1)]

    w, h = (np.floor((hi - lo) / CELL_M).astype(int) + 1).tolist()
    col = np.minimum(((p[:, 0] - lo[0]) / CELL_M).astype(int), w - 1)
    row = np.minimum(((p[:, 2] - lo[1]) / CELL_M).astype(int), h - 1)

    def occupied(band: tuple[float, float]) -> np.ndarray:
        inside = (p[:, 1] >= band[0]) & (p[:, 1] < band[1])
        counts = np.bincount(row[inside] * w + col[inside], minlength=h * w).reshape(h, w)
        mask = (counts >= MIN_POINTS).astype(np.uint8)
        # Drop lone specks, then close small gaps, so each thing is one clean block.
        kernel = np.ones((3, 3), np.uint8)
        return cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel) > 0

    image = np.zeros((h, w, 4), np.uint8)
    image[:] = NOTHING
    layers = [(occupied(band), colour) for band, colour in
              ((FLOOR_BAND_M, FLOOR), (FURNITURE_BAND_M, FURNITURE), (WALL_BAND_M, WALL))]
    # Unclassed cells enclosed by the room are floor nobody saw clearly, between and under desks.
    image[_enclosed(np.logical_or.reduce([mask for mask, _ in layers]))] = FLOOR
    # Later layers win: a desk stands on the floor, and a wall beats the desk pushed against it.
    for mask, colour in layers:
        image[mask] = colour
    return image, [float(lo[0]), float(lo[1]), float(lo[0] + w * CELL_M), float(lo[1] + h * CELL_M)]


def _enclosed(seen: np.ndarray) -> np.ndarray:
    """Cells inside the room's outline: everything not reachable from the image border through unseen cells."""
    closed = cv2.morphologyEx(seen.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    outside = np.pad(1 - closed, 1, constant_values=1).astype(np.uint8)
    cv2.floodFill(outside, None, (0, 0), 2)
    return outside[1:-1, 1:-1] != 2
