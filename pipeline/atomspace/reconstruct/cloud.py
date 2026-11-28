"""Point-cloud thinning shared by the reconstruction tracks."""

import numpy as np


def voxel_downsample(points: np.ndarray, colors: np.ndarray, voxel: float, max_points: int,
                     seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Keeps one point per voxel (overlapping views see the same surface many times), then
    randomly thins to max_points."""
    cells = np.floor((points - points.min(axis=0)) / voxel).astype(np.int64)
    _, first = np.unique(cells, axis=0, return_index=True)
    first.sort()
    if len(first) > max_points:
        first = np.sort(np.random.default_rng(seed).choice(first, max_points, replace=False))
    return points[first], colors[first]
