import numpy as np

from atomspace.reconstruct.cloud import voxel_downsample


def test_voxel_downsample_merges_repeated_views():
    rng = np.random.default_rng(0)
    surface = rng.uniform(0, 1, (1000, 3)).astype(np.float32)
    points = np.concatenate([surface + rng.normal(0, 1e-4, surface.shape) for _ in range(5)]).astype(np.float32)
    colors = np.zeros((len(points), 3), np.uint8)
    kept, _ = voxel_downsample(points, colors, voxel=0.01, max_points=10_000)
    assert len(kept) < 1500
    kept, _ = voxel_downsample(points, colors, voxel=1e-6, max_points=300)
    assert len(kept) == 300
