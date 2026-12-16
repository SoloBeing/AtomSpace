from ..config import Profile, ScenePaths
from ..gpu import gpu_stage
from .compress import ply_to_splat
from .train import train


def run(paths: ScenePaths, profile: Profile, skip_bad_views: bool = False) -> None:
    with gpu_stage("splat", paths.logs):
        train(paths.frames, paths.transforms, paths.dense_points, paths.splat_ply, profile, skip_bad_views)
    ply_to_splat(paths.splat_ply, paths.splat)
    print(f"Splat: {paths.splat} ({paths.splat.stat().st_size / 1e6:.1f} MB)")
