import json

from ..config import ScenePaths
from ..gpu import gpu_stage
from ..ingest.route import Track
from . import mapanything_sfm, sensor_track
from .export import write_reconstruction


def run(paths: ScenePaths) -> None:
    ingest_meta = json.loads(paths.ingest_meta.read_text())
    frames = [paths.frames / name for name in ingest_meta["keyframes"]]

    report = None
    with gpu_stage("reconstruct", paths.logs):
        if ingest_meta["track"] == Track.FAST.value:
            capture = (ingest_meta["meta"]["width"], ingest_meta["meta"]["height"])
            recon, report = sensor_track.reconstruct(
                paths.raw,
                frames,
                ingest_meta["source_indices"],
                capture,
                vision=_vision(frames, paths, capture),
            )
        else:
            recon = mapanything_sfm.reconstruct(frames, work_dir=paths.recon / "ba")

    write_reconstruction(recon, paths)
    if report is not None:
        # write_reconstruction clears everything derived from the previous reconstruction,
        # world_up.json among it, so both are written after it rather than before.
        _write_report(report, paths)
    print(f"Reconstruct: {len(recon.image_names)} cameras, {len(recon.points)} points")


def _vision(frames, paths: ScenePaths, capture_size):
    """Runs MapAnything on the sensor's own views, then bundle adjustment with the device's
    measured intrinsics held fixed rather than re-solved."""
    def run_vision(views, cam_to_world, intrinsics):
        return mapanything_sfm.reconstruct_from_views(
            views, frames, work_dir=paths.recon / "ba", cam_to_world=cam_to_world,
            intrinsics=intrinsics,
        )

    return run_vision


def _write_report(report: dict, paths: ScenePaths) -> None:
    paths.logs.mkdir(parents=True, exist_ok=True)
    (paths.logs / "sensor_track.json").write_text(json.dumps(report, indent=2))
    sensor_track.write_world_up(paths.recon / "world_up.json")
    print(
        f"Sensor track: {report['lidar_points']} measured points, "
        f"{report['vision_points']} from MapAnything"
        + (f"; bundle adjustment moved the cameras a median {report['shift_median_m']:.3f} m "
           f"and disagreed on scale by {abs(report['frame_scale'] - 1) * 100:.1f}%, "
           f"clouds {report['cloud_agreement_m']:.3f} m apart"
           if report["shift_median_m"] is not None else "")
    )
    if report["warning"]:
        print(f"WARNING: {report['warning']}")
