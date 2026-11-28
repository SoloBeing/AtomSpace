import numpy as np
import pytest

from atomspace.reconstruct.lidar import scale_intrinsics
from atomspace.reconstruct.mapanything_sfm import to_model_pixels
from atomspace.reconstruct.sensor_track import build_views

CAPTURE = (1920, 1440)
MODEL_HW = (126, 168)  # (height, width), as load_images leaves a 4:3 frame


def _odometry_rows(count=3):
    """Per-frame ARKit poses and intrinsics, as read_odometry returns them."""
    cam_to_world = np.tile(np.eye(4), (count, 1, 1))
    cam_to_world[:, :3, 3] = np.c_[np.arange(count) * 0.5, np.full(count, 1.4), np.zeros(count)]
    K = np.tile(np.array([[1500.0, 0, 940.0], [0, 1500.0, 700.0], [0, 0, 1]]), (count, 1, 1))
    return cam_to_world, K


def _image_views(count=3):
    """What mapanything.utils.image.load_images hands back: a normalised (B, 3, H, W) tensor
    and the name of the normalisation used."""
    h, w = MODEL_HW
    return [{"img": np.zeros((1, 3, h, w), np.float32), "data_norm_type": "dinov2"}
            for _ in range(count)]


def _depths(count=3, gaps=False):
    out = []
    for _ in range(count):
        depth = np.full((192, 256), 2.0, np.float32)
        confidence = np.full((192, 256), 2, np.uint8)
        if gaps:
            confidence[:, :128] = 0  # half the frame beyond the sensor's reach
        out.append((depth, confidence))
    return out


def test_views_carry_only_keys_mapanything_accepts():
    """A key outside the allowed set makes validate_input_views_for_inference raise, and
    ray_directions would conflict with the intrinsics we are supplying."""
    allowed = {"img", "data_norm_type", "depth_z", "intrinsics", "camera_poses",
               "is_metric_scale", "true_shape", "idx", "instance"}
    c2w, K = _odometry_rows()

    views = build_views(_image_views(), c2w, K, _depths(), CAPTURE)

    assert all(set(v) <= allowed for v in views)
    assert all("ray_directions" not in v for v in views)


def test_the_first_view_carries_a_pose():
    """MapAnything refuses the whole set otherwise: view 0 is the reference frame."""
    c2w, K = _odometry_rows()
    assert "camera_poses" in build_views(_image_views(), c2w, K, _depths(), CAPTURE)[0]


def test_depth_and_intrinsics_match_the_image_resolution():
    """preprocess_input_views_for_inference reads img.shape[-2:] and rescales nothing, so a
    mismatch here is silently wrong geometry rather than an error."""
    c2w, K = _odometry_rows()

    for view in build_views(_image_views(), c2w, K, _depths(), CAPTURE):
        h, w = view["img"].shape[-2:]
        assert view["depth_z"].shape[-2:] == (h, w)
        assert view["intrinsics"].shape[-2:] == (3, 3)


def test_unmeasured_depth_reaches_the_model_as_zero():
    c2w, K = _odometry_rows()

    views = build_views(_image_views(), c2w, K, _depths(gaps=True), CAPTURE)

    assert np.isfinite(views[0]["depth_z"]).all()
    assert (views[0]["depth_z"] == 0).any()
    assert (views[0]["depth_z"] > 0).any()


def test_poses_are_passed_through_unchanged():
    """They are already OpenCV cam2world, which is the convention MapAnything states."""
    c2w, K = _odometry_rows()
    views = build_views(_image_views(), c2w, K, _depths(), CAPTURE)
    np.testing.assert_allclose(np.asarray(views[1]["camera_poses"]).reshape(4, 4), c2w[1])


def test_is_metric_scale_is_set():
    c2w, K = _odometry_rows()
    assert bool(np.all(build_views(_image_views(), c2w, K, _depths(), CAPTURE)[0]["is_metric_scale"]))


def test_a_view_count_mismatch_is_refused():
    c2w, K = _odometry_rows(3)
    with pytest.raises(ValueError, match="2 image views"):
        build_views(_image_views(2), c2w, K, _depths(2), CAPTURE)


# --- Task 9: orchestration -------------------------------------------------------------

import json as _json

import cv2
from scipy.spatial.transform import Rotation

from atomspace.config import ScenePaths
from atomspace.ingest.stray import ARKIT_TO_OPENCV
from atomspace.reconstruct.export import Reconstruction, write_reconstruction
from atomspace.reconstruct.mapanything_sfm import BAStats
from atomspace.reconstruct.scale import ScaleReference, metric_factor, save_reference
from atomspace.reconstruct.sensor_track import (
    AGREEMENT_LIMIT_M, MAX_CAMERA_SHIFT_M, MAX_FRAME_SCALE_ERROR, _refuse_inverted_poses,
    reconstruct,
)

HEADER = ("timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy,"
          " distortion_center_x, distortion_center_y\n")
DEPTH_SIZE = (32, 24)
SCENE_COLOR = (240, 180)
FOCAL = 180.0


def _arkit_poses(n=8):
    out = np.tile(np.eye(4), (n, 1, 1))
    for i, a in enumerate(np.linspace(0, 2 * np.pi, n, endpoint=False)):
        out[i, :3, :3] = Rotation.from_rotvec(a * np.array([0.0, 1.0, 0.0])).as_matrix()
        out[i, :3, 3] = [2.0 * np.cos(a), 1.4 + 0.1 * (i % 3), 2.0 * np.sin(a)]
    return out


@pytest.fixture
def scene(tmp_path):
    raw, frames_dir = tmp_path / "raw", tmp_path / "frames"
    (raw / "depth").mkdir(parents=True)
    (raw / "confidence").mkdir()
    frames_dir.mkdir()
    poses, rows = _arkit_poses(), []
    for i, pose in enumerate(poses):
        q = Rotation.from_matrix(pose[:3, :3]).as_quat()
        pos = pose[:3, 3]
        rows.append(f"{i / 30:.4f}, {i:06d}, {pos[0]}, {pos[1]}, {pos[2]}, "
                    f"{q[0]}, {q[1]}, {q[2]}, {q[3]}, {FOCAL}, {FOCAL}, "
                    f"{(SCENE_COLOR[0] - 1) / 2}, {(SCENE_COLOR[1] - 1) / 2}, ,\n")
        cv2.imwrite(str(raw / "depth" / f"{i:06d}.png"), np.full(DEPTH_SIZE[::-1], 2000, np.uint16))
        cv2.imwrite(str(raw / "confidence" / f"{i:06d}.png"), np.full(DEPTH_SIZE[::-1], 2, np.uint8))
        colour = np.zeros((*SCENE_COLOR[::-1], 3), np.uint8)
        colour[:, :] = (i * 10, 100, 200)
        cv2.imwrite(str(frames_dir / f"{i:05d}.jpg"), colour)
    (raw / "odometry.csv").write_text(HEADER + "".join(rows))
    frames = sorted(frames_dir.glob("*.jpg"))
    return raw, frames, list(range(len(frames))), poses @ ARKIT_TO_OPENCV


def _vision(points, shift_median_m=0.01, frame_scale=1.0, offset_m=0.0):
    """Stands in for MapAnything plus bundle adjustment, which need a GPU."""
    def run(views, cam_to_world, intrinsics):
        stats = BAStats(shift_median_m, shift_median_m * 2, frame_scale, len(views), len(views))
        recon = Reconstruction(
            image_names=[f"{i:05d}.jpg" for i in range(len(views))],
            intrinsics=np.tile(np.eye(3), (len(views), 1, 1)),
            cam_to_world=cam_to_world,
            points=(points + np.array([offset_m, 0.0, 0.0])).astype(np.float32),
            colors=np.zeros((len(points), 3), np.uint8),
        )
        return recon, stats
    return run


def test_lidar_only_run_is_metric(scene):
    raw, frames, idx, _ = scene
    recon, report = reconstruct(raw, frames, idx, SCENE_COLOR, vision=None)
    assert report["scale_source"] == "sensor"
    assert len(recon.points) > 0
    assert report["vision_points"] == 0


def test_poses_are_arkits_when_vision_is_absent(scene):
    raw, frames, idx, poses = scene
    recon, _ = reconstruct(raw, frames, idx, SCENE_COLOR, vision=None)
    np.testing.assert_allclose(recon.cam_to_world, poses, atol=1e-9)


def test_a_large_camera_shift_withholds_metric_scale(scene):
    """BA moved the cameras far from poses that were measured: either the device drifted
    badly or BA went wrong, and both are worth refusing over."""
    raw, frames, idx, _ = scene
    truth, _ = reconstruct(raw, frames, idx, SCENE_COLOR, vision=None)

    _, report = reconstruct(raw, frames, idx, SCENE_COLOR,
                            vision=_vision(truth.points, shift_median_m=0.4),
                            image_views=_image_views(len(frames)))

    assert report["shift_median_m"] > MAX_CAMERA_SHIFT_M
    assert report["scale_source"] == "unscaled"
    assert "moved" in report["warning"]


def test_a_frame_scale_far_from_one_withholds_metric_scale(scene):
    """BA's remap divides this out, so without the gate a mis-sized room ships stamped
    metric. A near-uniform scale error barely shows as camera shift."""
    raw, frames, idx, _ = scene
    truth, _ = reconstruct(raw, frames, idx, SCENE_COLOR, vision=None)

    _, report = reconstruct(raw, frames, idx, SCENE_COLOR,
                            vision=_vision(truth.points, frame_scale=1.20),
                            image_views=_image_views(len(frames)))

    assert abs(report["frame_scale"] - 1.0) > MAX_FRAME_SCALE_ERROR
    assert report["scale_source"] == "unscaled"
    assert "size" in report["warning"]


def test_cloud_agreement_warns_without_withholding_scale(scene):
    raw, frames, idx, _ = scene
    truth, _ = reconstruct(raw, frames, idx, SCENE_COLOR, vision=None)

    _, report = reconstruct(raw, frames, idx, SCENE_COLOR,
                            vision=_vision(truth.points, offset_m=1.5),
                            image_views=_image_views(len(frames)))

    assert report["cloud_agreement_m"] > AGREEMENT_LIMIT_M
    assert report["scale_source"] == "sensor"
    assert "clouds" in report["warning"]


def test_a_good_run_has_no_warning(scene):
    raw, frames, idx, _ = scene
    truth, _ = reconstruct(raw, frames, idx, SCENE_COLOR, vision=None)
    _, report = reconstruct(raw, frames, idx, SCENE_COLOR, vision=_vision(truth.points),
                            image_views=_image_views(len(frames)))
    assert report["warning"] is None
    assert report["scale_source"] == "sensor"


def test_one_out_of_range_keyframe_does_not_abort(scene):
    """A real walk has frames pointed down a corridor or out of a window."""
    raw, frames, idx, _ = scene
    cv2.imwrite(str(raw / "depth" / "000003.png"), np.full(DEPTH_SIZE[::-1], 9000, np.uint16))

    recon, report = reconstruct(raw, frames, idx, SCENE_COLOR, vision=None)

    assert report["frames_without_depth"] == 1
    assert len(recon.points) > 0
    assert len(recon.cam_to_world) == len(frames)


def test_every_keyframe_out_of_range_is_refused(scene):
    raw, frames, idx, _ = scene
    for i in range(len(frames)):
        cv2.imwrite(str(raw / "depth" / f"{i:06d}.png"), np.full(DEPTH_SIZE[::-1], 9000, np.uint16))
    with pytest.raises(RuntimeError, match="in range"):
        reconstruct(raw, frames, idx, SCENE_COLOR, vision=None)


def test_a_missing_odometry_row_is_named(scene):
    raw, frames, idx, _ = scene
    with pytest.raises(RuntimeError, match="99"):
        reconstruct(raw, frames, [0, 1, 2, 3, 4, 5, 6, 99], SCENE_COLOR, vision=None)


def test_report_is_json_serialisable(scene):
    raw, frames, idx, _ = scene
    _, report = reconstruct(raw, frames, idx, SCENE_COLOR, vision=None)
    _json.loads(_json.dumps(report))


def _fast_scene(tmp_path, report=None):
    paths = ScenePaths(tmp_path / "scene")
    paths.ensure()
    paths.ingest_meta.write_text(_json.dumps({"track": "fast", "keyframes": ["00001.jpg"]}))
    if report is not None:
        (paths.logs / "sensor_track.json").write_text(_json.dumps(report))
    return paths


def test_metric_factor_trusts_a_sensor_scaled_report(tmp_path):
    assert metric_factor(_fast_scene(tmp_path, {"scale_source": "sensor"})) == (1.0, "sensor")


def test_metric_factor_withholds_scale_when_the_report_says_unscaled(tmp_path):
    assert metric_factor(_fast_scene(tmp_path, {"scale_source": "unscaled"})) is None


def test_metric_factor_needs_a_report_on_the_fast_track(tmp_path):
    """Nothing writes a fast-track scene without running this stage any more, so a missing
    report means the stage did not finish rather than that another tool built the scene."""
    assert metric_factor(_fast_scene(tmp_path)) is None


def test_a_user_reference_still_wins(tmp_path):
    paths = _fast_scene(tmp_path, {"scale_source": "unscaled"})
    save_reference(ScaleReference(a=(0, 0, 0), b=(1, 0, 0), distance_m=2.0), paths.scale)
    assert metric_factor(paths) == (2.0, "user")


def test_write_reconstruction_clears_world_up(tmp_path):
    """Gravity belonged to the reconstruction that recorded it; left behind, a later
    vision-only run would fix its floor normal to ARKit's +Y in MapAnything's frame."""
    from PIL import Image
    paths = ScenePaths(tmp_path / "scene")
    paths.ensure()
    Image.new("RGB", (64, 48)).save(paths.frames / "00001.jpg")
    (paths.recon / "world_up.json").write_text("{}")

    write_reconstruction(Reconstruction(["00001.jpg"], np.eye(3)[None], np.eye(4)[None],
                                        np.zeros((1, 3), np.float32), np.zeros((1, 3), np.uint8)), paths)

    assert not (paths.recon / "world_up.json").exists()


def test_build_views_matches_the_model_view_geometry():
    """preprocess_input_views_for_inference rescales nothing and reads img.shape[-2:], so the
    depth and intrinsics must already sit on the model's own cover-and-crop grid."""
    c2w, K = _odometry_rows()
    h, w = MODEL_HW

    views = build_views(_image_views(), c2w, K, _depths(), CAPTURE)

    np.testing.assert_allclose(
        views[0]["intrinsics"][0], to_model_pixels(
            scale_intrinsics(K[0], CAPTURE, CAPTURE), CAPTURE, MODEL_HW), atol=1e-9)
    assert views[0]["depth_z"].shape == (1, h, w)


def test_sensor_keys_carry_a_batch_dimension():
    """load_images hands back img as (1, 3, H, W); the model reads the batch from it and
    indexes camera_poses as (B, 4, 4), so unbatched arrays break inside preprocessing."""
    c2w, K = _odometry_rows()

    view = build_views(_image_views(), c2w, K, _depths(), CAPTURE)[0]

    assert view["img"].shape[0] == 1
    assert view["intrinsics"].shape == (1, 3, 3)
    assert view["camera_poses"].shape == (1, 4, 4)
    assert view["depth_z"].shape[0] == 1
    assert view["is_metric_scale"].shape == (1,)


def test_cameras_below_the_geometry_are_refused():
    """The one check that can catch an inverted pose convention without a GPU: a phone is
    carried above the floor it measures. Reading odometry.csv as world-to-camera when it is
    camera-to-world places the measured points through the inverse rotation, and the cameras
    end up inside or under the room they recorded."""
    points = np.c_[np.zeros(100), np.linspace(0.0, 2.6, 100), np.zeros(100)]
    cameras = np.tile(np.eye(4), (8, 1, 1))
    cameras[:, 1, 3] = -1.5  # below everything they supposedly saw

    with pytest.raises(RuntimeError, match="pose convention"):
        _refuse_inverted_poses(points, cameras)


def test_a_normal_walking_height_is_accepted():
    points = np.c_[np.zeros(100), np.linspace(0.0, 2.6, 100), np.zeros(100)]
    cameras = np.tile(np.eye(4), (8, 1, 1))
    cameras[:, 1, 3] = 1.5
    _refuse_inverted_poses(points, cameras)  # must not raise


def test_exported_intrinsics_are_in_keyframe_pixels(scene, tmp_path):
    """Reconstruction.intrinsics is consumed in keyframe pixels - export.py reads each frame's
    own size beside them. odometry.csv quotes the capture, and ingest caps the long side at
    max_frame_side, so a capture wider than that arrives as smaller keyframes."""
    raw, frames, idx, _ = scene
    small = tmp_path / "small"
    small.mkdir()
    for frame in frames:
        image = cv2.imread(str(frame))
        cv2.imwrite(str(small / frame.name),
                    cv2.resize(image, (image.shape[1] // 2, image.shape[0] // 2)))
    shrunk = sorted(small.glob("*.jpg"))

    recon, _ = reconstruct(raw, shrunk, idx, SCENE_COLOR, vision=None)

    np.testing.assert_allclose(recon.intrinsics[0][0, 0], FOCAL / 2)
