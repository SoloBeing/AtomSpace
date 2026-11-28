import numpy as np
import pytest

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
        assert view["depth_z"].shape == (h, w)
        assert view["intrinsics"].shape == (3, 3)


def test_intrinsics_are_rescaled_from_capture_to_model_pixels():
    c2w, K = _odometry_rows()
    h, w = MODEL_HW

    view = build_views(_image_views(), c2w, K, _depths(), CAPTURE)[0]

    np.testing.assert_allclose(view["intrinsics"][0, 0], 1500.0 * w / CAPTURE[0])
    np.testing.assert_allclose(view["intrinsics"][1, 1], 1500.0 * h / CAPTURE[1])
    np.testing.assert_allclose(view["intrinsics"][0, 2], (940.0 + 0.5) * w / CAPTURE[0] - 0.5)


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
