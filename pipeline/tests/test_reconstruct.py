import json

import numpy as np
import pytest
from PIL import Image

from atomspace.config import ScenePaths
from atomspace.reconstruct import mapanything_sfm
from atomspace.reconstruct.export import Reconstruction, read_ply, write_reconstruction
from atomspace.reconstruct.mapanything_sfm import overlapping_pairs, similarity, to_frame_pixels


def test_intrinsics_map_back_to_keyframe_pixels():
    # 1920x1080 -> 518x294: scaled by s = 294 / 1080 to cover, width 522.7 centre-cropped to 518.
    K = np.array([[300.0, 0, 259.0], [0, 300.0, 147.0], [0, 0, 1]])
    out = to_frame_pixels(K, (294, 518), (1920, 1080))
    s = 294 / 1080
    np.testing.assert_allclose(out[0, 0], 300 / s)
    np.testing.assert_allclose(out[:2, 2], [960.0, 540.0])
    # An off-centre principal point keeps its offset, scaled.
    K[0, 2] += 10
    np.testing.assert_allclose(to_frame_pixels(K, (294, 518), (1920, 1080))[0, 2], 960 + 10 / s)


def test_similarity_recovers_scale_rotation_shift():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(20, 3))
    a = 0.7
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    dst = 1.53 * src @ R.T + [1, -2, 3]
    s, R_, t = similarity(src, dst)
    np.testing.assert_allclose([s, *t], [1.53, 1, -2, 3], atol=1e-9)
    np.testing.assert_allclose(R_, R, atol=1e-9)


def _cameras(centres, looks):
    """c2w with each camera's third axis along `looks` (only that column matters to the pairing)."""
    c2w = np.tile(np.eye(4), (len(centres), 1, 1))
    c2w[:, :3, 3] = centres
    c2w[:, :3, 2] = looks
    return c2w


def test_overlapping_pairs_keeps_video_neighbours():
    # Five cameras in a line, all looking more than 60 degrees apart: only the video order pairs them.
    angles = np.arange(5) * np.radians(72)
    c2w = _cameras(np.c_[np.arange(5.0), np.zeros(5), np.zeros(5)], np.c_[np.cos(angles), np.zeros(5), np.sin(angles)])
    assert overlapping_pairs(c2w, sequential=2, neighbours=5) == [(i, j) for i in range(5) for j in (i + 1, i + 2) if j < 5]


def test_overlapping_pairs_joins_a_revisit_but_not_the_opposite_wall():
    # 0-2 walk along +x looking +z; 3 comes back to camera 0's spot looking +z too; 4 stands there looking -z.
    centres = np.array([[0, 0, 0], [5, 0, 0], [10, 0, 0], [0.2, 0, 0], [0.1, 0, 0]], float)
    looks = np.array([[0, 0, 1]] * 4 + [[0, 0, -1]], float)
    pairs = overlapping_pairs(_cameras(centres, looks), sequential=1, neighbours=1)
    assert (0, 3) in pairs  # the revisit, far apart in the video
    assert (0, 4) not in pairs and (3, 4) in pairs  # 3-4 only as video neighbours


def test_reconstruct_refuses_a_small_gpu(monkeypatch, tmp_path):
    monkeypatch.setattr(mapanything_sfm, "vram_gib", lambda: 3.7)
    with pytest.raises(RuntimeError, match="Kaggle T4"):
        mapanything_sfm.reconstruct([tmp_path / "00001.jpg"], tmp_path / "ba")


def test_write_reconstruction(tmp_path):
    paths = ScenePaths(tmp_path / "scene")
    paths.ensure()
    Image.new("RGB", (640, 360)).save(paths.frames / "00001.jpg")
    paths.scale.write_text("{}")
    paths.navmesh.write_text("{}")
    paths.pois.write_text('{"pois": ["hand-made"]}')

    c2w = np.eye(4)
    c2w[:3, 3] = [1, 2, 3]
    K = np.array([[500.0, 0, 320], [0, 500.0, 180], [0, 0, 1]])
    points = np.array([[0, 0, 1], [1, 2, 3.5]], np.float32)
    colors = np.array([[255, 0, 0], [0, 128, 255]], np.uint8)
    write_reconstruction(Reconstruction(["00001.jpg"], K[None], c2w[None], points, colors), paths)

    t = json.loads(paths.transforms.read_text())
    frame = t["frames"][0]
    assert (paths.recon / frame["file_path"]).resolve() == (paths.frames / "00001.jpg").resolve()
    assert (frame["w"], frame["h"], frame["fl_x"], frame["cx"]) == (640, 360, 500.0, 320.0)
    m = np.array(frame["transform_matrix"])
    np.testing.assert_allclose(m[:3, 3], [1, 2, 3])
    np.testing.assert_allclose(m[:3, :3], np.diag([1, -1, -1]))  # OpenGL camera axes
    assert t["ply_file_path"] == "dense_points.ply"

    data = paths.dense_points.read_bytes()
    header, body = data.split(b"end_header\n")
    assert b"element vertex 2" in header
    v = np.frombuffer(body, dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    np.testing.assert_array_equal(v["p"], points)
    np.testing.assert_array_equal(v["c"], colors)

    read_points, read_colors = read_ply(paths.dense_points)
    np.testing.assert_array_equal(read_points, points)
    np.testing.assert_array_equal(read_colors, colors)

    assert not paths.scale.exists()
    assert not paths.navmesh.exists()
    assert not paths.pois.exists()
    assert "hand-made" in paths.pois.with_name("pois.old.json").read_text()
