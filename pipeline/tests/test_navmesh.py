import json

import numpy as np

from atomspace import bundle, navmesh
from atomspace.config import NavmeshConfig, ScenePaths
from atomspace.navmesh.obstacles import occupancy_grid, tiered_grid
from atomspace.navmesh.polygonize import build_navmesh, safe_cells, walkable_mesh
from atomspace.reconstruct.export import write_ply
from atomspace.reconstruct.scale import ScaleReference, save_reference

CFG = NavmeshConfig(agent_radius_m=0.4)  # the room sizes below are written around this margin
STEP = 0.02


def _floor(x0, x1, z0, z1):
    x, z = np.meshgrid(np.arange(x0, x1, STEP), np.arange(z0, z1, STEP))
    return np.c_[x.ravel(), np.zeros(x.size), z.ravel()]


def _box(x0, x1, z0, z1, top=1.9):
    """Solid column from the floor up: a wall or a piece of furniture."""
    x, y, z = np.meshgrid(np.arange(x0, x1, STEP), np.arange(0.2, top, 0.1), np.arange(z0, z1, STEP))
    return np.c_[x.ravel(), y.ravel(), z.ravel()]


def _walled_room(*extra):
    walls = [_box(-0.1, 5.1, -0.1, 0), _box(-0.1, 5.1, 4, 4.1), _box(-0.1, 0, 0, 4), _box(5, 5.1, 0, 4)]
    return np.vstack([_floor(0, 5, 0, 4), *walls, *extra])


def _mesh(points):
    grid = occupancy_grid(points, CFG)
    return walkable_mesh(safe_cells(grid, CFG.agent_radius_m), grid)


def _area(vertices, triangles):
    a, b, c = (vertices[triangles[:, i]] for i in range(3))
    return np.abs(np.cross(b - a, c - a)[:, 1]).sum() / 2


def _inside(vertices, triangles, x, z):
    p = np.array([x, 0.0, z])
    for tri in triangles:
        a, b, c = vertices[tri]
        signs = [np.cross(q - o, p - o)[1] for o, q in ((a, b), (b, c), (c, a))]
        if all(s >= 0 for s in signs):
            return True
    return False


def _room_area_with_margin(m):
    """5 x 4 m room less a margin m, less the 1 m table grown by m (rounded corners)."""
    return (5 - 2 * m) * (4 - 2 * m) - ((1 + 2 * m) ** 2 - (4 - np.pi) * m**2)


def _assert_margin_is_tight(vertices, triangles):
    # Never closer than the agent radius; outlines through cell centres and grid snapping
    # may leave up to two cells more, on the safe side.
    assert _room_area_with_margin(0.5) < _area(vertices, triangles) < _room_area_with_margin(0.4)


def test_room_with_table_keeps_clear_of_everything():
    vertices, triangles = _mesh(_walled_room(_box(2, 3, 1.5, 2.5, top=0.8)))
    _assert_margin_is_tight(vertices, triangles)

    assert _inside(vertices, triangles, 1.0, 1.0)
    assert not _inside(vertices, triangles, 2.5, 2.0)  # on the table
    assert not _inside(vertices, triangles, 1.75, 2.0)  # 0.25 m from the table
    assert not _inside(vertices, triangles, 0.2, 2.0)  # 0.2 m from the wall
    assert not _inside(vertices, triangles, 2.5, 3.8)


def test_unobserved_floor_is_not_walkable():
    # Floor only seen in the left half; the right half is a hole in the capture.
    points = np.vstack([_floor(0, 2.5, 0, 4), _box(-0.1, 5.1, -0.1, 0), _box(-0.1, 5.1, 4, 4.1), _box(-0.1, 0, 0, 4)])
    vertices, triangles = _mesh(points)
    assert vertices[:, 0].max() < 2.5


def test_floor_under_the_walked_path_counts_even_if_never_seen():
    # A phone held ahead of the body leaves a hole in the floor exactly where its owner walked.
    x, z = np.meshgrid(np.arange(0, 5, STEP), np.arange(0, 4, STEP))
    keep = ~((np.abs(x - 2.5) < 1.2) & (np.abs(z - 2) < 1.0))
    floor = np.c_[x[keep], np.zeros(keep.sum()), z[keep]]
    walls = [_box(-0.1, 5.1, -0.1, 0), _box(-0.1, 5.1, 4, 4.1), _box(-0.1, 0, 0, 4), _box(5, 5.1, 0, 4)]
    vertices, triangles = _mesh(np.vstack([floor, *walls]))
    assert _inside(vertices, triangles, 2.5, 2.0)


def test_walked_cells_are_free_of_noise_and_connect_to_the_floor():
    # A strip the camera crossed joins two seen floors, past a smear of noise that reads as obstacle.
    floor = np.vstack([_floor(0, 2, 0, 4), _floor(3, 5, 0, 4)])
    smear = _box(2.0, 3.0, 1.8, 2.2, top=0.5)
    walls = [_box(-0.1, 5.1, -0.1, 0), _box(-0.1, 5.1, 4, 4.1), _box(-0.1, 0, 0, 4), _box(5, 5.1, 0, 4)]
    points = np.vstack([floor, smear, *walls])

    path = np.c_[np.linspace(1.5, 3.5, 30), np.full(30, 2.0)]
    grid = occupancy_grid(points, NavmeshConfig(walked_radius_m=0.6), walked_xz=path)
    vertices, triangles = walkable_mesh(safe_cells(grid, CFG.agent_radius_m), grid)
    assert _inside(vertices, triangles, 1.0, 2.0) and _inside(vertices, triangles, 4.0, 2.0)


def test_walk_between_keyframes_is_free_but_a_pose_jump_is_not():
    floor = np.vstack([_floor(0, 2, 0, 4), _floor(3, 5, 0, 4)])
    smear = _box(2.0, 3.0, 1.8, 2.2, top=0.5)
    walls = [_box(-0.1, 5.1, -0.1, 0), _box(-0.1, 5.1, 4, 4.1), _box(-0.1, 0, 0, 4), _box(5, 5.1, 0, 4)]
    points = np.vstack([floor, smear, *walls])
    cfg = NavmeshConfig(walked_radius_m=0.6)

    def crossed(path):
        grid = occupancy_grid(points, cfg, walked_xz=np.array(path, float))
        return _inside(*walkable_mesh(safe_cells(grid, CFG.agent_radius_m), grid), 2.5, 2.0)

    assert crossed([[1.6, 2.0], [3.4, 2.0]])  # two keyframes 1.8 m apart, either side of the smear
    assert not crossed([[0.5, 2.0], [4.5, 2.0]])  # 4 m in one step: a glitch, not a walk


def test_stray_points_do_not_block_the_floor():
    stray = np.array([[2.5, 1.0, 2.0], [2.5, 1.1, 2.0]])
    vertices, triangles = _mesh(_walled_room(stray))
    assert _inside(vertices, triangles, 2.5, 2.0)


def test_a_lone_sliver_does_not_block_but_a_thin_post_does():
    sliver = np.c_[np.full(6, 2.51), np.linspace(0.38, 0.40, 6), np.full(6, 1.01)]  # e.g. a seat edge
    post = _box(3.5, 3.65, 2.5, 2.65)  # 15 cm square
    vertices, triangles = _mesh(_walled_room(sliver, post))
    assert _inside(vertices, triangles, 2.51, 1.01)
    assert not _inside(vertices, triangles, 3.57, 2.57)


def _two_rooms(gap):
    """Rooms joined through a wall at x = 3, with an opening `gap` meters wide around z = 2."""
    wall = [_box(3, 3.1, 0, 2 - gap / 2), _box(3, 3.1, 2 + gap / 2, 4)]
    bigger = _floor(3, 8, 0, 4)
    outer = [_box(-0.1, 8.1, -0.1, 0), _box(-0.1, 8.1, 4, 4.1), _box(-0.1, 0, 0, 4), _box(8, 8.1, 0, 4)]
    return np.vstack([_floor(0, 3, 0, 4), bigger, *wall, *outer])


def test_doorway_wider_than_the_agent_joins_rooms():
    vertices, triangles = _mesh(_two_rooms(gap=1.2))
    assert _inside(vertices, triangles, 1.5, 2.0) and _inside(vertices, triangles, 6.0, 2.0)


def test_doorway_narrower_than_the_agent_keeps_the_larger_room_only():
    vertices, triangles = _mesh(_two_rooms(gap=0.6))
    assert _inside(vertices, triangles, 6.0, 2.0)
    assert not _inside(vertices, triangles, 1.5, 2.0)


def test_the_walked_room_wins_over_a_larger_one():
    grid = occupancy_grid(_two_rooms(gap=0.6), CFG)
    walked = np.array([[1.0, 2.0], [1.5, 2.0]])
    vertices, triangles = walkable_mesh(safe_cells(grid, CFG.agent_radius_m, walked), grid)
    assert _inside(vertices, triangles, 1.5, 2.0)
    assert not _inside(vertices, triangles, 6.0, 2.0)


def test_navmesh_topology():
    vertices, triangles = _mesh(_walled_room(_box(2, 3, 1.5, 2.5)))
    mesh = build_navmesh(vertices, triangles, CFG)
    polygons = mesh["polygons"]

    # Counter-clockwise from above (+Y): the face normal points up.
    for poly in polygons:
        a, b, c = np.array(mesh["vertices"])[poly["v"]]
        assert np.cross(b - a, c - a)[1] > 0

    # Neighbours agree in both directions, and across a shared edge.
    for index, poly in enumerate(polygons):
        for i, other in enumerate(poly["n"]):
            if other == -1:
                continue
            assert index in polygons[other]["n"]
            assert {poly["v"][i], poly["v"][(i + 1) % 3]} <= set(polygons[other]["v"])
    assert any(-1 in p["n"] for p in polygons)


def test_unscaled_bundle_stands_upright_around_the_first_camera(tmp_path):
    paths = ScenePaths(tmp_path / "scene")
    paths.ensure()
    q, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    camera = np.eye(4)
    camera[:3, :3] = q
    camera[:3, 3] = [1.0, 2.0, 3.0]
    paths.transforms.write_text(json.dumps({"frames": [{"transform_matrix": camera.tolist()}]}))
    paths.ingest_meta.write_text(json.dumps({"track": "fallback", "keyframes": ["00001.jpg"]}))

    bundle.run(paths)

    manifest = json.loads(paths.manifest.read_text())
    assert manifest["scale"]["source"] == "unscaled"
    world_from_recon = np.array(manifest["world_from_recon"]).reshape(4, 4).T
    np.testing.assert_allclose(world_from_recon @ camera[:, 3], [0, 0, 0, 1], atol=1e-9)
    np.testing.assert_allclose(world_from_recon[:3, :3] @ q[:, 1], [0, 1, 0], atol=1e-9)
    np.testing.assert_allclose(np.linalg.det(world_from_recon[:3, :3]), 1.0)


def _tilted_scene(paths):
    """A half-size, tilted reconstruction of the walled room with a table, scale set to 2 m."""
    paths.ensure()
    world_points = _walled_room(_box(2, 3, 1.5, 2.5))

    q, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    offset = np.array([1.0, -2.0, 0.5])
    recon_points = (world_points @ q.T) * 0.5 + offset

    write_ply(paths.dense_points, recon_points.astype(np.float32), np.zeros((len(recon_points), 3), np.uint8))
    camera = np.eye(4)
    camera[:3, :3] = q
    paths.transforms.write_text(json.dumps({"frames": [{"transform_matrix": camera.tolist()}]}))
    paths.ingest_meta.write_text(json.dumps({"track": "fallback", "keyframes": ["00001.jpg"]}))
    save_reference(ScaleReference((0, 0, 0), (1, 0, 0), 2.0), paths.scale)
    return recon_points


def _world_from_recon(paths):
    return np.array(json.loads(paths.world.read_text())["world_from_recon"]).reshape(4, 4).T


def test_pois_follow_a_scale_correction(tmp_path):
    paths = ScenePaths(tmp_path / "scene")
    recon_points = _tilted_scene(paths)
    navmesh.run(paths, CFG)
    corner = np.append(recon_points[-1], 1.0)  # a table point
    at = (_world_from_recon(paths) @ corner)[:3].tolist()
    poi = {"id": "t", "name": "Table", "position": at, "view": {"position": at, "target": at}, "source": "manual"}
    paths.pois.write_text(json.dumps({"format_version": 1, "pois": [poi]}))

    save_reference(ScaleReference((0, 0, 0), (1, 0, 0), 2.1), paths.scale)
    navmesh.run(paths, CFG)

    expected = (_world_from_recon(paths) @ corner)[:3]
    moved = json.loads(paths.pois.read_text())["pois"][0]
    for p in (moved["position"], moved["view"]["position"], moved["view"]["target"]):
        np.testing.assert_allclose(p, expected, atol=1e-6)
    assert not np.allclose(expected, at)  # the frame really did change


def test_run_end_to_end_from_recon_space(tmp_path):
    """A half-size, tilted reconstruction comes out as a metric, floor-aligned, valid bundle."""
    paths = ScenePaths(tmp_path / "scene")
    recon_points = _tilted_scene(paths)

    navmesh.run(paths, CFG)
    bundle.run(paths)

    manifest = json.loads(paths.manifest.read_text())
    assert manifest["files"]["navmesh"] == "navmesh.json"
    assert manifest["scale"]["factor"] == 2.0
    assert manifest["topview"]["file"] == "topview.png" and paths.topview.exists()

    world_from_recon = np.array(manifest["world_from_recon"]).reshape(4, 4).T
    homogeneous = np.c_[recon_points, np.ones(len(recon_points))]
    aligned = (world_from_recon @ homogeneous.T).T[:, :3]
    floor_height = aligned[: 250 * 200, 1]
    assert np.abs(floor_height).max() < 0.02
    np.testing.assert_allclose(np.ptp(aligned[:, 1]), 1.9, atol=0.1)  # metric again

    mesh = json.loads(paths.navmesh.read_text())
    vertices = np.array(mesh["vertices"])
    assert np.all(vertices[:, 1] == 0)
    assert "floor" not in mesh and not paths.floor.exists()  # flat: today's grid, no height map
    triangles = np.array([p["v"] for p in mesh["polygons"]])
    _assert_margin_is_tight(vertices, triangles)



def test_topview_colours_floor_furniture_and_walls_by_height():
    from atomspace.navmesh.topview import CELL_M, FLOOR, FURNITURE, WALL, render_topview

    room = np.vstack([
        _floor(0, 4, 0, 3),
        _box(1.5, 2.5, 1, 2, top=0.8),  # a desk in the middle
        _box(0, 4, 0, 0.1, top=2.1),  # a wall along the near edge, under a 2.8 m ceiling
        _floor(0, 4, 0, 3) + [0, 2.8, 0],  # the ceiling: must not paint over everything
    ])

    image, (min_x, min_z, _, _) = render_topview(room)

    def at(x, z):
        return tuple(image[int((z - min_z) / CELL_M), int((x - min_x) / CELL_M)])

    assert at(2.0, 1.5) == FURNITURE
    assert at(0.7, 2.5) == FLOOR
    assert at(2.0, 0.05) == WALL


def test_topview_ignores_specks_and_leaves_the_outside_clear():
    from atomspace.navmesh.topview import CELL_M, FLOOR, NOTHING, render_topview

    floor = np.vstack([_floor(0, 2, 0, 1), _floor(2.5, 4, 0, 1)])  # two patches with a 0.5 m gap
    speck = np.array([[1.0, 0.9, 0.5]] * 2)  # a couple of floating points: haze, not furniture

    image, (min_x, min_z, _, _) = render_topview(np.vstack([floor, speck]))

    row = int((0.5 - min_z) / CELL_M)
    assert tuple(image[row, int((1.0 - min_x) / CELL_M)]) == FLOOR
    assert tuple(image[row, int((2.25 - min_x) / CELL_M)]) == NOTHING


def test_topview_fills_unseen_floor_inside_the_room():
    from atomspace.navmesh.topview import CELL_M, FLOOR, NOTHING, render_topview

    room = np.vstack([_box(-0.1, 4.1, -0.1, 0, top=2.1), _box(-0.1, 4.1, 3, 3.1, top=2.1),
                      _box(-0.1, 0, 0, 3, top=2.1), _box(4, 4.1, 0, 3, top=2.1),
                      _floor(0, 4, 0, 1)])  # the far two metres of floor were never seen

    image, (min_x, min_z, _, _) = render_topview(room)

    assert tuple(image[int((2.0 - min_z) / CELL_M), int((2.0 - min_x) / CELL_M)]) == FLOOR
    assert tuple(image[0, 0]) in (NOTHING, (190, 198, 208, 255))  # a corner is wall or outside, never filled


RISE, TREAD = 0.15, 0.35
LANDING_Y = 4 * RISE


def _stairs_room():
    """Front floor (z 0-2), 4 steps of 0.15 x 0.35 m up to a landing at 0.6 m (z 3.4-5), walls, and a
    0.4 m platform on the front floor (top only, as a capture would see it): too tall to step onto."""
    parts = [_floor(0, 4, 0, 2), _floor(0, 4, 3.4, 5) + [0, LANDING_Y, 0], _floor(0.5, 1.5, 0.5, 1.5) + [0, 0.4, 0]]
    for k in range(4):
        z0, y = 2 + TREAD * k, RISE * (k + 1)
        parts.append(_floor(0, 4, z0, z0 + TREAD) + [0, y, 0])
        x, rise = np.meshgrid(np.arange(0, 4, STEP), np.arange(y - RISE, y, STEP))
        parts.append(np.c_[x.ravel(), rise.ravel(), np.full(x.size, z0)])
    walls = [_box(-0.1, 4.1, -0.1, 0, 2.5), _box(-0.1, 4.1, 5, 5.1, 2.5), _box(-0.1, 0, 0, 5, 2.5), _box(4, 4.1, 0, 5, 2.5)]
    return np.vstack(parts + walls)


WALK = np.c_[np.full(17, 2.0), np.linspace(0.5, 4.5, 17)]


def _floor_at(grid, x, z):
    return grid.floor_height[int((z - grid.origin_xz[1]) / grid.cell_size_m), int((x - grid.origin_xz[0]) / grid.cell_size_m)]


def test_tiered_grid_follows_each_step_and_blocks_a_tall_one():
    grid = tiered_grid(_stairs_room(), CFG, WALK)
    assert abs(_floor_at(grid, 2, 1)) < 0.01
    for k in range(4):
        assert abs(_floor_at(grid, 2, 2 + TREAD * (k + 0.5)) - RISE * (k + 1)) < 0.01
    assert abs(_floor_at(grid, 2, 4.5) - LANDING_Y) < 0.01

    vertices, triangles = walkable_mesh(safe_cells(grid, CFG.agent_radius_m), grid)
    for z in (1.0, 2 + TREAD * 2.5, 4.5):  # front floor, a step, the landing: one connected walk
        assert _inside(vertices, triangles, 2.0, z)
    assert not _inside(vertices, triangles, 1.0, 1.0)  # the 0.4 m platform
    assert np.isclose(vertices[:, 1].max(), LANDING_Y, atol=0.01)


def test_flat_grid_still_walls_off_the_steps():
    # Flat rooms keep today's grid, which measures from y = 0: there the steps are obstacles.
    vertices, triangles = _mesh(_stairs_room())
    assert not _inside(vertices, triangles, 2.0, 4.5)


def _stairs_scene(paths):
    paths.ensure()
    points = _stairs_room()
    write_ply(paths.dense_points, points.astype(np.float32), np.zeros((len(points), 3), np.uint8))
    frames = []
    for x, z in WALK:
        camera = np.eye(4)
        camera[:3, 3] = [x, (0 if z < 2 else min(LANDING_Y, RISE * (int((z - 2) / TREAD) + 1))) + 1.6, z]
        frames.append({"transform_matrix": camera.tolist()})
    paths.transforms.write_text(json.dumps({"frames": frames}))
    paths.ingest_meta.write_text(json.dumps({"track": "fallback", "keyframes": [f"{i:05d}.jpg" for i in range(len(WALK))]}))
    save_reference(ScaleReference((0, 0, 0), (1, 0, 0), 1.0), paths.scale)


def test_run_detects_steps_and_writes_floor_heights(tmp_path):
    paths = ScenePaths(tmp_path / "stairs")
    _stairs_scene(paths)
    navmesh.run(paths, CFG)
    bundle.run(paths)

    mesh = json.loads(paths.navmesh.read_text())
    floor = mesh["floor"]
    raw = np.fromfile(paths.bundle / floor["file"], "<i2")
    heights = raw.reshape(floor["height"], floor["width"]) / 100

    world = _world_from_recon(paths)
    def height(x, z):
        wx, _, wz, _ = world @ [x, 0, z, 1]
        return heights[int((wz - floor["origin_xz"][1]) / floor["cell_m"]), int((wx - floor["origin_xz"][0]) / floor["cell_m"])]
    # Within 1 cm: the floor fit's 5 cm band also takes in the foot of the first riser and tilts ~0.1°.
    np.testing.assert_allclose([height(2, 1), height(2, 2 + TREAD * 1.5), height(2, 4.5)], [0, 2 * RISE, LANDING_Y], atol=0.01)


def test_flat_flag_overrides_detection(tmp_path):
    paths = ScenePaths(tmp_path / "stairs")
    _stairs_scene(paths)
    navmesh.run(paths, CFG, floors="flat")
    assert "floor" not in json.loads(paths.navmesh.read_text()) and not paths.floor.exists()


def test_tiered_grid_keeps_the_height_of_small_house_stair_treads():
    # 0.5 m wide, 0.25 m deep: only about thirty cells of each tread are level.
    parts = [_floor(0, 2, 0, 2)]
    for k in range(4):
        parts.append(_floor(0.75, 1.25, 2 + 0.25 * k, 2.25 + 0.25 * k) + [0, 0.18 * (k + 1), 0])
    grid = tiered_grid(np.vstack(parts), CFG)
    for k in range(4):
        assert abs(_floor_at(grid, 1, 2.125 + 0.25 * k) - 0.18 * (k + 1)) < 0.02
