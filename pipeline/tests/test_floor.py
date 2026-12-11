import numpy as np

from atomspace.navmesh.floor import fit_floor, world_from_floor

Y = np.array([0.0, 1.0, 0.0])


def _room(rng, n_floor=5000, n_ceiling=3000, n_walls=0) -> np.ndarray:
    floor = np.c_[rng.uniform(-3, 3, n_floor), np.zeros(n_floor), rng.uniform(-3, 3, n_floor)]
    table = np.c_[rng.uniform(0, 1, 800), rng.uniform(0, 0.75, 800), rng.uniform(0, 1, 800)]
    ceiling = np.c_[rng.uniform(-3, 3, n_ceiling), np.full(n_ceiling, 2.6), rng.uniform(-3, 3, n_ceiling)]
    wall = np.c_[np.full(n_walls, 3.0), rng.uniform(0, 2.6, n_walls), rng.uniform(-3, 3, n_walls)]
    return np.vstack([floor, table, ceiling, wall])


def _random_rigid(rng) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = q, rng.normal(size=3)
    return t


def _floor_height_after_alignment(points, pose, hint=Y):
    moved = points @ pose[:3, :3].T + pose[:3, 3]
    aligned = world_from_floor(fit_floor(moved, pose[:3, :3] @ hint))
    assert np.isclose(np.linalg.det(aligned[:3, :3]), 1.0)
    return moved @ aligned[:3, :3].T + aligned[:3, 3]


def test_floor_is_found_under_tilted_room():
    rng = np.random.default_rng(0)
    restored = _floor_height_after_alignment(_room(rng), _random_rigid(rng))
    assert np.abs(restored[:5000, 1]).max() < 0.02
    assert np.allclose(restored[-3000:, 1], 2.6, atol=0.02)


def test_floor_beats_a_bigger_ceiling_and_wall():
    rng = np.random.default_rng(1)
    points = _room(rng, n_floor=2000, n_ceiling=6000, n_walls=8000)
    restored = _floor_height_after_alignment(points, _random_rigid(rng))
    assert np.abs(restored[:2000, 1]).max() < 0.02


def test_rough_up_hint_is_enough():
    # A walk that mostly faces one way leaves the mean camera up tilted towards that direction.
    rng = np.random.default_rng(2)
    tilted = np.array([np.sin(np.radians(35)), np.cos(np.radians(35)), 0.0])
    points = _room(rng, n_walls=6000)
    restored = _floor_height_after_alignment(points, _random_rigid(rng), hint=tilted)
    assert np.abs(restored[:5000, 1]).max() < 0.02


def _tiered_hall(rng, n=40_000) -> np.ndarray:
    """6 x 3 m front floor, then 10 tiers of 0.15 x 0.35 m up to a 2 m landing at 1.5 m, two walls."""
    def sheet(count, x, y, z):
        return np.c_[x(count), y(count), z(count)]
    u = lambda a, b: (lambda k: rng.uniform(a, b, k))
    c = lambda v: (lambda k: np.full(k, v))
    parts = [sheet(n, u(0, 6), c(0.0), u(0, 3)), sheet(n // 2, u(0, 6), c(1.5), u(6.5, 8.5))]
    for k in range(10):
        z0 = 3 + 0.35 * k
        parts.append(sheet(n // 10, u(0, 6), c(0.15 * (k + 1)), u(z0, z0 + 0.35)))
        parts.append(sheet(n // 20, u(0, 6), u(0.15 * k, 0.15 * (k + 1)), c(z0)))
    parts += [sheet(n, c(0.0), u(0, 4), u(0, 8.5)), sheet(n, u(0, 6), u(0, 4), c(8.5))]
    return np.vstack(parts)


def test_floor_of_a_tiered_hall_is_the_front_floor_not_the_slope_of_the_steps():
    # The step edges line up into a ~23° plane that once passed as the floor and tilted the whole scene.
    rng = np.random.default_rng(3)
    restored = _floor_height_after_alignment(_tiered_hall(rng), _random_rigid(rng))
    assert np.abs(restored[:40_000, 1]).max() < 0.02
    np.testing.assert_allclose(restored[40_000:60_000, 1], 1.5, atol=0.02)  # the landing stays level
