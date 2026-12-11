"""Writes a synthetic tiered lecture hall as a scene folder, for testing multi-height navmeshes.

Everything is known exactly: 10 tiers of 0.15 m rise x 0.35 m tread between a front floor (y = 0)
and a back landing (y = 1.5 m), seat rows on both sides of a central aisle, and a 0.40 m stage that
is too tall to step onto. Units are metres and recon space is already upright (y up), so scale = 1.
`--flat` builds the same hall with every tier at floor level: the control a one-floor room must pass.

    python pipeline/scripts/make_stairs_scene.py [--flat]   # -> scenes/stairs-synth or scenes/flat-synth
    atomspace navmesh stairs-synth && atomspace bundle stairs-synth

The output is test data: scenes/*-synth/ is git-ignored.
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from atomspace.config import ScenePaths
from atomspace.reconstruct.export import write_ply
from atomspace.reconstruct.scale import ScaleReference, save_reference
from atomspace.splat.compress import ply_to_splat
from atomspace.splat.train import initial_gaussians, write_gaussians_ply

SPACING = 0.025
NOISE_M = 0.01  # MapAnything floors are about this rough
WIDTH, FRONT, TIERS, RISE, TREAD, LANDING = 6.0, 3.0, 10, 0.15, 0.35, 2.0
BACK = FRONT + TIERS * TREAD  # z where the landing starts
DEPTH = BACK + LANDING
AISLE = (2.4, 3.6)  # x range kept free of seats
STAGE = (0.3, 2.3, 0.5, 2.0, 0.4)  # x0, x1, z0, z1, height: above the climb limit, must block
EYE = 1.6


def floor_height(z: float, rise: float = RISE) -> float:
    if z < FRONT:
        return 0.0
    if z >= BACK:
        return TIERS * rise
    return rise * (int((z - FRONT) / TREAD) + 1)


def _rect(x0, x1, y0, y1, z0, z1, color) -> tuple[np.ndarray, np.ndarray]:
    """Points filling an axis-aligned box; a zero-size range makes it a flat face."""
    axes = [np.arange(lo, hi, SPACING) if hi > lo else np.array([lo]) for lo, hi in ((x0, x1), (y0, y1), (z0, z1))]
    points = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 3)
    return points, np.tile(color, (len(points), 1))


def hall(rise: float = RISE, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    top = TIERS * rise
    parts = [_rect(0, WIDTH, 0, 0, 0, FRONT, (150, 150, 150))]
    for k in range(TIERS):
        z0, y = FRONT + k * TREAD, (k + 1) * rise
        shade = (170, 160, 140) if k % 2 else (130, 125, 115)
        parts.append(_rect(0, WIDTH, y, y, z0, z0 + TREAD, shade))  # tread
        if rise:
            parts.append(_rect(0, WIDTH, y - rise, y, z0, z0, (90, 85, 80)))  # riser
        if k % 2:  # a seat row on every second tier, both sides of the aisle
            for x0, x1 in ((0.2, AISLE[0] - 0.2), (AISLE[1] + 0.2, WIDTH - 0.2)):
                parts.append(_rect(x0, x1, y + 0.2, y + 0.9, z0 + 0.1, z0 + 0.3, (60, 90, 170)))
    parts.append(_rect(0, WIDTH, top, top, BACK, DEPTH, (150, 150, 150)))

    x0, x1, z0, z1, h = STAGE
    parts.append(_rect(x0, x1, h, h, z0, z1, (150, 60, 50)))
    for face in ((x0, x1, 0, h, z0, z0), (x0, x1, 0, h, z1, z1), (x0, x0, 0, h, z0, z1), (x1, x1, 0, h, z0, z1)):
        parts.append(_rect(*face, (120, 45, 40)))

    wall = (200, 190, 170)
    height = top + 2.5
    parts += [_rect(0, WIDTH, 0, height, 0, 0, wall), _rect(0, WIDTH, 0, height, DEPTH, DEPTH, wall),
              _rect(0, 0, 0, height, 0, DEPTH, wall), _rect(WIDTH, WIDTH, 0, height, 0, DEPTH, wall)]

    points = np.vstack([p for p, _ in parts])
    colors = np.vstack([c for _, c in parts]).astype(np.uint8)
    points += np.random.default_rng(seed).normal(0, NOISE_M, points.shape)
    return points, colors


def walk(rise: float = RISE) -> np.ndarray:
    """(N, 4, 4) camera-to-world poses (OpenGL axes) up the aisle at eye height, facing up the steps."""
    rotation = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], float)  # columns: right, up, back
    poses = []
    for z in np.arange(1.0, DEPTH - 0.5, 0.25):
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = [WIDTH / 2, floor_height(z, rise) + EYE, z]
        poses.append(pose)
    return np.array(poses)


def main(root: Path, rise: float) -> None:
    paths = ScenePaths(root)
    paths.ensure()
    points, colors = hall(rise)
    write_ply(paths.dense_points, points, colors)

    poses = walk(rise)
    names = [f"{i:05d}.jpg" for i in range(len(poses))]
    frames = [{"file_path": f"../frames/{n}", "transform_matrix": p.tolist(), "fl_x": 500.0, "fl_y": 500.0,
               "cx": 360.0, "cy": 640.0, "w": 720, "h": 1280} for n, p in zip(names, poses)]
    paths.transforms.write_text(json.dumps({"camera_model": "OPENCV", "ply_file_path": "dense_points.ply",
                                            "frames": frames}, indent=2))
    paths.ingest_meta.write_text(json.dumps({"track": "fallback", "keyframes": names}, indent=2))
    save_reference(ScaleReference((0.0, 0.0, 0.0), (10.0, 0.0, 0.0), 10.0), paths.scale)

    gaussians = initial_gaussians(points, colors, max_points=len(points))
    gaussians["opacities"][:] = np.log(0.95 / 0.05)  # solid, not the faint training start
    with tempfile.TemporaryDirectory() as tmp:
        ply = Path(tmp) / "splat.ply"
        write_gaussians_ply(ply, gaussians)
        ply_to_splat(ply, paths.splat)
    print(f"{root}: {len(points):,} points, {len(poses)} cameras")


if __name__ == "__main__":
    flat = "--flat" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--flat"]
    default = Path(__file__).resolve().parents[2] / "scenes" / ("flat-synth" if flat else "stairs-synth")
    main(Path(args[0]) if args else default, 0.0 if flat else RISE)
