import argparse
from pathlib import Path

from . import bundle, ingest, navmesh, reconstruct, splat
from .config import PROFILES, NavmeshConfig, ScenePaths
from .gpu import resolve_profile
from .reconstruct.scale import ScaleReference, metric_factor, save_reference


def _paths(args: argparse.Namespace) -> ScenePaths:
    return ScenePaths(Path(args.scenes_root) / args.scene)


def cmd_run(args: argparse.Namespace) -> None:
    paths = _paths(args)
    profile = resolve_profile(args.profile)
    print(f"Profile: {profile.name}")
    ingest.run(Path(args.video), paths, profile.max_keyframes)
    reconstruct.run(paths, pose_pairs=args.pose_pairs)
    splat.run(paths, profile, args.skip_bad_views)
    if metric_factor(paths) is not None:
        navmesh.run(paths)
    else:
        print(
            "Skipping navmesh: no metric scale yet. Set it with the viewer's scale tool "
            f"or `atomspace scale {args.scene} ...`, then run `atomspace navmesh` and `atomspace bundle`."
        )
    bundle.run(paths)


def cmd_ingest(args: argparse.Namespace) -> None:
    ingest.run(Path(args.video), _paths(args), resolve_profile(args.profile).max_keyframes)


def cmd_reconstruct(args: argparse.Namespace) -> None:
    reconstruct.run(_paths(args), pose_pairs=args.pose_pairs)


def cmd_splat(args: argparse.Namespace) -> None:
    splat.run(_paths(args), resolve_profile(args.profile), args.skip_bad_views)


def cmd_scale(args: argparse.Namespace) -> None:
    ref = ScaleReference(a=tuple(args.a), b=tuple(args.b), distance_m=args.distance)
    save_reference(ref, _paths(args).scale)
    print(f"Scale factor {ref.factor():.4f} saved.")
    print(f"Next: atomspace navmesh {args.scene} && atomspace bundle {args.scene}")


def cmd_navmesh(args: argparse.Namespace) -> None:
    cfg = NavmeshConfig() if args.max_walk_step is None else NavmeshConfig(max_walk_step_m=args.max_walk_step)
    navmesh.run(_paths(args), cfg, floors=args.floors)


def cmd_bundle(args: argparse.Namespace) -> None:
    bundle.run(_paths(args))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="atomspace", description="Video to 3D indoor scene bundle.")
    parser.add_argument("--scenes-root", default="scenes", help="folder holding one subfolder per scene")
    parser.add_argument("--profile", choices=sorted(PROFILES), help="override the auto-detected VRAM profile")
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, fn, help: str, video: bool = False) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help)
        p.add_argument("scene", help="scene name (folder under --scenes-root)")
        if video:
            p.add_argument("video", help="path to the captured .mp4/.mov")
        p.set_defaults(fn=fn)
        return p

    pose_pairs_help = ("bundle adjustment matches only views whose MapAnything poses overlap (video neighbours + "
                       "nearby cameras looking the same way) instead of every pair: faster; default is every pair")
    skip_help = "train without the views bundle adjustment couldn't hold or moved far more than the rest"
    p = add("run", cmd_run, "full pipeline: ingest -> reconstruct -> splat -> navmesh -> bundle", video=True)
    p.add_argument("--pose-pairs", action="store_true", help=pose_pairs_help)
    p.add_argument("--skip-bad-views", action="store_true", help=skip_help)
    add("ingest", cmd_ingest, "slice frames, drop blurry/duplicate ones", video=True)
    p = add("reconstruct", cmd_reconstruct, "camera poses + dense points (GPU)")
    p.add_argument("--pose-pairs", action="store_true", help=pose_pairs_help)
    p = add("splat", cmd_splat, "train 3D Gaussian splat (GPU)")
    p.add_argument("--skip-bad-views", action="store_true", help=skip_help)
    p = add("scale", cmd_scale, "set metric scale from two points and their real distance")
    p.add_argument("--a", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"), help="point A, recon space")
    p.add_argument("--b", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"), help="point B, recon space")
    p.add_argument("--distance", type=float, required=True, help="real distance between A and B in meters")
    p = add("navmesh", cmd_navmesh, "carve walkable navmesh (needs metric scale)")
    p.add_argument("--max-walk-step", type=float, metavar="M",
                   help="treat camera gaps up to M meters as walked (default 2.0; sparse keyframes need more)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--flat", dest="floors", action="store_const", const="flat", help="one flat floor (skip detection)")
    mode.add_argument("--multi-level", dest="floors", action="store_const", const="multi",
                      help="steps or tiers: follow each floor height (skip detection)")
    add("bundle", cmd_bundle, "write manifest and validate the scene bundle")

    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
