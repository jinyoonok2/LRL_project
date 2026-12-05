"""Preview a failed-state seed or generate a separate recovery dataset on GPU."""

import argparse
import json
import os
from pathlib import Path

from .source import RecoverySeed, check_split_provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-h5", type=Path)
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--episode", type=int)
    parser.add_argument("--traj-key", default="traj_0")
    parser.add_argument("--source-episode-h5", type=Path)
    parser.add_argument("--frame", type=int, help="Manually reviewed failure-state frame; otherwise detect a failed-close candidate")
    parser.add_argument("--confirm-frames", type=int, default=5)
    parser.add_argument("--max-handle-distance", type=float, default=0.35)
    parser.add_argument("--purpose", choices=["inspect", "train", "val"], default="inspect")
    parser.add_argument("--allowed-source-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--snapshot", type=Path, help="Full PhysicsSnapshot saved at this exact source/frame")
    parser.add_argument("--allow-reconstruction", action="store_true")
    parser.add_argument("--run", action="store_true", help="Execute GPU recovery; default only previews the source")
    parser.add_argument("--restore-only", action="store_true", help="GPU state restoration smoke check without motion planning")
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--release-steps", type=int, default=5)
    parser.add_argument("--pregrasp-distance", type=float, default=-0.18)
    parser.add_argument("--min-grasp-frames", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.attempts, args.max_steps, args.release_steps, args.min_grasp_frames) < 1:
        parser.error("Attempt, step, release, and grasp budgets must be positive")
    if args.restore_only and not args.run:
        parser.error("--restore-only requires --run")
    path = args.source_h5
    provenance = args.source_episode_h5
    if args.manifest:
        if args.episode is None:
            parser.error("--manifest requires --episode")
        rows = json.loads(args.manifest.read_text())
        matches = [r for r in rows if r["index"] == args.episode]
        if len(matches) != 1:
            parser.error("Episode is absent or ambiguous in manifest")
        row = matches[0]
        path = Path(row["model_h5"])
        provenance = Path(row["source"]["h5_file"])
        args.traj_key = "traj_0"  # Model rollout's sole output trajectory.
    elif args.episode is not None:
        parser.error("--episode requires --manifest")
    seed = RecoverySeed.load(path, args.traj_key, args.frame, args.confirm_frames, args.max_handle_distance)
    check_split_provenance(args.purpose, provenance, args.allowed_source_root)
    if not args.run:
        print(json.dumps({**seed.summary(), "purpose": args.purpose,
                         "source_episode_h5": str(provenance) if provenance else None,
                         "requires_gpu": True, "legacy_reconstruction_requires_opt_in": args.snapshot is None}, indent=2))
        return
    if args.output is None:
        parser.error("--run requires a new --output directory")
    if not args.snapshot and not args.allow_reconstruction:
        parser.error("Legacy H5 recovery requires --allow-reconstruction or an exact --snapshot")
    project = Path(__file__).resolve().parents[2]
    os.environ.setdefault("MLSPACES_ASSETS_DIR", str(project / "molmospaces/assets"))
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    print(json.dumps({"selected_seed": seed.summary(), "purpose": args.purpose}), flush=True)
    from .runtime import run_recovery
    report = run_recovery(seed, args, provenance)
    print(json.dumps(report, indent=2))
    if report["status"] not in {"accepted", "restoration_verified"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
