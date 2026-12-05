"""Filter rollout manifests and collect isolated cuRobo recovery continuations.

Selection is CPU-only. Each GPU recovery runs in its own process so simulator
or planner failures cannot contaminate the next episode.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np

from .source import RecoverySeed, check_split_provenance, grasp_mask


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def select_cases(manifests, purpose="inspect", allowed_root=None,
                 min_grasp_frames=30, confirm_frames=5, max_distance=0.35):
    """Choose one pre-success failed-close state per deficient model rollout."""
    if min_grasp_frames < 1 or confirm_frames < 1 or max_distance <= 0:
        raise ValueError("Positive grasp, confirmation and distance thresholds required")
    if purpose != "inspect":
        if allowed_root is None or Path(allowed_root).name != purpose:
            raise ValueError("A matching train/ or val/ source partition is required")
    plan = {"schema_version": 1, "purpose": purpose,
            "allowed_source_root": str(Path(allowed_root).resolve()) if allowed_root else None,
            "selection": {"min_grasp_frames": min_grasp_frames,
                          "confirm_frames": confirm_frames, "max_handle_distance": max_distance},
            "cases": [], "skipped": []}
    seen = set()
    for manifest in manifests:
        manifest = Path(manifest).resolve()
        rows = json.loads(manifest.read_text())
        if not isinstance(rows, list):
            raise ValueError(f"Expected a list of rollout rows: {manifest}")
        for row in rows:
            context = {"manifest": str(manifest), "episode": row.get("index")}
            try:
                path = Path(row["model_h5"]).resolve()
                original = Path(row["source"]["h5_file"]).resolve()
                check_split_provenance(purpose, original, allowed_root)
                if path in seen:
                    raise ValueError("Duplicate model rollout")
                seen.add(path)
                with h5py.File(path) as data:
                    trajectory = data["traj_0"]
                    opening = bool(np.asarray(trajectory["success"]).any())
                    grasp_frames = int(grasp_mask(trajectory).sum())
                if opening and grasp_frames >= min_grasp_frames:
                    raise ValueError("Already opened with qualifying recorded grasp")
                seed = RecoverySeed.load(path, confirm_frames=confirm_frames, max_distance=max_distance)
                plan["cases"].append({**context, **seed.summary(),
                    "source_episode_h5": str(original), "original_opening_success": opening,
                    "original_grasp_frames": grasp_frames})
            except (KeyError, ValueError, OSError, TypeError) as exc:
                plan["skipped"].append({**context, "reason": f"{type(exc).__name__}: {exc}"})
    return plan


def build_index(dataset):
    """Index published H5s only, using the existing loader's relative paths."""
    dataset = Path(dataset)
    index = {}
    for path in sorted(dataset.glob("house_*/*.h5")):
        with h5py.File(path) as data:
            keys = sorted(k for k in data if k.startswith("traj_"))
            mask = np.asarray(data["valid_traj_mask"], dtype=bool).reshape(-1)
            if len(mask) != len(keys):
                raise ValueError(f"Invalid trajectory mask: {path}")
            valid = {k: len(data[k]["success"]) for k, keep in zip(keys, mask) if keep}
            if valid:
                index.setdefault(path.parent.name, {})[str(path.relative_to(dataset))] = valid
    write_json(dataset / "valid_trajectory_index.json", index)
    return sum(len(v) for house in index.values() for v in house.values())


def run_batch(args):
    from .export import publish_recovery

    plan = json.loads(args.plan.read_text())
    if plan.get("schema_version") != 1:
        raise ValueError("Unsupported recovery plan schema")
    purpose = plan["purpose"]
    if purpose not in {"inspect", "train", "val"}:
        raise ValueError("Invalid dataset purpose")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    # Exclusive lock prevents simultaneous collectors from corrupting reports/indexes.
    lock = root / ".batch.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    try:
        settings = {"plan": plan, "attempts": args.attempts, "max_steps": args.max_steps,
                    "release_steps": args.release_steps, "pregrasp_distance": args.pregrasp_distance,
                    "seed": args.seed, "allow_reconstruction": args.allow_reconstruction}
        fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
        config_path = root / "batch_config.json"
        if config_path.exists():
            if not args.resume or json.loads(config_path.read_text())["fingerprint"] != fingerprint:
                raise ValueError("Existing output requires --resume with the same plan and settings")
        else:
            if any(p != lock for p in root.iterdir()):
                raise ValueError("New batch output must be empty")
            write_json(config_path, {"fingerprint": fingerprint, **settings})
        report_path = root / "batch_report.json"
        report = json.loads(report_path.read_text()) if report_path.exists() else {"purpose": purpose, "cases": {}}
        destination = root / ("inspection/accepted" if purpose == "inspect" else f"dataset/{purpose}")
        cases = plan["cases"][:args.limit] if args.limit is not None else plan["cases"]
        for case in cases:
            identifier = case["seed_id"]
            # Always recheck split provenance and recorded state, including resumed cases.
            provenance = Path(case["source_episode_h5"])
            check_split_provenance(purpose, provenance, plan["allowed_source_root"])
            seed = RecoverySeed.load(case["source_h5"], case["traj_key"], case["frame"])
            if seed.identifier != identifier:
                raise ValueError("Plan seed identity no longer matches source")
            if identifier in report["cases"]:
                continue
            run_root = root / "runs" / identifier
            child_report = run_root / "attempts" / identifier / "recovery_report.json"
            # A completed child can be recovered after parent interruption, without rerunning physics.
            if not child_report.exists() or json.loads(child_report.read_text())["status"] == "running":
                if run_root.exists():
                    raise ValueError(f"Interrupted child requires a new output or manual review: {run_root}")
                logs = root / "logs"
                logs.mkdir(exist_ok=True)
                command = [sys.executable, "-u", "-m", "lrl_molmospaces_extensions.recovery",
                    "--source-h5", str(seed.h5_path), "--traj-key", seed.traj_key,
                    "--frame", str(seed.frame), "--source-episode-h5", str(provenance),
                    "--purpose", purpose, "--output", str(run_root), "--run",
                    "--attempts", str(args.attempts), "--max-steps", str(args.max_steps),
                    "--release-steps", str(args.release_steps), "--pregrasp-distance", str(args.pregrasp_distance),
                    "--min-grasp-frames", str(plan["selection"]["min_grasp_frames"]), "--seed", str(args.seed)]
                if plan["allowed_source_root"]:
                    command += ["--allowed-source-root", plan["allowed_source_root"]]
                if args.allow_reconstruction:
                    command.append("--allow-reconstruction")
                print(f"Recovering {identifier}, house {seed.house}, frame {seed.frame}", flush=True)
                with (logs / f"{identifier}.log").open("w") as log:
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
                exit_code = result.returncode
            else:
                exit_code = None
            entry = {"seed": case, "process_exit": exit_code, "status": "error", "accepted": False}
            try:
                child = json.loads(child_report.read_text())
                entry["status"] = child["status"]
                accepted = next((r for r in child["attempts"] if r.get("accepted")), None)
                if accepted:
                    source = Path(accepted["accepted_h5"])
                    target = destination / f"house_{seed.house}"
                    target.mkdir(parents=True, exist_ok=True)
                    output = target / source.name
                    if output.exists():
                        # Interrupted publish: existing record must be exactly this accepted H5.
                        if output.read_bytes() != source.read_bytes():
                            raise ValueError("Conflicting previously published recovery")
                    else:
                        output = publish_recovery(source.parent, target, source)
                    entry.update(accepted=True, accepted_h5=str(output),
                                 opening_success=accepted["opening_success"], grasp_frames=accepted["grasp_frames"])
            except (OSError, ValueError, KeyError, StopIteration) as exc:
                entry.update(status="error", error=f"{type(exc).__name__}: {exc}")
            report["cases"][identifier] = entry
            report["accepted_trajectories"] = build_index(destination)
            write_json(report_path, report)
            print(json.dumps({"seed_id": identifier, "status": entry["status"], "accepted": entry["accepted"]}), flush=True)
        report["accepted_trajectories"] = build_index(destination)
        report["selected_cases"] = len(plan["cases"])
        report["processed_cases"] = len(report["cases"])
        write_json(report_path, report)
        return report
    finally:
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    select = commands.add_parser("select", help="CPU-only filtering; no simulator or GPU job")
    select.add_argument("--manifest", type=Path, action="append", required=True)
    select.add_argument("--plan", type=Path, required=True)
    select.add_argument("--purpose", choices=["inspect", "train", "val"], default="inspect")
    select.add_argument("--allowed-source-root", type=Path)
    select.add_argument("--min-grasp-frames", type=int, default=30)
    select.add_argument("--confirm-frames", type=int, default=5)
    select.add_argument("--max-handle-distance", type=float, default=.35)
    run = commands.add_parser("run", help="GPU collection from an explicit selection plan")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--allow-reconstruction", action="store_true", required=True)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--limit", type=int)
    run.add_argument("--attempts", type=int, default=2)
    run.add_argument("--max-steps", type=int, default=1000)
    run.add_argument("--release-steps", type=int, default=5)
    run.add_argument("--pregrasp-distance", type=float, default=-.18)
    run.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.command == "select":
        if args.plan.exists():
            parser.error("Selection plan already exists; choose a new path")
        plan = select_cases(args.manifest, args.purpose, args.allowed_source_root,
                            args.min_grasp_frames, args.confirm_frames, args.max_handle_distance)
        write_json(args.plan, plan)
        print(json.dumps({"selected": len(plan["cases"]), "skipped": len(plan["skipped"]), "plan": str(args.plan)}))
    else:
        if min(args.attempts, args.max_steps, args.release_steps, args.limit or 1) < 1 or args.limit == 0:
            parser.error("Budgets and optional limit must be positive")
        print(json.dumps(run_batch(args), indent=2))


if __name__ == "__main__":
    main()
