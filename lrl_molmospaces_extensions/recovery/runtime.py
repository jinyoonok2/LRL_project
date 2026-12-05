"""GPU runtime for isolated expert recovery episodes."""

import importlib.util
import json
import logging
from pathlib import Path

import h5py
import numpy as np

from .policy import RecoveryController
from .export import attach_video_references, publish_recovery
from .source import RecoverySeed
from .state import PhysicsSnapshot, restore_recorded_state


def create_task(seed, horizon, random_seed):
    print("Loading recorded-scene configuration and sampler", flush=True)
    from lrl_molmospaces_extensions.configs.door_opening import RBY1NavDoorOpeningDebugConfig
    from lrl_molmospaces_extensions.tasks.nav_to_door_opening_task import NavToDoorOpeningTaskConfig
    from molmo_spaces.evaluation.benchmark_schema import DoorOpeningTaskSpec, EpisodeSpec
    # Initialize the evaluation package before importing its task sampler.
    # Importing the sampler first triggers upstream evaluation's circular import.
    from molmo_spaces.tasks import json_eval_task_sampler as json_sampler

    json_sampler.TASK_CLASS_TO_CONFIG_CLASS["NavToDoorOpeningTask"] = NavToDoorOpeningTaskConfig
    json_sampler.TASK_CLASS_TO_SPEC_CLASS["NavToDoorOpeningTask"] = DoorOpeningTaskSpec
    project = Path(__file__).resolve().parents[2]
    path = project / "molmospaces/scripts/benchmarks/create_json_benchmark.py"
    spec = importlib.util.spec_from_file_location("recovery_benchmark_converter", path)
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)
    frozen = converter.extract_frozen_config(seed.scene)
    episode = converter.frozen_config_to_episode_spec(
        frozen, seed.scene, seed.house, "procthor-10k", "train",
        str(seed.h5_path), seed.traj_key, seed.length,
        (1024, 576), "RBY1GoProD455CameraSystem",
    ).model_dump()
    task_cfg = frozen.task_config if hasattr(frozen, "task_config") else frozen["task_config"]
    for field in ("door_body_name", "articulated_joint_range", "articulated_joint_reset_state", "door_openness_threshold"):
        value = getattr(task_cfg, field) if not isinstance(task_cfg, dict) else task_cfg[field]
        episode["task"][field] = value.tolist() if hasattr(value, "tolist") else value
    episode["task"].update(task_cls="lrl_molmospaces_extensions.tasks.nav_to_door_opening_task.NavToDoorOpeningTask",
                           task_type="nav_to_door_opening")
    episode["seed"] = random_seed
    config = RBY1NavDoorOpeningDebugConfig()
    config.task_horizon = horizon
    config.seed = random_seed
    # Datagen configs have no early-success override; task termination remains
    # policy-done/timeout, allowing the grasp-duration check to finish.
    config.scene_dataset = episode["scene_dataset"]
    config.data_split = episode["data_split"]
    sampler = json_sampler.JsonEvalTaskSampler(config, EpisodeSpec(**episode))
    try:
        print(f"Loading house {seed.house} and recorded scene assets", flush=True)
        task = sampler.sample_task(house_index=seed.house)
        if task is None:
            raise RuntimeError("Recorded scene did not produce a task")
        return config, sampler, task
    except BaseException:
        if sampler.env is not None:
            sampler.env.close()
        raise


def run_recovery(seed: RecoverySeed, args, source_episode):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Recovery rendering/planning requires a GPU allocation")
    from molmo_spaces.utils.save_utils import prepare_episode_for_saving, save_trajectories
    from lrl_molmospaces_extensions.dataset.episode import DoorOpeningEpisode

    root = Path(args.output)
    experiment = root / "attempts" / seed.identifier
    experiment.mkdir(parents=True, exist_ok=False)
    report = {"seed": seed.summary(), "source_episode_h5": str(source_episode) if source_episode else None,
              "purpose": args.purpose, "attempts": [], "status": "running"}
    report_path = experiment / "recovery_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    for attempt in range(args.attempts):
        sampler = None
        h5 = None
        row = {"attempt": attempt, "status": "running", "accepted": False}
        report["attempts"].append(row)
        try:
            config, sampler, task = create_task(seed, args.max_steps, args.seed + attempt)
            mode = restore_recorded_state(task, seed, args.allow_reconstruction, args.snapshot)
            print(json.dumps({"attempt": attempt, "restoration_mode": mode,
                              "source_frame": seed.frame}), flush=True)
            row["restoration_mode"] = mode
            folder = experiment / f"attempt_{attempt:02d}" / f"house_{seed.house}"
            folder.mkdir(parents=True)
            captured = PhysicsSnapshot.capture(task.env.current_model, task.env.current_data, seed.summary())
            captured.metadata["restoration_origin"] = mode
            captured.save(folder / "start_state.npz")
            if args.restore_only:
                task.reset()
                row.update(status="restoration_verified", accepted=False)
                continue
            opening_config = config.model_copy(deep=True, update={
                "policy_config": config.policy_config.opening_policy_config,
                "task_type": "door_open",
            })
            opening_config.policy_config.pre_grasp_distance = args.pregrasp_distance
            delegate = opening_config.policy_config.policy_cls(opening_config, task)
            print("cuRobo recovery expert initialized", flush=True)
            controller = RecoveryController(task, delegate,
                {**seed.summary(), "restoration_mode": mode, "purpose": args.purpose}, args.release_steps)
            task.register_policy(controller)
            observations, _ = task.reset()
            grasp_frames = 0
            for step in range(args.max_steps):
                action = controller.get_action(observations)
                if action is None:
                    break
                observations, _, terminated, truncated, _ = task.step(action)
                # Use the same task/recorded grasp signal as downstream filtering.
                extra = observations[0]
                recorded = task.handle_grasped() or any(
                    bool(np.any(np.asarray(extra.get(key, 0)) > 0))
                    for key in ("rby1_left_grasp_state", "rby1_right_grasp_state"))
                grasp_frames += int(recorded)
                if step % 25 == 0:
                    print(json.dumps({"step": step, "phase": controller.get_phase(),
                                      "grasp_frames": grasp_frames,
                                      "opening_success": bool(task.judge_success())}), flush=True)
                if task.judge_success() and grasp_frames >= args.min_grasp_frames:
                    break
                if np.any(terminated) or np.any(truncated):
                    break
            history = task.get_history()
            suffix = f"_recovery_{seed.identifier}_attempt_{attempt:02d}"
            prepared = prepare_episode_for_saving(history, task.sensor_suite, fps=config.fps,
                                                  save_dir=folder, save_file_suffix=suffix)
            if prepared is None:
                raise RuntimeError("No recovery observations were recorded")
            save_trajectories([prepared], save_dir=folder, fps=config.fps,
                              save_file_suffix=suffix, save_mp4s=True)
            h5 = folder / f"trajectories{suffix}.h5"
            attach_video_references(h5, folder, suffix)
            episode = DoorOpeningEpisode.from_h5(h5)
            accepted = episode.success and episode.grasp_frames >= args.min_grasp_frames
            with h5py.File(h5, "a") as data:
                if "valid_traj_mask" in data:
                    del data["valid_traj_mask"]
                data.create_dataset("valid_traj_mask", data=np.array([accepted], dtype=bool))
                data.attrs["recovery_provenance"] = json.dumps({**seed.summary(),
                    "source_episode_h5": str(source_episode) if source_episode else None,
                    "purpose": args.purpose, "restoration_mode": mode,
                    "min_grasp_frames": args.min_grasp_frames})
            row.update(status="completed", h5=str(h5), opening_success=episode.success,
                       grasp_frames=episode.grasp_frames, accepted=accepted)
            if accepted:
                destination = (root / "inspection/accepted" if args.purpose == "inspect"
                               else root / "dataset" / args.purpose) / f"house_{seed.house}"
                destination.mkdir(parents=True, exist_ok=True)
                row["accepted_h5"] = str(publish_recovery(folder, destination, h5))
                break
        except Exception as exc:
            row.update(status="error", accepted=False, error=f"{type(exc).__name__}: {exc}")
            if h5 is not None and h5.exists():
                with h5py.File(h5, "a") as data:
                    if "valid_traj_mask" in data:
                        data["valid_traj_mask"][:] = False
                    data.attrs["recovery_export_error"] = row["error"]
            logging.exception("Recovery attempt failed")
        finally:
            if sampler is not None and sampler.env is not None:
                sampler.env.close()
            report_path.write_text(json.dumps(report, indent=2) + "\n")
    report["status"] = ("restoration_verified" if args.restore_only and any(r["status"] == "restoration_verified" for r in report["attempts"])
                        else "accepted" if any(r["accepted"] for r in report["attempts"]) else "no_accepted_recovery")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report
