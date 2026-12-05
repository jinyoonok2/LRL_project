# Long Horizon Interactive Robotics Results and Next Experiments

Meeting date: 2026-10-12 (America/New_York)

Evidence updated through 2026-10-11. This deck focuses on follow-up analysis, new research artifacts, and proposed experiments after the previous update. Evaluation numbers come from the existing completed run, not a new model or rollout experiment.

## Slide 1 Molmobot: Full Closed-Loop Evaluation Protocol

Evaluated the final 5,000-step LLM + action-expert checkpoint on all 90 trajectory-validation starts across 42 houses. These are held-out trajectories; houses may also appear in training.

Each episode used its recorded scene, initial robot placement and joints, target door, and door reset state. MolmoBot repeatedly received camera observations, robot state, and task language, then chose actions throughout navigation and opening. Expert actions were not replayed.

Inputs matched training: no point prompts, extra conditioning image, or camera warping. Seed 42; step limit `max(2000, 2 × recorded_length)`; stop when simulator success is reached.

Scored simulator opening success, saved rollout H5s and videos, and then applied the recorded-grasp filter to the model trajectories. All 90 episodes completed without process errors.

## Slide 2 Molmobot: Opening Results and Grasp Quality

The simulator counted 28/90 successful openings (31.1%). Follow-up analysis separates those openings by recorded grasp quality.

| Outcome | Episodes | Rate |
|---|---:|---:|
| Opened with qualifying recorded grasp | 1 | 1.1% |
| Opened below the recorded-grasp threshold | 27 | 30.0% |
| Did not open successfully | 62 | 68.9% |

Grasp qualification requires 30 cumulative frames (~3 s). Of 27 below-threshold openings, 26 recorded no grasp and one recorded a single frame.

The score measures recorded grasp duration. Early stopping may shorten it; check contacts and videos before interpreting it as grasp accuracy.

## Slide 3 Molmobot: Comparison Media and Team Access

Organized all 90 expert/model comparison MP4s into opened-with-grasp, opened-without-qualifying-grasp, and failure folders. Filenames, headers, and metric indexes identify each outcome.

The team copy is at `/p/liverobotics/molmobot_molmospace/`: `dataset/` contains both existing split policies, and `media/` contains comparisons and grasp metrics. The local project links to it through `molmobot_molmospace/`.

Selected expert/model comparison GIFs are available for presentation use, labeled as 2× playback.

![Selected grasp-qualified expert/model comparison](media/gif_samples/episode_001_house_1_success_opened_with_grasp_comparison.gif)

[Comparison GIF samples](media/gif_samples/README.md) and [all outcomes](media/README.md).

## Slide 4 Molmobot: Reproducible Project Records

Consolidated both MolmoBot and MolmoSpaces forks to `main` and `rby1-compatible`, preserving the working implementation and its development history.

Each fork now has a root-level `FORK_CHANGES.md` describing the original baseline, compatibility fixes, affected files, installation, and exact source reconstruction. Both reconstruction recipes reproduced the compatible source successfully.

Removed obsolete launchers, failed-run logs, caches, and old branches. LRL `main` and `rby1-long-horizon-vla-training` are aligned; the server remains on the VLA training branch.

Added a [project overview](../../PROJECT_OVERVIEW.md) covering completed work, limitations, future research, and wording for the profile webpage.

## Slide 5 Molmobot: Does Additional Training Improve Grasping

The completed 5,000-step run is one training budget; it does not establish that the model has finished learning. Additional training could improve grasp behavior, but could also overfit the same demonstrations.

Compare available checkpoints and a longer run using the same data, model inputs, and held-out starts. Track validation loss alongside opening success, contact behavior, and grasp-qualified success.

This tests whether insufficient training explains the current limitation before changing the dataset. If improvement stalls, investigate demonstration coverage, observation/action alignment, gripper commands, and interaction metrics.

Longer training and checkpoint comparisons are proposed experiments; no new results are reported here.

## Slide 6 Molmobot: Recovery Learning as a Separate Experiment

Collect corrective demonstrations from recoverable mistakes: missed handle grasp → withdraw hand → adjust pose → grasp again → open.

Capture enough simulator state to reproduce the failure, then use expert recovery logic and cuRobo motion planning to continue from it. The planner needs a suitable recovery goal; restarting it does not automatically produce a correction.

Train on successful corrective segments using the existing H5/video format and LLM + action-expert stack. Adding failed actions alone does not teach recovery. Keep recovery collection separate from held-out evaluation episodes.

Implemented and GPU-tested recovery collection. From episode 033, frame 388, the expert opened the door with 52 recorded grasp frames; exported H5 and three videos have 116 aligned frames. This is an inspection-only example from reconstructed state. Recovery-data training remains planned. [Implementation and usage](../RECOVERY_DATA.md).

## Slide 7 Molmobot: Training Methods to Compare

Baseline: retain the trained nav + opening model unchanged.

Longer training: continue fine-tuning on original demonstrations only, to isolate the effect of additional training.

Mixed-data training: continue fine-tuning on original trajectories plus successful recovery segments. Start with 75% original / 25% recovery samples as a trial ratio.

Keep the vision backbone and connector frozen in both fine-tuning experiments. Continue updating the already-trained LLM and action expert; test a reduced learning rate.

Use training-split failures for recovery data. Compare navigation, opening, grasp qualification, and recovery on held-out starts. If mixed training weakens existing skills, consider a separate recovery policy with failure detection and switching.

## Supporting Records

[Project overview](../../PROJECT_OVERVIEW.md), [setup and compatible commits](../SETUP.md), [extension framework](../../lrl_molmospaces_extensions/README.md), and [research plan](../RESEARCH_PLAN.md).

[Grasp metrics](media/grasp_summary.json), [comparison manifest](media/manifest.json), and [presentation GIFs](media/gif_samples/README.md).

Final checkpoint: `/bigtemp/xna8aw/nav_door/train/final/trajectory/llm/step5000`. Training job: 6668431. Full evaluation array: 6687763.
