# MolmoBot Training Progress and Next Experiments

Updated: November 2, 2026, 9:16 a.m. America/New_York. Corrected training is complete; its evaluation results are pending.

## Slide 1 MolmoBot: Current Experiments

Training uses 432 navigation-to-opening demonstrations from 51 houses; evaluation uses 169 trajectories from 12 held-out houses.

Both house-split models have completed 20k updates. Evaluation of the pretrained baseline and previous model is complete; corrected-model evaluation is queued.

We retrained to prepare a fair robustness comparison with the original pretrained baseline under changed starting states and environments, using matching evaluation inputs and perturbations.

## Slide 2 MolmoBot: Correcting the Training Inputs

After completing the earlier training, an input audit found missing critical information: the left-wrist image was dropped, and the recorded handle points and reference image were not used.

The new run keeps all three camera views plus the initial head reference, enables handle-point prompts and head warping, and restores image augmentation and eight flow-training time samples.

Real-input checks and GPU preflight passed. This compares complete recipes; it does not isolate the effect of point guidance.

## Slide 3 MolmoBot: Reminder of Previous Evaluation Results

These are the old results, included for reference. We are waiting for the corrected model's evaluation before comparing the new training recipe.

On the same 169 navigation starts, the pretrained baseline opened 37 doors (21.9%) and the previous 20k model opened 41 (24.3%).

Opening with 30 cumulative target-handle contact frames by first success occurred in 0/169 baseline episodes and 6/169 fine-tuned episodes (3.6%).

Grasping remained limited in these earlier runs. Visual preprocessing differed between checkpoints; these numbers do not describe the corrected model.

## Slide 4 MolmoBot: Next Steps

Finish the current 169-start evaluation and compare the corrected checkpoint with the previous 20k model.

Next compare the corrected model with the original pretrained baseline on all 168 eligible opening starts across 12 houses. Five orientations per start—0°, ±10° and ±20°—give 840 candidate states per checkpoint, or 1,680 rollouts before validity exclusions.

The starting configurations are prepared; simulator validation and rollouts are pending. Keep robot position and target door fixed to isolate orientation sensitivity, and use matching inputs and valid starts for both models.

Then expand to position and initial door-angle changes. Use the failures to guide grasp/recovery training and navigation/opening coordination.

## Supporting Records

[Status snapshot](2026-11-02_training_and_next_steps_status.json),
[input audit](../TRAINING_INPUT_AUDIT.md),
[corrected training and automatic comparison](../GROUNDED_TRAINING_20261030.md),
[training configuration](../../configs/nav_door_house_grounded_20k.yaml),
[evaluation protocol](../../results/house_grounded_eval/2026-10-30/protocol.json),
and [orientation pilot](../ORIENTATION_EVALUATION.md).

At this snapshot, both earlier evaluations completed all 169 episodes. Slide 3
uses their common episode indices and full navigation-to-opening starts, not the
earlier opening-only starts after expert navigation. Corrected training completed
all four milestones through 20k. Its evaluation pilot 6774918 was waiting for
GPU priority; full array 6774919 and comparison 6774920 follow automatically.

Target-handle contact is a recorded simulator signal; 30 cumulative frames do
not establish continuous grasp or force closure. The full yaw grid is prepared,
not yet simulator-validated or submitted. Corrective-data training and the
high-level coordinator remain future work.

The prepared yaw grid uses controlled state changes, not random-state
augmentation or an implemented suite of changed environments. Before its policy
rollouts, verify the common input/preprocessing contract and freeze the same
reviewed valid starts. The expanded November 2 preparation already selects the
corrected checkpoint and original pretrained baseline with point/reference/warp
enabled. The original 12-start pilot is preserved separately. The current old-versus-corrected evaluation
compares complete recipes; it does not isolate training or part-point effects.
