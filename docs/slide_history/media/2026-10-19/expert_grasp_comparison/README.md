# Expert demonstration grasp comparison

Comparison of all 601 generated expert demonstrations with all 197 downloaded official MolmoBot door-opening validation demonstrations. This is a read-only recording audit, not model inference or a matched-state experiment. No simulation, dataset rewriting or model training was performed.

[Head-camera comparison gallery](index.html) · [Summary PNG](expert_grasp_audit.png) · [Full audit JSON](grasp_audit.json) · [Trajectory CSV](trajectory_metrics.csv)

| Measure | Our generated expert | Official MolmoBot expert |
|---|---:|---:|
| Recorded expert trajectories | 601 | 197 |
| Opened + at least 30 handle-grasp frames (full opening segment) | 601/601 (100.0%) | 194/197 (98.5%) |
| At least 30 handle-grasp frames by first opening success | 558/601 (92.8%) | 194/197 (98.5%) |
| Median handle-grasp duration through first opening success | 6.3 s | 8.7 s |
| Median longest continuous handle contact (entire opening segment) | 4.4 s | 8.4 s |
| Median share of opening movement with recorded handle grasp | 79.0% (n=599) | 100.0% (n=197) |

## What the recordings support

Both sources contain substantial target-handle contact. Our set's 100% cumulative qualification is expected because it was already filtered for grasp. However, 43/601 do not accumulate 30 target-handle contact frames by first opening success within the opening segment. The official set has three below-threshold demonstrations: house 4823/traj_1 (push, 8 frames), house 4899/traj_0 (pull, zero), and house 9268/traj_0 (push, 9 frames).

Official recordings show more continuous and motion-aligned recorded handle contact in this audit. This does not support assuming that cropping our opening segments creates stronger grasp supervision than the authors' demonstrations. It is also not proof that one dataset would train a better policy: scenes, task mix, execution timing, filtering, and legacy detector implementation are not controlled.

## Method and limits

We use only the common task-specific `task_info.handle_grasped` field, not generic object-grasp flags. The current implementation checks simultaneous contact of both fingers with the target handle. These stored labels were not recomputed in matching simulation for the legacy official data and do not measure pose error, force closure or visual grasp quality.

For generated demonstrations, external navigation and final alignment are excluded. Official recordings retain their complete atomic-door task. Timing uses each source's recorded policy interval (100 ms). Full-segment contact and continuous duration are reported separately from duration through first success.

The motion measure includes positive changes in normalized `opening_percentage` larger than 0.001 per observation interval, stopping at the first success in the opening segment. Both endpoint frames must report handle grasp. For each trajectory, it measures the fraction of positive opening movement with that contact; the table reports the median across trajectories. It is not the percentage of successful trajectories. Two generated trajectories already report success before the opening segment and are excluded from motion comparisons. Sensitivity at thresholds 0.0001 and 0.005 is in the JSON; the generated median remains approximately 79-82%, versus 100% for the official set.

## Illustrative videos

[Push examples](push_expert_grasp_comparison.mp4) and [pull examples](pull_expert_grasp_comparison.mp4) show our generated expert on the left and an official expert on the right. Both are head-camera recordings at 1x speed, starting three seconds before their respective recorded grasp phases. They are different scenes and do not share initial states. Shorter clips hold their final frame and are marked END (held). Examples are selected deterministically as the first sorted examples per direction with at least 30 handle-contact frames by success. They are not a random sample or evidence of dataset superiority.

Raw paths, episode identities and clip ranges are in `visual_examples.json`. Generated examples come from the training split; the official validation examples are used only for inspection. Keep all validation data held out from training.

## Practical consequence

Before another fine-tuning run, audit or filter our training demonstrations for grasp during opening and contact continuity. Compare normal sampling against grasp-phase emphasis under matched evaluation conditions; do not assume that removing navigation or increasing iterations alone addresses the missed-grasp behavior. Official grasp recordings can serve as a reference while their scene reconstruction remains unresolved.
