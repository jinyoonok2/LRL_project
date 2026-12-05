# LRL: Corrected MolmoBot Results and Robustness Evaluation

Presentation date: November 8, 2026.

## Slide 1 — Corrected Training Improves Door Opening

Completed 20k-update retraining with missing camera, handle-point and reference-image inputs restored, alongside preprocessing/training corrections.
Evaluated navigation-to-opening on 169 trajectories from 12 held-out houses; all episodes completed without execution errors.
Door-opening success increased by 6.5 percentage points over the previous 20k model.
The grasp measure requires 30 cumulative target-handle contact frames by first opening success; it does not establish continuous grasp.

![Previous and corrected 20k model evaluation results](media/2026-11-08/corrected_model_results.png)

<!-- Regenerate from LRL_project: ../envs/mlspaces/bin/python docs/slide_history/scripts/render_results_table.py -->

<!-- Presenter note: Both models used the same house split and 20k training budget. Several settings changed together; these results compare complete recipes and do not isolate the benefit of handle points. Evidence: ../../results/house_grounded_eval/2026-10-30/comparison.json. -->

---

## Slide 2 — Now Testing Robustness to Changed Starting Orientations

Compare the corrected 20k model with the original pretrained baseline, using matching inputs and simulator starts.
Start at the opening segment after expert navigation. Change robot yaw to 0°, ±10° and ±20°, keeping robot position and the target door fixed.
Preparation and review are complete: 832 states across 168 source starts and 12 houses; eight doorway-penetrating states were excluded. Two models × three action seeds give 4,992 rollouts.
Evaluation is queued, waiting for GPU allocation. The hold is removed; short smoke tests run first, followed automatically by the full evaluation.
Next: compare opening and grasp performance by orientation, then expand to robot-position and initial door-angle changes to guide navigation/opening coordination.

<!-- Status checked November 8: smoke array 6826513 pending Priority; full array 6826514 and report 6826515 pending dependencies. These are evaluation configurations, not added training demonstrations. Evidence: ../../results/robustness/opening_yaw_20261105/eligible/protocol.json, ../../results/robustness/opening_yaw_20261105/validity_review.json, ../../results/robustness/opening_yaw_20261105/policy_release.json. -->
