# Original MolmoBot Door Opening and Grasp Results

Slide media: [PNG preview](media/2026-10-19/index.html) · [download all table images](media/2026-10-19/2026-10-19_slide_media.zip).

Meeting date: 2026-10-19 (America/New_York)

## Slide 1 Molmobot: Original Model Tested on Two Evaluation Sets

Tested the original multitask MolmoBot without fine-tuning on 100 authors’ benchmark episodes and 168 opening starts from our house-validation dataset.

Our tests begin after expert navigation. All 268 episodes completed without runtime errors.

## Slide 2 Molmobot: Baseline Results on Both Sets

The baseline achieved 83.3% opening success on our dataset, with 64.9% grasp qualification over the full rollout and 57.7% by first opening success.

Grasp qualification requires 30 cumulative contact frames. Results are encouraging, although the two evaluation sets use different starting conditions.

![Slide 2 table: Baseline Results on Both Sets](media/2026-10-19/slide02_opening_and_grasp_results_table.png)

Use this image: [slide02_opening_and_grasp_results_table.png](media/2026-10-19/slide02_opening_and_grasp_results_table.png).

## Slide 3 Molmobot: Push and Pull Have Different Failure Patterns

On our dataset, push opening succeeded more often, but grasp qualification before opening remained limited. Pull opening failed more often overall.

[Earlier benchmark head-camera examples](media/2026-10-19/grasp_review/index.html).

![Slide 3 table: Push and Pull Have Different Failure Patterns](media/2026-10-19/slide03_push_and_pull_have_different_failure_patterns_table.png)

Use this image: [slide03_push_and_pull_have_different_failure_patterns_table.png](media/2026-10-19/slide03_push_and_pull_have_different_failure_patterns_table.png).

## Slide 4 Molmobot: Expert Recordings and Grasp Continuity

Compared 601 generated expert recordings with 197 official demonstrations. Both contain grasp supervision; cropping our opening segments alone does not establish better training data.

[Expert recording comparison and methods](media/2026-10-19/expert_grasp_comparison/README.md).

![Slide 4 table: Expert Recordings and Grasp Continuity](media/2026-10-19/slide04_expert_recordings_and_grasp_continuity_table.png)

Use this image: [slide04_expert_recordings_and_grasp_continuity_table.png](media/2026-10-19/slide04_expert_recordings_and_grasp_continuity_table.png).

## Slide 5 Molmobot: Next Step Unified Architecture

The original MolmoBot performed reasonably on our opening starts, so we will first test it as the opening skill in the unified architecture we plan to build.

Combine navigation and opening under a high-level coordinator, then evaluate complete navigation-to-opening tasks before deciding whether additional fine-tuning is needed.

## Supporting Records

[Completed house-validation results](../../results/original_multitask_door_eval/house_opening_validation_2026-10-17/runs/summary.json), [episode and expert references](../../results/original_multitask_door_eval/house_opening_validation_2026-10-17/benchmark/references.json), [protocol and submission](../../results/original_multitask_door_eval/house_opening_validation_2026-10-17/submission.json), and [authors' benchmark results](../../results/original_multitask_door_eval/2026-10-12/runs/summary.json).

The earlier fine-tuned navigation-plus-opening result, 28/90 opening and 1/90 grasp-qualified opening, used different starts, model inputs and stopping rules. It is not a matched comparison with the new opening-only results.

The authors' benchmark grasp count combines native left/right grasp flags and task handle-contact flags. Our segmented evaluation uses the task's target-handle contact flag only. The comparison is descriptive, not an identical-detector, matched-start experiment.
