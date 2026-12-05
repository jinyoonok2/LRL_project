# Live Robotics Lab — MolmoBot Navigation and Door Opening

> This repository is a sub-repository of
> [Long-Horizon Policy Learning](https://github.com/jinyoonok2/long-horizon-policy-learning)
> (formerly part-aware policy learning), included there as `LRL_project/`.

**Project scope: Live Robotics Lab (LRL).** The previous/corrected 20k runs
fine-tune MolmoBot's language/action components on generated navigation-to-door
demonstrations. The added pose predictor trained by job `6838322` belongs to
the separate Part-Aware Pose project and is not one of these LRL checkpoints.
Part2Action is a third, Panda/PartGym project. See the
[cross-project experiment map](../../research_projects/interactive-robotics/part2action/docs/EXPERIMENT_OWNERSHIP.md).

Fine-tuning and evaluating RB-Y1 navigation-to-door-opening in MolmoSpaces.
Custom behavior lives in `lrl_molmospaces_extensions/`; the two framework
submodules stay pinned to the documented compatibility pair.

Start with the three maintained documents:

- [Research plan](docs/RESEARCH_PLAN.md): verified results and next experiment.
- [Data and retained results](docs/DATASET.md): splits, annotations, checkpoints and evidence.
- [Setup](docs/SETUP.md): source pins, environment, training, resume and Slurm workflow.

[Slide history](docs/slide_history/README.md) preserves earlier meeting reports,
media and rendering scripts. Keep these in the repository during cleanup.
[November 8 report](docs/slide_history/2026-11-08_corrected_model_results_and_robustness.md).

Both house-split models completed 20k updates. On 169 full-navigation validation
episodes, the previous recipe opened 41 doors and the corrected recipe opened
52; grasp qualification by first opening success improved from 6 to 16.
These are complete-recipe comparisons, not point-only ablations.

Next: full opening-yaw robustness across 168 starts, five orientations and three
action-sampling seeds for the pretrained and corrected models, up to 5,040
rollouts after a shared model-independent validity review.

`results/final` retains the 601 demonstrations. `results/training` and current
evaluation records retain final model/config/evaluation evidence. Obsolete
experiments were relocated to a recoverable archive outside the checkout; see
`results/maintenance/cleanup_20261105.json`. Intermediate house-checkpoint weight
shards were deleted on November 19 after verifying both final checkpoints;
see `results/maintenance/archived_checkpoint_payload_cleanup_20261119.json`. Slide history
was restored on November 8; see `results/maintenance/slide_history_restore_20261108.json`.
