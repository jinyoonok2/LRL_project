# Current Data and Experiment Records

See [DATASET](../docs/DATASET.md) for storage and [RESEARCH_PLAN](../docs/RESEARCH_PLAN.md)
for interpretation and scale. Only current evidence/data and maintenance manifests
are kept here; superseded experiment records are in the external recovery
archive. [Slide history](../docs/slide_history/README.md), media and rendering
scripts are preserved in the repository.

| Path | Purpose |
| --- | --- |
| `final` | Retained 601 expert demonstrations and house/trajectory split views |
| `benchmarks/house_opening` | 168 eligible opening starts, exact expert/frame references and exclusion |
| `training` | Two retained final house-20k checkpoints, recipes, submissions and verification |
| `house_training_eval/2026-10-29` | Completed pretrained/previous-20k full-navigation comparison |
| `house_grounded_eval/2026-10-30` | Completed corrected-20k evaluation and paired comparison JSON |
| `molmo2_nav_open` | Retained derived navigate/open annotation data for possible coordination work |
| `robustness` | Full-scale opening-yaw preparation and subsequent validation/rollouts |
| `maintenance/cleanup_20261105.json` | Recoverable relocation manifest and protected-checkpoint checks |

Heavy rollout files remain under `/bigtemp/xna8aw/nav_door/eval/final/house/`.
No source demonstrations or final comparison checkpoints were deleted.

Current robustness record: `robustness/opening_yaw_20261105/`. Candidates have
840 physical states shared across two checkpoints and three action seeds, up
to 5,040 rollouts. Reset smoke 6826344 gates 12 house-validation shards 6826345;
merge/report 6826346 checks exact state coverage. The November 8 shared review excluded eight doorway-penetrating starts, leaving 832 states and 4,992 rollouts. See `validity_review.json` and `eligible/` in the record. Policy smokes 6826513 were released on November 8 after finalization; full matrix 6826514 follows smoke success, with report 6826515 afterward.
