# Data and Retained Results

Updated November 19, 2026. Source demonstrations and shared datasets are unchanged
by cleanup. Heavy files live outside the checkout; local shortcuts are pointers.

## Generated demonstrations

`results/final` links to `/bigtemp/xna8aw/nav_door/data/final` and contains 601
speed-matched, opened-with-grasp navigation-to-opening expert trajectories.

| Split | Train / validation trajectories | House separation |
| --- | --- | --- |
| `final/house` | 432 / 169 | 51 / 12 houses, no overlap |
| `final/trajectory` | 511 / 90 | Houses may overlap; historical split only |

Physical source files live under `house`; trajectory views link to them. Each
trajectory has H5 metadata/actions and head, left-wrist and right-wrist videos.
Native camera order is right wrist, head, left wrist. Training action dimension
is 20 and proprioceptive state dimension is 22. Action chunks have 16 steps;
rollouts execute 8 before querying again. Check padding/index conventions in the
native loader instead of assuming equal observation/action array indices.

All 601 trajectories contain opening-phase labels. They provide 168 eligible
validation opening starts after expert navigation, from 12 houses: 88 push,
80 pull. One already-open start is excluded. Initialization reconstructs joint
pose, world base pose and door angle, with reset velocities/integration state;
it is not exact full-physics replay.

Current opening-start source:
`results/benchmarks/house_opening/{benchmark.json,references.json,selection.json,excluded.json}`.
References preserve exact expert H5, trajectory key, frame and head video.

## Handle annotations

The simulator's task-object segmentation automatically recorded normalized
handle points under:

```text
traj_*/obs/extra/object_image_points/door_handle/<camera>/
  points       (frames, 10, 2)
  num_points   (frames, 1)
```

These are annotations, not automatically consumed model prompts. The native
loader formats them into point commands and appends a conditioning image only
when enabled. Missing/invisible handles have zero valid points. All 601
trajectories passed the coordinate shape/finite/range audit. Frame-zero head
points exist in 426/432 training and 165/169 validation trajectories; the other
6/4 omit a handle tag. Dense handle masks are not assumed to be saved.

Preserve train-only normalization. Both retained house runs produced the same
normalization SHA256:
`626bf989b6282ad3b78af954822a73fc33c1e349b920c24b8515a6b0be7a8f09`.
Use isolated linked training views to generate indexes/video aliases, not edits
to source H5s. Opening-only evaluation starts are not an opening-only training
export; a future export must align video/action windows and chunk boundaries.

## Retained model checkpoints

| Model | Path |
| --- | --- |
| Original pretrained | `/bigtemp/xna8aw/LRL/hf_models/MolmoBot-RBY1Multitask` |
| Previous house 20k | `/bigtemp/xna8aw/nav_door/train/final/house/llm_20k_gb4_20261021/model/step20000` |
| Corrected house 20k | `/bigtemp/xna8aw/nav_door/train/final/house/grounded_20k_gb4_20261030/model/step20000` |

Final house checkpoints retain weights, Adam moments and trainer state. Local
records under `results/training/` preserve recipes, submissions, source hashes,
verification and symlinks to the run directories. On November 19, the archived
intermediate weight/optimizer shards for both completed house runs were deleted,
reclaiming 497.25 GiB. Their small configurations, metadata and trainer records
remain, but these intermediate checkpoints can no longer be restored for resume.
Both final step-20,000 checkpoints retain all weights, optimizer and trainer
state. The superseded trajectory-split training archive remains intact.

## Completed evidence retained for comparison

- `results/house_training_eval/2026-10-29/`: pretrained/previous-model benchmark
  identities and submission. Full results are under
  `/bigtemp/xna8aw/nav_door/eval/final/house/pretrained_vs_20k_20261029/`.
- `results/house_grounded_eval/2026-10-30/`: corrected-model protocol,
  submission and `comparison.json`. Full corrected rollouts are under
  `/bigtemp/xna8aw/nav_door/eval/final/house/grounded_20k_20261030/`.
- Each evaluation retains episode metrics, H5s, videos and explicit runtime
  status. See RESEARCH_PLAN for the verified 37/169, 41/169 and 52/169 opening
  results. Grasp means 30 cumulative target-handle contact frames by first
  success; it does not establish continuous grasp or force closure.

## Other retained data

`results/molmo2_nav_open` points to the derived 601-trajectory skill-label data,
not a trained coordinator. Its automatic navigate/open labels require review;
no failures/recovery/stop labels are supplied. Do not treat its annotation data
as new low-level action supervision.

The shared `/p/liverobotics/molmobot_molmospace/dataset/` contains the generated
splits and separately retained official MolmoBot door-opening validation data:
197 trajectories in 100 H5s with 990 videos. Official validation is not training
data and is not assumed paired with our benchmark starts. Shared files and all
original data were left untouched.

## Cleanup provenance

`results/maintenance/cleanup_20261105.json` records every relocation and final
checkpoint metadata hashes. The recoverable archive is
`/bigtemp/xna8aw/nav_door/archive/cleanup_20261105`.
It contains prior docs/slides/media, superseded result records, old evaluation
artifacts, intermediate checkpoint metadata and old scheduler logs. No active jobs were
present during cleanup. Scratch archives are not a substitute for a persistent
backup; restore paths using the manifest if older work is needed.

Slide history, including media and rendering scripts, was restored in full to
`docs/slide_history/` on November 8 and must remain in the repository during
future cleanups. Verification is recorded in
`results/maintenance/slide_history_restore_20261108.json`; the archive copy is
also retained.

Seven obsolete untracked ELF crash dumps were permanently removed after their
metadata was recorded in the cleanup manifest, reclaiming 13.26 GiB of allocated
space. Those debug files are not part of the recoverable experiment archive;
canonical datasets, final checkpoints and retained rollout evidence are intact.

On November 19, seven newly generated untracked ELF core dumps were removed
from `MolmoBot/MolmoBot/`, reclaiming another 34.69 GiB of allocated home storage.
These were native crash diagnostics, not evaluation trajectories or model
weights. LRL extension imports now disable binary core dumps while preserving
text tracebacks. Exact paths and sizes are recorded in
`results/maintenance/storage_cleanup_20261119.json`.

The working Python environment occupies about 15 GiB and remains installed.
Datasets, final checkpoints and the external recovery archive have separate
paths under `/bigtemp`; deleting them does not directly reduce home quota.
Slide history and all of its media remain protected.

The archived payload deletion is recorded in
`results/maintenance/archived_checkpoint_payload_cleanup_20261119.json`.
The recovery archive shrank from approximately 689 GiB to 192 GiB. Its remaining
large item is the older trajectory-split training run (about 187 GiB), which has
not been deleted. Other retained training directories occupy about 392 GiB,
evaluation outputs about 49 GiB, and original pretrained models about 51 GiB.
These external paths consume `/bigtemp` storage, not home-directory quota.
