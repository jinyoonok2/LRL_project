# Live Robotics Lab Setup and Execution

Updated November 5, 2026. Current data: [DATASET](DATASET.md). Experiments and
interpretation: [RESEARCH_PLAN](RESEARCH_PLAN.md). These three guides describe
current operations; [slide history](slide_history/README.md) preserves earlier
meeting reports, media and scripts inside the checkout.

## Source and Python environment

Project root: `/u/xna8aw/workspace/live-robotics-lab/LRL_project`.

LRL extension imports disable binary core dumps to prevent native crashes from
filling the home quota; text error logs remain enabled. For commands that do not
import the LRL extensions, run `ulimit -c 0` inside the job script before Python.

| Submodule | Exact compatibility commit |
| --- | --- |
| `jinyoonok2/MolmoBot` | `3bdb8fbb976eb662f3d48331bf8ea8809ef38e58` |
| `jinyoonok2/molmospaces` | `685e1b18ff64aa60ab95bf07acb76c5a7b3acd51` |

The pins include documentation after runtime commits `9c2ebfa` and `fabf2af`.
Use both forks together. Inspect Git state before changing checkouts. The
compatibility patches cover RB-Y1 body IDs/contact roots, legacy benchmark
schemas/paths, constructor/API compatibility and rendering/assets helpers.
Details and source reconstruction are maintained in the submodules' root
`FORK_CHANGES.md`. Custom navigation, recovery and training adapters belong in
`lrl_molmospaces_extensions`, not as new framework defaults.

Existing interpreter:
`/u/xna8aw/workspace/live-robotics-lab/envs/mlspaces/bin/python`.
Observed versions: Python 3.11.15, torch 2.7.1+cu128, torchvision 0.22.1+cu128,
MuJoCo 3.4.0, transformers 4.57.1, pydantic 2.13.4. This is a partial snapshot,
not a tested clean lockfile. cuRobo installed source is
`allenai/curobo@87e857d46fa5398f268c7f31d26566351be8671d`; the optional framework
extra requests a different commit. Do not reinstall over the working environment.

```bash
cd /u/xna8aw/workspace/live-robotics-lab/LRL_project
module load miniforge/25.3.1-py3.12 cuda/12.8.1 gcc/12.4.0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /u/xna8aw/workspace/live-robotics-lab/envs/mlspaces
export PYTHONPATH="$PWD:$PWD/molmospaces:$PWD/MolmoBot/MolmoBot"
export MLSPACES_ASSETS_DIR="$PWD/molmospaces/assets"
export MLSPACES_CACHE_DIR=/bigtemp/xna8aw/LRL/cache/molmo-spaces-resources
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID=0
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -c 'import olmo, molmo_spaces; print(olmo.__file__); print(molmo_spaces.__file__)'
```

Run GPU work through Slurm. Recent jobs use account `xna8aw_base`, GPU partition
`gpu`, and H100 constraint `h100_94gb`. Training uses 10 CPUs/200 GB host memory;
its measured peak was approximately 84.8 GB GPU memory. Lightweight reset/render
validation need not reserve an H100, but requires a rendering-capable allocation.
Batch scripts should disable `set -u` around module/Conda activation if necessary.

## Storage and assets

Source checkpoints/cache shortcuts are under workspace `hf_models/` and `cache/`;
heavy files live in `/bigtemp/xna8aw/LRL/` and `/bigtemp/xna8aw/nav_door/`.
Shared datasets/media are under `/p/liverobotics/molmobot_molmospace/`.
Do not modify shared datasets or another project's environment. Verify required
scene, object and grasp resources before running a new task. Source pins and
benchmark versions are different: the historical compatible native benchmark
release was `molmospaces-bench-v2/20260327`, whereas the next experiment uses our
recorded opening states rather than randomly sampling that release.

## Training and resume

The retained configs are `configs/nav_door_house_llm_20k.yaml` and
`configs/nav_door_house_grounded_20k.yaml`. The corrected recipe is the active
reference; the older one is retained only to reproduce the completed comparison.
Do not resubmit into existing output directories. To prepare another authorized
run, copy the config to a new run name/output, inspect its requests, then submit:

```bash
../envs/mlspaces/bin/python -B scripts/submit_house_training.py --config NEW_CONFIG
# Add --submit only when a new run is intended.
```

The pipeline builds an isolated linked data view, validates all videos and
indexes, audits handle annotations, computes train-only statistics, performs
real-input checks and an eight-update GPU preflight, then trains cumulatively
with a common schedule and resumable optimizer/trainer state.

Verify actual processed image identity/count, points and untruncated tokens,
not only camera filenames. Corrected training uses three camera images plus
frame-zero head reference, handle points, head warp, native appearance
augmentation, eight flow times and `max_images=4`. The released maximum is 5;
four slots preserve our four supplied images. Crop mode remains `resize`.
The pretrained config is not a complete record of its pretraining distribution.

The native launcher reconstructs parts of the model config; inspect overrides
and differences rather than assuming every checkpoint setting is inherited.
`training/inputs.py` enforces the intended contract and saves examples/reports.
`training/resume.py` handles absent Adam state for known unused output parameters
without discarding trained moments; unexpected missing state fails. Do not use
`--reset_optimizer` silently. Resume weights, moments, step/schedule, data position
and RNG. Final 20k checkpoints are retained. Archived intermediate weight and
optimizer shards were removed on November 19; those milestones cannot be resumed.
A new fine-tuning experiment should normally start fresh from
the specified original checkpoint if that is its comparison contract.

## Large orientation experiment

The current preparation uses all 168 opening starts, five yaw offsets and three
action seeds per checkpoint. Read its `protocol.json` for exact models, paths,
seeds and count before launching. Details of controls are in RESEARCH_PLAN.

```bash
PYTHONPATH=.:MolmoBot/MolmoBot ../envs/mlspaces/bin/python -B \
  scripts/prepare_orientation_eval.py --all-starts --model-pair corrected \
  --action-seeds 42 43 44 \
  --output NEW_CANDIDATE_DIRECTORY
```

Candidate generation does not prove simulator validity. Reset/render validation
must precede policy rollouts. Batch it by house, merge reports with exact coverage
and benchmark-hash checks, then inspect images and collisions before freezing a
shared validity mask. Never exclude difficult valid states after policy outcomes.
The finalizer requires a complete validation report, an explicit pre-policy
review, reasons for exclusions and zero-yaw references:

```bash
../envs/mlspaces/bin/python -B scripts/finalize_orientation_eval.py \
  --candidates CANDIDATE_DIRECTORY --review REVIEW_JSON --output NEW_ELIGIBLE_DIRECTORY
```

Review JSON fields: `validation_report` (absolute report path),
`reviewed_before_policy_outcomes: true`, `eligible_indices` (candidate indices),
and `exclusion_reasons` (string index to reason). An empty mask is rejected.
A successful reset/contact scan is not an IK or reachability certificate.

Use the prepared robustness submission helper to inspect validation/policy
requests and dependencies. Full policy requests must point at finalized eligible
benchmarks, never raw candidates. Keep one reviewed geometry set across both
policies and all action seeds. Outputs must use a new project-owned directory.
The generic rollout wrapper requires explicit `ORIGINAL_DOOR_BENCHMARK` and
`ORIGINAL_DOOR_OUTPUT`; it no longer silently selects a retired benchmark.

## Results, diagnostics and recovery

Inspect `squeue`, `sacct`, per-episode logs and JSON, not a stale document's job
status. Preserve checkpoint/config/source hashes and run manifests. Zero process
errors do not imply task success. Summaries separate task failure, missing rows
and execution errors. Native aborts may require single-thread math libraries and
`PYTHONFAULTHANDLER=1`; do not label every interruption a model failure.

Learned rollouts use `scripts/run_original_door_eval.py` with a selected benchmark
and checkpoint; the historical filename also serves our custom opening/nav tests.
Per-case action-sampling seeds are read from selection manifests. The physical
reset seed is separate. Native point formatting is consistent between train and
eval on checked samples, but image warp jitter versus nominal point mapping
remains an inherited approximation, not pixel-exact certification.

Expert recovery utilities remain implemented in `lrl_molmospaces_extensions/recovery`.
Use `scripts/sbatch_recovery_data.sh` and the source CLI help for controlled
inspection or collection. Restore sufficient state, choose an actual recovery
goal and validate aligned H5/video exports. Do not import validation recoveries
into training. No recovery-training run or unified coordinator is implemented
by the retained inspection example.

The cleanup archive and restoration manifest are described in DATASET. No
commits, pushes or deletions of original datasets were part of cleanup.

## Current robustness preparation

Record: `results/robustness/opening_yaw_20261105/`. Its candidate protocol has
840 physical states and six model/seed cases (up to 5,040 policy rollouts).
Benchmark JSON is shared by symlink to avoid six duplicated state files.
`execution.json` records source hashes; jobs refuse changed runtime sources.

Reset-only preparation submitted: smoke `6826344`, then house-validation array
`6826345` (12 shards, at most two GPUs) and coverage report `6826346`. These jobs
do not load a learned policy. The merged report requires every candidate exactly
once; no state is automatically approved from contacts alone. Check live status
and `/bigtemp/xna8aw/nav_door/eval/robustness/opening_yaw_20261105/validation/report.json`.

```bash
# Inspect the already-submitted validation requests; do not submit duplicates.
PYTHONPATH=.:MolmoBot/MolmoBot ../envs/mlspaces/bin/python -B \
  scripts/submit_robustness.py --record results/robustness/opening_yaw_20261105 \
  --stage validation

# After complete reset inspection and a documented shared review:
../envs/mlspaces/bin/python -B scripts/finalize_orientation_eval.py \
  --candidates results/robustness/opening_yaw_20261105/candidates \
  --review /absolute/path/to/review.json \
  --output results/robustness/opening_yaw_20261105/eligible

# Inspect policy requests after finalization. Add --submit to run them.
PYTHONPATH=.:MolmoBot/MolmoBot ../envs/mlspaces/bin/python -B \
  scripts/submit_robustness.py --record results/robustness/opening_yaw_20261105 \
  --stage policy
```

Policy submission gates the full matrix on a two-episode smoke for every
model/seed case. It caps total GPU concurrency at two, reuses smoke episodes,
then writes per-seed/per-offset results with paired zero-yaw references.
A complete summary requires all reviewed episodes; missing/error counts remain
explicit if any task fails to execute. The shared validity review is complete; see the current status below.

### Prequeued opening policy runs

Reset validation and the shared contact/image review are complete as of
November 8. Eight candidates with new doorway penetration were excluded;
`eligible/validity_mask.json` freezes the remaining **832 states**, identical
across two checkpoints and three seeds (**4,992 rollouts**).

Policy smoke array `6826513` was released on November 8 after finalization. Full matrix
`6826514` requires smoke success; report `6826515` follows. At most two GPUs run
concurrently. Do not resubmit duplicates. The policy wrapper refuses missing
reviews or changed source hashes. Spare array slots exit without loading a
model, and the report uses the finalized count.

Submission record: `results/robustness/opening_yaw_20261105/policy_submission.json`.
These runs are opening-only from recorded expert-navigation handoffs. Base and
arm actions remain available for recovery during the 1,000-step horizon.
