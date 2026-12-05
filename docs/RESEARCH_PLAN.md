# Long-Horizon MolmoBot Research Plan

Updated November 5, 2026. Current decisions and verified results live here.
Installation and execution: [SETUP](SETUP.md). Data, splits, checkpoints and
retained evidence: [DATASET](DATASET.md). [Slide history](slide_history/README.md)
is preserved in the working tree, including media and rendering scripts.
Superseded results remain recoverable at the archive location recorded in
`results/maintenance/cleanup_20261105.json`.

## Goal

Learn and evaluate navigation-to-door-opening with the RB-Y1 MolmoBot policy.
Determine whether fine-tuning improves reliable handle interaction and whether
opening tolerates imperfect navigation handoffs. Expert A*/cuRobo generates
supervision; learned-policy evaluations must use model actions.

## Verified current results

Both house-split runs started from the original pretrained checkpoint and
completed 20,000 updates. They share 432 training trajectories/51 houses and
169 validation trajectories/12 disjoint houses.

| Checkpoint | Full-navigation episodes | Opened | Grasp by first opening success |
| --- | --- | --- | --- |
| Pretrained, reduced-input evaluation | 169 | 37 (21.9%) | 0 |
| Previous 20k recipe | 169 | 41 (24.3%) | 6 (3.6%) |
| Corrected 20k recipe | 169 | 52 (30.8%) | 16 (9.5%) |

All episodes completed without execution errors. The corrected recipe gained
6.5 percentage points over the previous 20k run. It recovered 25 old failures
but lost 14 old successes. This is a comparison of complete recipes from one
training seed, not an isolated estimate of point-prompt benefits.

The previous launcher limited processing to two images, dropping the left wrist.
Corrected training retained right wrist, head, left wrist and initial head
reference; enabled handle-point prompts, head warping and native appearance
augmentation; and restored eight flow-training time samples. Crop mode is
`resize`: the larger allowed crop budget does not itself add crops. Vision and
connector remain frozen; LLM and action expert were trained. Three camera files
being present did not establish that three views reached the model.

The corrected run passed real-input checks (four images, 846 tokens below the
1,024-token limit), GPU preflight and resumed optimizer/trainer state between
stages. Final weights and optimizer state are retained. Native point mapping
uses nominal warp coefficients while image warping adds small jitter; overlays
and formatting checks do not certify pixel-exact correspondence.

## Next experiment: opening robustness at full validation scale

Use all 168 eligible opening handoff starts across all 12 validation houses:
88 push and 80 pull. One of the 169 trajectories was already successful at its
opening start and remains excluded before observing any policy outcome.

Apply 0°, −10°, +10°, −20°, +20° yaw at each start: **840 physical candidate
states**. Repeat each valid state with action-sampling seeds **42, 43 and 44**
for the original pretrained and corrected 20k checkpoints: **up to 5,040 policy
rollouts**, before physical-validity exclusions. Physics/reset seed remains 42
so action sampling is the repeated factor. These are evaluation configurations,
not new expert training demonstrations or independent training seeds.

Both policies use the same native handle-point/reference/warp settings, camera
order, action/execution horizons 16/8, 1,000-step budget and no early stopping.
Re-render observations and points after each reset. Preserve base position,
other joint coordinates, target door and initial door angle while changing yaw.
This first experiment isolates orientation; it does not establish robustness to
arbitrary environments or full navigation perturbations.

### Execution order and validity

1. Freeze candidate manifests and source/checkpoint hashes. Reuse one physical
   state specification across both policies and all action seeds.
2. Run a short reset/render smoke, then validation of all 840 states, batched
   by house. Inspect pose reconstruction, target-door angle, collisions and head
   images. Validation is model-independent and runs only once per physical state.
3. Record every exclusion before policy outcomes. Retain each eligible state's
   zero-yaw reference; if the zero state is invalid, drop that whole source group.
   Do not exclude states merely because visibility or task performance worsens.
   Initial interpenetration checks are not a reachability certificate.
4. Freeze a single reviewed mask, then run a policy smoke and the full model/seed
   matrix with controlled concurrency. Do not run directly from unreviewed
   candidate manifests. Execution errors and missing results are not task failures.
5. Report opening and 30 cumulative target-handle contact frames through first
   success, paired changes from each model's zero-yaw performance, push/pull
   differences, continuous-contact diagnostics and inference latency. Summarize
   per seed and account for shared source starts/houses; 5,040 rollouts are not
   5,040 independent environments. Inspect head videos for failures.

## After orientation robustness

Test base-position offsets, then initial door angles, then combinations. Use
controlled one-factor sweeps before broad randomization. Choose ranges using
training-house development scenes and record validity criteria before testing.
Appearance, lighting and camera changes are separate planned perturbations;
they have not been prepared by the yaw grid.

If failures concentrate near alignment/grasp, generate successful recovery or
perturbed-start demonstrations in training houses only. Expert recovery needs
a suitable goal and validated motion continuation; appending failed actions
alone is not recovery training. Opening-only fine-tuning remains a possible
controlled experiment, not an already exported training dataset.

If opening survives imperfect handoffs, test it under a high-level
navigation/opening coordinator. Keep high-level model labels separate from
low-level actions and validate deployment-time routing rather than relying on
oracle simulator phase labels.

## Experiment controls

Keep held-out houses out of fine-tuning and recovery collection. Native baseline
pretraining house exposure is unknown. Lock source versions, processed image
counts, camera/point transforms, normalization, observation-action timing,
controller and stopping rules. Inspect actual tensors before long training.
Select models with validation behavior, not only final loss or update count.
Maintain exact provenance for changed recipes; use matched feature ablations
before claiming a specific architectural cause or part-awareness contribution.

## Current execution status

Reset validation completed for all 840 candidate states with zero reset errors.
The November 8 contact and image review excluded eight rotated starts with new
robot–doorway penetration. The shared benchmark retains **832 states across all
168 source starts and 12 houses**, giving **4,992 opening-only rollouts** across
two checkpoints and three action seeds. Invariant unnamed source contacts are
retained and documented; this screen does not certify reachability.

The review and exact exclusions are frozen in
`results/robustness/opening_yaw_20261105/validity_review.json`; image contact
sheets are stored beside it. Policy smoke array 6826513 was released on November 8 after
finalization; full array 6826514 requires smoke success, and report 6826515
follows. Check the scheduler for actual running/completion status.
