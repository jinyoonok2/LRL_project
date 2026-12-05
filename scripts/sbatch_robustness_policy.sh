#!/usr/bin/env bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load cuda/12.8.1 gcc/12.4.0
export PYTHONPATH="$PWD:$PWD/molmospaces:$PWD/MolmoBot/MolmoBot"
export MLSPACES_ASSETS_DIR="$PWD/molmospaces/assets"
export MLSPACES_CACHE_DIR=/bigtemp/xna8aw/LRL/cache/molmo-spaces-resources
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONFAULTHANDLER=1 WANDB_MODE=offline
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/yaw-policy-mpl-${SLURM_JOB_ID}"
exec ../envs/mlspaces/bin/python -B -u scripts/run_robustness_policy.py "$@"
