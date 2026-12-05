#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
cd "${PROJECT_ROOT}"
module load cuda/12.8.1 gcc/12.4.0
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/molmospaces:${PROJECT_ROOT}/MolmoBot/MolmoBot:${PYTHONPATH:-}"
export MLSPACES_ASSETS_DIR="${PROJECT_ROOT}/molmospaces/assets"
export MLSPACES_CACHE_DIR=/bigtemp/xna8aw/LRL/cache/molmo-spaces-resources
export WANDB_MODE=offline
export WANDB_PROJECT=molmobot-nav-door-house-20k
export WANDB_ENTITY=dummy
export PYTHONFAULTHANDLER=1
export TORCH_SHOW_CPP_STACKTRACES=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/lrl-training-mpl-${SLURM_JOB_ID}"
exec "${PROJECT_ROOT}/../envs/mlspaces/bin/python" -B -u scripts/run_house_training.py "$@"
