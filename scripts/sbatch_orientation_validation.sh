#!/usr/bin/env bash
#SBATCH --job-name=house-opening-yaw-validation
#SBATCH --account=xna8aw_base
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a40|a100_40gb|a100_80gb|h100_94gb
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
set -euo pipefail
PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
cd "$PROJECT_ROOT"
module load cuda/12.8.1 gcc/12.4.0
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/molmospaces:$PROJECT_ROOT/MolmoBot/MolmoBot"
export MLSPACES_ASSETS_DIR="$PROJECT_ROOT/molmospaces/assets"
export MLSPACES_CACHE_DIR=/bigtemp/xna8aw/LRL/cache/molmo-spaces-resources
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/yaw-validation-mpl-${SLURM_JOB_ID}"
export PYTHONFAULTHANDLER=1 WANDB_MODE=offline
exec "$PROJECT_ROOT/../envs/mlspaces/bin/python" -B -u scripts/validate_orientation_starts.py "$@"
