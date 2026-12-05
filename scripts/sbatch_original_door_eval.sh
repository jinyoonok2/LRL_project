#!/usr/bin/env bash
#SBATCH --job-name=molmobot-original-door-grasp
#SBATCH --partition=gpu
#SBATCH --account=xna8aw_base
#SBATCH --gres=gpu:1
#SBATCH --constraint=a40|a100_40gb|a100_80gb|h100_94gb
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --array=0-9%2
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err
set -euo pipefail
PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
cd "${PROJECT_ROOT}"
module load cuda/12.8.1 gcc/12.4.0
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/molmospaces:${PROJECT_ROOT}/MolmoBot/MolmoBot:${PYTHONPATH:-}"
export MLSPACES_ASSETS_DIR="${PROJECT_ROOT}/molmospaces/assets"
export MLSPACES_CACHE_DIR=/bigtemp/xna8aw/LRL/cache/molmo-spaces-resources
export MUJOCO_GL=egl
export JAX_PLATFORMS=cpu
export WANDB_MODE=offline
# Native aborts may otherwise leave no Python traceback in the episode log.
export PYTHONFAULTHANDLER=1
export TORCH_SHOW_CPP_STACKTRACES=1
# Keep math libraries within the allocation instead of creating competing pools.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/lrl-matplotlib-${SLURM_JOB_ID}"
export RBY1_MODEL_ACTION_SEED=42
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
exec "${PROJECT_ROOT}/../envs/mlspaces/bin/python" -B -u scripts/run_original_door_eval.py run \
  --benchmark "${ORIGINAL_DOOR_BENCHMARK:?Set ORIGINAL_DOOR_BENCHMARK explicitly}" \
  --output "${ORIGINAL_DOOR_OUTPUT:?Set ORIGINAL_DOOR_OUTPUT explicitly}" \
  --shard "${SLURM_ARRAY_TASK_ID}" --shard-size "${ORIGINAL_DOOR_SHARD_SIZE:-10}"
