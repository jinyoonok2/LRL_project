#!/usr/bin/env bash
#SBATCH --job-name=molmo2-nav-open-dataset
#SBATCH --partition=cpu
#SBATCH --account=xna8aw_base
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
set -euo pipefail
PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
exec "${PROJECT_ROOT}/../envs/mlspaces/bin/python" -B -u scripts/prepare_molmo2_skill_dataset.py \
  --source results/final \
  --output /bigtemp/xna8aw/nav_door/data/molmo2_nav_open_phase_v1 --workers 4 "$@"
