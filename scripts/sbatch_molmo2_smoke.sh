#!/usr/bin/env bash
#SBATCH --job-name=molmo2-planner-smoke
#SBATCH --partition=gpu
#SBATCH --account=xna8aw_base
#SBATCH --gres=gpu:1
#SBATCH --constraint=a40|a100_40gb|a100_80gb|h100_94gb
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
set -euo pipefail
PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
cd "${PROJECT_ROOT}"
module load cuda/12.8.1 gcc/12.4.0
export HF_HOME="${PROJECT_ROOT}/results/molmo2_setup/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONNOUSERSITE=1
PYTHON_BIN="${PROJECT_ROOT}/../envs/molmo2_planner/bin/python"
"${PYTHON_BIN}" -B -u scripts/molmo2_inference.py \
  --image results/molmo2_setup/2026-10-12/example.png \
  --output "results/molmo2_setup/2026-10-12/description_${SLURM_JOB_ID}.json"
"${PYTHON_BIN}" -B -u scripts/molmo2_inference.py \
  --image results/molmo2_setup/2026-10-12/example.png --mode plan \
  --output "results/molmo2_setup/2026-10-12/decision_${SLURM_JOB_ID}.json"
