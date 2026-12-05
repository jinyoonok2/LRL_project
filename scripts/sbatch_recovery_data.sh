#!/usr/bin/env bash
# Submit with sbatch from LRL_project after creating slurm_logs/.
# Additional arguments are forwarded to the recovery CLI; execution is explicit.
#SBATCH --job-name=molmobot-recovery-smoke
#SBATCH --partition=gpu
#SBATCH --account=xna8aw_base
#SBATCH --gres=gpu:1
#SBATCH --constraint=rtx_2080ti|rtx_4000|a4500|a100_40gb|a100_80gb|h100_94gb
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
set -euo pipefail

PROJECT_ROOT="${RECOVERY_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
PYTHON_BIN="${RECOVERY_PYTHON:-${PROJECT_ROOT}/../envs/mlspaces/bin/python}"
cd "${PROJECT_ROOT}"
if [[ ! -f lrl_molmospaces_extensions/recovery/__main__.py ]]; then
    echo "Submit from LRL_project or set RECOVERY_PROJECT_ROOT." >&2
    exit 2
fi
if type module >/dev/null 2>&1; then
    module load cuda/12.8.1 gcc/12.4.0
fi
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/molmospaces:${PROJECT_ROOT}/MolmoBot/MolmoBot:${PYTHONPATH:-}"
export MUJOCO_GL=egl
export JAX_PLATFORMS=cpu
export PYTHONDONTWRITEBYTECODE=1
exec "${PYTHON_BIN}" -B -u -m lrl_molmospaces_extensions.recovery "$@" --run
