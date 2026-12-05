#!/usr/bin/env bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD:$PWD/MolmoBot/MolmoBot:$PWD/molmospaces"
exec ../envs/mlspaces/bin/python -B -u scripts/compare_grounded_training_eval.py "$@"
