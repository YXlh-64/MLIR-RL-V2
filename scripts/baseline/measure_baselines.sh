#!/usr/bin/env bash
#SBATCH --job-name=v6-baselines
#SBATCH --partition=compute
#SBATCH --constraint=jubail
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --hint=nomultithread
#SBATCH --mem=256G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/baselines_%j.out
#SBATCH --error=logs/baselines_%j.err
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
cd "$PROJECT_ROOT"
source scripts/utils/environment.sh
export PYTHONUNBUFFERED=1
RUN_ROOT="${RUN_ROOT:-results/v6_training}"
STEP_ID="${SLURM_STEP_ID:-${SLURM_STEPID:-}}"
for SPLIT in train eval; do
    COMMAND=(python scripts/baseline/measure_baselines.py
        --manifest "$RUN_ROOT/$SPLIT/manifest.json"
        --config "$RUN_ROOT/$SPLIT/config.json" --retry-failed "$@")
    if [[ -n "${SLURM_JOB_ID:-}" && ( -z "$STEP_ID" || "$STEP_ID" == batch || "$STEP_ID" == extern ) ]]; then
        srun --cpu-bind=cores "${COMMAND[@]}"
    else
        "${COMMAND[@]}"
    fi
done
