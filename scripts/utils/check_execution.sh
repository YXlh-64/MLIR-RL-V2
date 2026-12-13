#!/usr/bin/env bash
#SBATCH --job-name=v6-sanity
#SBATCH --partition=compute
#SBATCH --constraint=jubail
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=logs/sanity_%j.out
#SBATCH --error=logs/sanity_%j.err
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
cd "$PROJECT_ROOT"
source scripts/utils/environment.sh
export PYTHONUNBUFFERED=1
RUN_ROOT="${RUN_ROOT:-results/v6_training}"
SANITY_OUTPUT="${SANITY_OUTPUT:-$RUN_ROOT/sanity}"
COMMAND=(python scripts/utils/check_execution.py --config "$RUN_ROOT/train/config.json"
    --output "$SANITY_OUTPUT" "$@")
STEP_ID="${SLURM_STEP_ID:-${SLURM_STEPID:-}}"
if [[ -n "${SLURM_JOB_ID:-}" && ( -z "$STEP_ID" || "$STEP_ID" == batch || "$STEP_ID" == extern ) ]]; then
    exec srun --cpu-bind=cores "${COMMAND[@]}"
fi
exec "${COMMAND[@]}"
