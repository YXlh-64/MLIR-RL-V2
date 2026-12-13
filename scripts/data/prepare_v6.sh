#!/usr/bin/env bash
#SBATCH --job-name=v6-prepare
#SBATCH --partition=compute
#SBATCH --constraint=jubail
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/prepare_%j.out
#SBATCH --error=logs/prepare_%j.err
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
cd "$PROJECT_ROOT"
source scripts/utils/environment.sh
export PYTHONUNBUFFERED=1
RUN_ROOT="${RUN_ROOT:-results/v6_training}"
# The CSV supplies both membership and established train/evaluation assignments.
# Extra arguments use the generic CSV preparer's CLI, e.g. --csv or --threads.
COMMAND=(python scripts/data/prepare_benchmarks.py
    --csv config/v6/v6_training_benchmarks.csv
    --inventory experiments/01_performance_diagnosis/benchmark_inventory.csv
    --output "$RUN_ROOT" --template "${V6_CONFIG:-config/v6/v6_training.json}"
    --category single_operations multi_operation_blocks "$@")
STEP_ID="${SLURM_STEP_ID:-${SLURM_STEPID:-}}"
if [[ -n "${SLURM_JOB_ID:-}" && ( -z "$STEP_ID" || "$STEP_ID" == batch || "$STEP_ID" == extern ) ]]; then
    exec srun --cpu-bind=cores "${COMMAND[@]}"
fi
exec "${COMMAND[@]}"
