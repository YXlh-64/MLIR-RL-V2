#!/usr/bin/env bash
#SBATCH --job-name=v6-full-models
#SBATCH --partition=compute
#SBATCH --qos=medium
#SBATCH --constraint=jubail
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --hint=nomultithread
#SBATCH --mem=384G
#SBATCH --time=4-00:00:00
#SBATCH --output=logs/full_models_%j.out
#SBATCH --error=logs/full_models_%j.err
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
cd "$PROJECT_ROOT"
source scripts/utils/environment.sh
export PYTHONUNBUFFERED=1
# Parent inference stays serial; the shared runner assigns native CPU slots.
export DASK_NODES=0 DASK_TRAINING_ONLY=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_PROC_BIND=false OMP_DYNAMIC=false MKL_DYNAMIC=false
unset OMP_PLACES KMP_AFFINITY KMP_HW_SUBSET GOMP_CPU_AFFINITY
mkdir -p logs
COMMAND=(python scripts/eval/full_models.py "$@")
STEP_ID="${SLURM_STEP_ID:-${SLURM_STEPID:-}}"
if [[ -n "${SLURM_JOB_ID:-}" && ( -z "$STEP_ID" || "$STEP_ID" == batch || "$STEP_ID" == extern ) ]]; then
    exec srun --cpu-bind=cores "${COMMAND[@]}"
fi
exec "${COMMAND[@]}"
