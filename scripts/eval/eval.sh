#!/usr/bin/env bash
#SBATCH --job-name=mlir-eval
#SBATCH --partition=compute
#SBATCH --qos=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --hint=nomultithread
#SBATCH --mem=256G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/eval_%j.out
#SBATCH --error=logs/eval_%j.err
set -euo pipefail
# Legacy CLI compatibility; all checkpoint inference/timing uses the shared runner.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
cd "$PROJECT_ROOT"
source scripts/utils/environment.sh
RUN_ROOT="${RUN_ROOT:-results/v6_training}"
if (($# == 0)); then
    CONFIG="$RUN_ROOT/train/config.json"
    [[ -f "$CONFIG" ]] || { echo "Missing prepared V6 config: $CONFIG; run scripts/data/prepare_v6.sh first." >&2; exit 2; }
    ITERATION="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["nb_iterations"])' "$CONFIG")"
    [[ "$ITERATION" =~ ^[1-9][0-9]*$ ]] || { echo 'V6 nb_iterations must be positive.' >&2; exit 2; }
    # Paired correctness/warmup/timing calls need a larger cap than training.
    TIMEOUT="$(python -c 'import json,sys; c=json.load(open(sys.argv[1])); print(c.get("evaluation_timeout_seconds", max(3600, c.get("benchmark_timeout_seconds", 600))))' "$CONFIG")"
    [[ "$TIMEOUT" =~ ^[1-9][0-9]*$ ]] || { echo 'V6 evaluation timeout must be a positive integer.' >&2; exit 2; }
    set -- "$CONFIG" rl_autoschedular_v6 \
        --checkpoint "$RUN_ROOT/train/agent/models/model_${ITERATION}.pt" \
        --manifest "$RUN_ROOT/eval/manifest.json" \
        --output "$RUN_ROOT/evaluation/model_${ITERATION}" \
        --timeout "$TIMEOUT"
fi
# Policy inference remains serial; benchmark workers receive the independently
# configured budget (default 12) from the shared evaluator, overriding these.
export DASK_NODES=0 DASK_TRAINING_ONLY=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_PROC_BIND=false OMP_DYNAMIC=false MKL_DYNAMIC=false
unset OMP_PLACES KMP_AFFINITY KMP_HW_SUBSET GOMP_CPU_AFFINITY
mkdir -p logs
STEP_ID="${SLURM_STEP_ID:-${SLURM_STEPID:-}}"
if [[ -n "${SLURM_JOB_ID:-}" && ( -z "$STEP_ID" || "$STEP_ID" == batch || "$STEP_ID" == extern ) ]]; then
    exec srun --cpu-bind=cores python scripts/eval/eval.py "$@"
fi
exec python scripts/eval/eval.py "$@"
