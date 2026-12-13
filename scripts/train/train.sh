#!/usr/bin/env bash
#SBATCH --job-name=mlir-train
#SBATCH --partition=condo
#SBATCH --qos=c2
#SBATCH --constraint="jubail&80g"
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=4-00:00:00
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err
set -euo pipefail
# Usage: sbatch scripts/train/train.sh [CONFIG [IMPLEMENTATION]] [--gpu | --cpu] [--resume DIR] [--dry-run]
# No CONFIG: train the prepared canonical config under RUN_ROOT/train/config.json.
# The canonical Dask backend submits separate CPU benchmark workers. A local
# backend config needs an explicitly larger --cpus-per-task/--mem request.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
cd "$PROJECT_ROOT"
source scripts/utils/environment.sh
export PYTHONUNBUFFERED=1
export RUN_ROOT="${RUN_ROOT:-results/v6_training}"
[[ "$RUN_ROOT" = /* ]] || export RUN_ROOT="$PROJECT_ROOT/$RUN_ROOT"
export SANITY_OUTPUT="${SANITY_OUTPUT:-$RUN_ROOT/sanity}"
[[ "$SANITY_OUTPUT" = /* ]] || export SANITY_OUTPUT="$PROJECT_ROOT/$SANITY_OUTPUT"
POSITIONAL=()
DRY_RUN=0
GPU=-1
POLICY_DEVICE=auto
RESUME_PATH=""
CANONICAL=0
while (($#)); do
    case "$1" in
        --dry-run) DRY_RUN=1; shift ;;
        --gpu) ((GPU != 0)) || { echo '--gpu conflicts with --cpu' >&2; exit 2; }; GPU=1; shift ;;
        --cpu) ((GPU != 1)) || { echo '--cpu conflicts with --gpu' >&2; exit 2; }; GPU=0; shift ;;
        --resume) [[ $# -ge 2 ]] || { echo '--resume requires a directory' >&2; exit 2; }; RESUME_PATH="$2"; shift 2 ;;
        --*) echo "Unknown option: $1" >&2; exit 2 ;;
        *) POSITIONAL+=("$1"); shift ;;
    esac
done
[[ ${#POSITIONAL[@]} -le 2 ]] || { echo 'Usage: train.sh [CONFIG [IMPLEMENTATION]] [--gpu | --cpu] [--resume DIR] [--dry-run]' >&2; exit 2; }
if [[ ${#POSITIONAL[@]} == 0 ]]; then
    CANONICAL=1
    export CONFIG_FILE_PATH="$RUN_ROOT/train/config.json"
else
    export CONFIG_FILE_PATH="${POSITIONAL[0]}"
fi
[[ "$CONFIG_FILE_PATH" = /* ]] || export CONFIG_FILE_PATH="$PROJECT_ROOT/$CONFIG_FILE_PATH"
[[ -f "$CONFIG_FILE_PATH" ]] || {
    echo "Missing prepared config: $CONFIG_FILE_PATH" >&2
    echo 'Prepare the dataset with config/v6/v6_training.json before launching the default workflow.' >&2
    exit 2
}
CONFIG_IMPL="$(python -c 'import json,os; print(json.load(open(os.environ["CONFIG_FILE_PATH"]))["implementation"])')"
export AUTOSCHEDULER_IMPL="${POSITIONAL[1]:-$CONFIG_IMPL}"
EXECUTION_BACKEND="$(python -c 'import json,os; print(json.load(open(os.environ["CONFIG_FILE_PATH"])).get("execution_backend", "local"))')"
[[ "$EXECUTION_BACKEND" == local || "$EXECUTION_BACKEND" == dask ]] || {
    echo 'execution_backend must be local or dask' >&2
    exit 2
}
if ((GPU < 0)); then
    if [[ "$AUTOSCHEDULER_IMPL" == rl_autoschedular_v6 ]]; then GPU=1; else GPU=0; fi
fi
if ((GPU)); then
    POLICY_DEVICE=cuda
else
    POLICY_DEVICE=cpu
    export CUDA_VISIBLE_DEVICES=''
fi
if [[ -n "$RESUME_PATH" ]]; then
    [[ "$RESUME_PATH" = /* ]] || RESUME_PATH="$PROJECT_ROOT/$RESUME_PATH"
    [[ -d "$RESUME_PATH/models" ]] || { echo 'Resume directory must contain models/' >&2; exit 2; }
    export RESUME_FROM="$RESUME_PATH"
else
    unset RESUME_FROM
fi
export SLURM_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-$(python -c 'import os; print(len(os.sched_getaffinity(0)))')}"
if python -c 'import json,os,sys; sys.exit(not bool((lambda c: c.get("benchmark_manifest") or c.get("single_operations_manifest"))(json.load(open(os.environ["CONFIG_FILE_PATH"])))))'; then
    export DASK_NODES=0 DASK_TRAINING_ONLY=1
    # Keep the historical agent Dask/policy collector disabled. The root
    # benchmark adapter independently selects the configured execution backend.
    # Worker launchers set each slot's benchmark thread budget before LLVM JIT.
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    export OMP_PROC_BIND=false OMP_DYNAMIC=false MKL_DYNAMIC=false DISABLE_IMG2COL=0
    unset OMP_PLACES KMP_AFFINITY KMP_HW_SUBSET GOMP_CPU_AFFINITY
fi
printf 'Config: %s\nImplementation: %s\nCPUs: %s\n' "$CONFIG_FILE_PATH" "$AUTOSCHEDULER_IMPL" "$SLURM_CPUS_PER_TASK"
printf 'Policy device: %s\nCUDA_VISIBLE_DEVICES: %s\n' "$POLICY_DEVICE" "${CUDA_VISIBLE_DEVICES:-}"
printf 'Benchmark execution backend: %s\n' "$EXECUTION_BACKEND"
if ((DRY_RUN)); then
    echo 'Dry run: no training, imports of agent code, or job submissions.'
    exit 0
fi
mkdir -p logs
LAUNCH=(python scripts/train/preflight.py --config "$CONFIG_FILE_PATH"
    --implementation "$AUTOSCHEDULER_IMPL" --sanity-output "$SANITY_OUTPUT")
if ((CANONICAL)); then LAUNCH+=(--canonical); fi
if ((GPU)); then LAUNCH+=(--gpu); else LAUNCH+=(--cpu); fi
# A batch shell needs a bound step. A wrapper already inside a Slurm step can
# launch directly; preflight still checks the actual physical-core affinity.
STEP_ID="${SLURM_STEP_ID:-${SLURM_STEPID:-}}"
if [[ -n "${SLURM_JOB_ID:-}" && ( -z "$STEP_ID" || "$STEP_ID" == batch || "$STEP_ID" == extern ) ]]; then
    exec srun --cpu-bind=cores "${LAUNCH[@]}"
fi
exec "${LAUNCH[@]}"
