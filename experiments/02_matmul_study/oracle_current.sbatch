#!/usr/bin/env bash
#SBATCH --job-name=matmul-oracle-1200
#SBATCH --partition=compute
#SBATCH --qos=medium
#SBATCH --constraint=bergamo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --hint=nomultithread
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=experiments/02_matmul_study/logs/oracle_current_%j.out
#SBATCH --error=experiments/02_matmul_study/logs/oracle_current_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PROJECT_ROOT="$PWD"
source scripts/utils/environment.sh
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export DASK_NODES=0 DASK_TRAINING_ONLY=1 CUDA_VISIBLE_DEVICES=''
# Inference is serial; the shared runtime sets each native benchmark's team.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_DYNAMIC=FALSE OMP_PROC_BIND=false MKL_DYNAMIC=false
unset OMP_PLACES KMP_AFFINITY KMP_HW_SUBSET GOMP_CPU_AFFINITY
unset BLIS_ARCH_TYPE BLIS_JC_NT BLIS_PC_NT BLIS_IC_NT BLIS_JR_NT BLIS_IR_NT
ORACLE_THREADS="${ORACLE_THREADS:-12}"
ORACLE_RUN="${ORACLE_RUN:-experiments/02_matmul_study/results/oracles/model_1200_threads12}"
ORACLE_CHECKPOINT="${ORACLE_CHECKPOINT:-results/v6_training/train/agent/models/model_1200.pt}"
ORACLE_CONFIG="${ORACLE_CONFIG:-results/v6_training/train/config.json}"
export BLIS_NUM_THREADS="$ORACLE_THREADS"
[[ -f "$ORACLE_RUN/selection/manifest.json" ]] || {
    echo "Missing prepared twenty-case manifest: $ORACLE_RUN/selection/manifest.json" >&2
    exit 2
}
[[ -f experiments/02_matmul_study/deps/blis/lib/blis_metadata.so ]] || {
    echo 'Build BLIS and its metadata helper with build_oracles.sh first.' >&2
    exit 2
}
srun --cpu-bind=cores python scripts/eval/evaluate_benchmarks.py \
    --manifest "$ORACLE_RUN/selection/manifest.json" \
    --config "$ORACLE_CONFIG" --checkpoint "$ORACLE_CHECKPOINT" \
    --output "$ORACLE_RUN/frozen_evaluation" \
    --threads "$ORACLE_THREADS" --workers 1 --memory-gib 64 \
    --warmup 5 --repeats 10 --trials 3 --correctness-cases 3 \
    --seed 2026 --timeout 1800 --schedule-only
srun --cpu-bind=cores python experiments/02_matmul_study/oracle_benchmarks.py \
    --evaluation "$ORACLE_RUN/frozen_evaluation" \
    --manifest "$ORACLE_RUN/selection/manifest.json" \
    --output "$ORACLE_RUN/measurements" --methods mlir_rl blis --timeout 1800 "$@"
