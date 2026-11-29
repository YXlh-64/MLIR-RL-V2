#!/bin/bash
# Data chain of the blocks7 rows (A, B, C), submitted at once with Slurm dependencies (afterok):
#   build_blocks7 (all enabled + validated models; models already in the manifest are skipped)
#     -> baselines_blocks7 (64 cores, 8 OpenMP threads per program, resumable)
#     -> split (once; skipped if data/fusion_blocks7/split.json exists)   [after build]
#     -> bench_json -> results/fusion_blocks7_results/baselines/mlir/base_train.json, base_val.json
# Run once, from the repo root, on a login node:   bash scripts/fusion_data/run_blocks7.sh
# Then: bash scripts/fusion_data/train_blocks7.sh (waits for bench_json). Progress: bash scripts/fusion_data/status_blocks7.sh
# Job ids go to /scratch/mh8826/fusion_runs/blocks7_jobs.txt. A failed job leaves its dependents pending
# with reason DependencyNeverSatisfied (squeue).
set -eo pipefail
cd "$(dirname "$0")/../.."
RUNS=/scratch/mh8826/fusion_runs
JOBS=$RUNS/blocks7_jobs.txt
SB=scripts/fusion_data/sbatch
mkdir -p "$RUNS" logs

submit() {   # submit NAME <sbatch args...>  -> sets LAST to the job id
    LAST=$(sbatch --parsable "${@:2}")
    echo "$(date '+%F %T') $1 $LAST" >> "$JOBS"
    echo "$1 -> $LAST"
}

echo "$(date '+%F %T') ---- run_blocks7.sh" >> "$JOBS"
submit build_blocks7 $SB/blocks.sbatch;                                                        BUILD=$LAST
submit baselines_blocks7 --dependency="afterok:$BUILD" $SB/baselines_blocks7.sbatch;           BASE=$LAST
submit split_blocks7 --dependency="afterok:$BUILD" $SB/step.sbatch bash -c \
    '[[ -f data/fusion_blocks7/split.json ]] && echo "split.json exists, kept" || python scripts/fusion_data/build_blocks.py split'
SPLIT=$LAST
submit bench_json_blocks7 --dependency="afterok:$BASE:$SPLIT" $SB/step.sbatch \
    python scripts/fusion_data/build_blocks.py bench-json --times results/fusion_blocks7_results/baselines/mlir/all_blocks.json
echo "Submitted; ids in $JOBS. Next: bash scripts/fusion_data/train_blocks7.sh"
