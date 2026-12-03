#!/bin/bash
# Submit blocks7 trainings (config/fusion/blocks7_<row>.json), each on the same resources:
#   compute + bergamo, 64 cores (8 programs x 8 OpenMP threads, through submit.sh), 32G, 3 days.
# They start after the data chain of run_blocks7.sh (afterok on its latest bench_json_blocks7 job).
# If that job already COMPLETED (and base_train.json exists), they are submitted without a dependency.
# Rows: A (v5 agent), B (prefuse), C (prefuse + all producers), D (all producers, no prefuse).
# Run from the repo root, on a login node, after run_blocks7.sh:
#   bash scripts/fusion_data/train_blocks7.sh            # rows A B C (the first submission, 2026-11-30)
#   bash scripts/fusion_data/train_blocks7.sh D          # only row D (added 2026-12-01)
#   bash scripts/fusion_data/train_blocks7.sh E E_rand   # learned / random producer subset (added 2026-12-03)
# A row whose results dir already exists is refused (train.py would stop anyway; use --resume by hand to continue).
set -eo pipefail
cd "$(dirname "$0")/../.."
RUNS=/scratch/mh8826/fusion_runs
if [[ $# -eq 0 ]]; then ROWS=(A B C); else ROWS=("$@"); fi
for row in "${ROWS[@]}"; do
    [[ -f config/fusion/blocks7_$row.json ]] || { echo "no config/fusion/blocks7_$row.json"; exit 1; }
    [[ ! -e $RUNS/blocks7_$row ]] || { echo "$RUNS/blocks7_$row exists: row $row was already started"; exit 1; }
done
JOBS=$RUNS/blocks7_jobs.txt
BASE=results/fusion_blocks7_results/baselines/mlir/base_train.json

DATA=$(awk '$3 == "bench_json_blocks7" {id=$4} END {print id}' "$JOBS" 2>/dev/null || true)
[[ -n $DATA ]] || { echo "no bench_json_blocks7 job in $JOBS: run scripts/fusion_data/run_blocks7.sh first"; exit 1; }
state=$(sacct -j "$DATA" -X -n -o State%20 | head -1 | tr -d ' ')
case $state in
    PENDING|RUNNING|REQUEUED|CONFIGURING) DEP=(--dependency="afterok:$DATA") ;;
    COMPLETED) [[ -f $BASE ]] || { echo "job $DATA COMPLETED but $BASE is missing"; exit 1; }; DEP=() ;;
    *) echo "data job $DATA is in state '$state': fix the data chain first (logs/fd_step_$DATA.*)"; exit 1 ;;
esac

echo "$(date '+%F %T') ---- train_blocks7.sh (data job $DATA, $state)" >> "$JOBS"
for row in "${ROWS[@]}"; do
    id=$(bash scripts/fusion_data/submit.sh --parsable "${DEP[@]}" --job-name="train-blocks7_$row" \
         --partition=compute --constraint=bergamo --cpus-per-task=64 --mem=32G --time=3-00:00:00 \
         scripts/train/train.sh "config/fusion/blocks7_$row.json")
    echo "$(date '+%F %T') train_blocks7_$row $id" >> "$JOBS"
    echo "train_blocks7_$row -> $id"
done
echo "Ids also in $JOBS. Progress: bash scripts/fusion_data/status_blocks7.sh"
