#!/usr/bin/env bash
#SBATCH --job-name=matmul-eval
#SBATCH --partition=compute
#SBATCH --constraint=bergamo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=experiments/02_matmul_study/logs/eval_%j.out
#SBATCH --error=experiments/02_matmul_study/logs/eval_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PROJECT_ROOT="$PWD"
source scripts/utils/environment.sh
export PYTHONUNBUFFERED=1
ITERATION="${1:-$(python -c 'import json; print(json.load(open("experiments/02_matmul_study/config.json"))["nb_iterations"])')}"
[[ "$ITERATION" =~ ^[0-9]+$ ]] || { echo 'Usage: eval.sbatch [ITERATION] [evaluation options]' >&2; exit 2; }
if (($#)); then shift; fi
CHECKPOINT="experiments/02_matmul_study/results/train/agent/models/model_${ITERATION}.pt"
OUTPUT="experiments/02_matmul_study/results/evaluation/model_${ITERATION}"
python scripts/data/prepare_benchmarks.py \
    --csv experiments/02_matmul_study/matmul_benchmarks.csv \
    --inventory experiments/01_performance_diagnosis/benchmark_inventory.csv \
    --category single_operations --operation linalg.matmul \
    --template experiments/02_matmul_study/config.json \
    --output experiments/02_matmul_study/results
[[ -f "$CHECKPOINT" ]] || { echo "Missing checkpoint: $CHECKPOINT" >&2; exit 2; }

# Populate the held-out baseline JSON for the standard agent config as well.
python scripts/baseline/measure_baselines.py \
    --manifest experiments/02_matmul_study/results/eval/manifest.json \
    --workers "${SLURM_CPUS_PER_TASK:-4}" --retry-failed
STATUS=0
python scripts/eval/evaluate_benchmarks.py \
    --manifest experiments/02_matmul_study/results/eval/manifest.json \
    --config experiments/02_matmul_study/results/train/config.json \
    --checkpoint "$CHECKPOINT" --output "$OUTPUT/evaluation" \
    --threads 1 --workers 1 "$@" || STATUS=$?
if [[ -f "$OUTPUT/evaluation/campaign.json" && -f "$OUTPUT/evaluation/evaluations.json" ]]; then
    python scripts/checkpoint/report.py \
        --evaluation "$OUTPUT/evaluation" \
        --manifest experiments/02_matmul_study/results/eval/manifest.json \
        --output "$OUTPUT/report"
elif ((STATUS == 0)); then
    echo 'Evaluation produced no campaign records.' >&2
    exit 1
fi
exit "$STATUS"
