#!/bin/bash
#SBATCH --job-name=fd-base-blocks7
#SBATCH --partition=compute
#SBATCH --constraint=bergamo
#SBATCH --cpus-per-task=64
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/fd_base_blocks7_%j.out
#SBATCH --error=logs/fd_base_blocks7_%j.err
# root_exec_time of every UNFUSED 7-op block, on the training node type (compute + bergamo, 64 cores),
# with baseline_fullmodels.py (v5+ Execution API), as baselines_units.sbatch. Resumable: finished
# blocks are skipped. Output: results/fusion_blocks7_results/baselines/mlir/all_blocks.json ({block: ns}, -1 = failed).
set -eo pipefail   # no -u: conda activate reads unset variables
source scripts/fusion_data/sbatch/_env.sh
OUT=results/fusion_blocks7_results/baselines/mlir
mkdir -p "$OUT"
python scripts/baseline/baseline_fullmodels.py --models-dir data/fusion_blocks7/blocks \
    --pattern "*_block7_*.mlir" --output "$OUT/all_blocks.json" --timeout 300
