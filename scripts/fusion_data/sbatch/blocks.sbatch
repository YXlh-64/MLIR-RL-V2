#!/bin/bash
#SBATCH --job-name=fd-blocks7
#SBATCH --partition=compute
#SBATCH --constraint=bergamo
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/fd_blocks7_%j.out
#SBATCH --error=logs/fd_blocks7_%j.err
# Producer-keeping 7-op blocks (fusion/blocks.py, leakage guard always on) + sampling weights.
# Writes data/fusion_blocks7/blocks/*.mlir, blocks/blocks_manifest.json, data/fusion_blocks7/sampling_weights.json
# and build_errors.json. Extra arguments go to `build_blocks.py build` (e.g. --only resnet18).
set -eo pipefail   # no -u: conda activate reads unset variables
source scripts/fusion_data/sbatch/_env.sh
python scripts/fusion_data/build_blocks.py build --size 7 "$@"
