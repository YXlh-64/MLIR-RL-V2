#!/usr/bin/env bash
#SBATCH --job-name=mlir-train-cpu
#SBATCH --partition=compute
#SBATCH --qos=medium
#SBATCH --constraint=jubail
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=4-00:00:00
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
exec bash "$PROJECT_ROOT/scripts/train/train.sh" --cpu "$@"
