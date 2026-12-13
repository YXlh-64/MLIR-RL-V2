#!/usr/bin/env bash
#SBATCH --job-name=mlir-benchmark
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/benchmark_%j.out
#SBATCH --error=logs/benchmark_%j.err
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
cd "$PROJECT_ROOT"
if (($# == 0)); then
    echo 'Usage: sbatch [resource options] scripts/run.sh COMMAND [ARGUMENTS...]' >&2
    exit 2
fi
source scripts/utils/environment.sh
export PYTHONUNBUFFERED=1
exec "$@"
