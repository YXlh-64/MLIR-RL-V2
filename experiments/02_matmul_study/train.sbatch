#!/usr/bin/env bash
#SBATCH --job-name=matmul-train
#SBATCH --partition=condo
#SBATCH --constraint=80g
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --output=experiments/02_matmul_study/logs/train_%j.out
#SBATCH --error=experiments/02_matmul_study/logs/train_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PROJECT_ROOT="$PWD"
source scripts/utils/environment.sh
export PYTHONUNBUFFERED=1
if [[ "${1:-}" == --dry-run ]]; then
    python scripts/data/prepare_benchmarks.py \
    --csv experiments/02_matmul_study/matmul_benchmarks.csv \
    --inventory experiments/01_performance_diagnosis/benchmark_inventory.csv \
    --category single_operations --operation linalg.matmul \
    --template experiments/02_matmul_study/config.json \
    --output experiments/02_matmul_study/results --dry-run
    exec bash scripts/train/train.sh experiments/02_matmul_study/config.json --gpu --dry-run
fi

# Staging is idempotent and checks that the CSV/config still match this run.
python scripts/data/prepare_benchmarks.py \
    --csv experiments/02_matmul_study/matmul_benchmarks.csv \
    --inventory experiments/01_performance_diagnosis/benchmark_inventory.csv \
    --category single_operations --operation linalg.matmul \
    --template experiments/02_matmul_study/config.json \
    --output experiments/02_matmul_study/results
python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise RuntimeError('Training requires a Slurm-allocated CUDA GPU')
gpu = torch.cuda.get_device_properties(0)
if gpu.total_memory < 64 * 1024**3:
    raise RuntimeError(f'At least 64 GiB GPU VRAM required; allocated {gpu.total_memory / 1024**3:.1f} GiB')
print(f'Training GPU: {gpu.name}; VRAM: {gpu.total_memory / 1024**3:.1f} GiB', flush=True)
PY

# Baselines and rollouts use this node's CPU; only the policy uses CUDA.
python scripts/baseline/measure_baselines.py \
    --manifest experiments/02_matmul_study/results/train/manifest.json \
    --workers 32 --retry-failed
python scripts/utils/benchmark_schedules.py \
    --training-artifacts experiments/02_matmul_study/results/train/agent/logs/executions \
    --manifest experiments/02_matmul_study/results/train/manifest.json \
    --output experiments/02_matmul_study/results/train/agent
bash scripts/train/train.sh experiments/02_matmul_study/results/train/config.json --gpu "$@"

# An orderly partial stop may exit zero: release dependent evaluation only when
# the configured final checkpoint really exists.
python - <<'PY'
import json
from pathlib import Path
config = json.loads(Path('experiments/02_matmul_study/results/train/config.json').read_text())
checkpoint = Path(config['results_dir']) / 'models' / f'model_{config["nb_iterations"]}.pt'
if not checkpoint.is_file():
    raise RuntimeError(f'Training stopped before its final checkpoint: {checkpoint}')
print(f'Final checkpoint: {checkpoint}', flush=True)
PY
