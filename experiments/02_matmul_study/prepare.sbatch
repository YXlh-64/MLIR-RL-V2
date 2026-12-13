#!/usr/bin/env bash
#SBATCH --job-name=matmul-prepare
#SBATCH --partition=compute
#SBATCH --constraint=jubail
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=experiments/02_matmul_study/logs/prepare_%j.out
#SBATCH --error=experiments/02_matmul_study/logs/pr
    --csv experiments/02_matmul_study/matmul_benchmarks.csv \
    --inventory experiments/01_performance_diagnosis/benchmark_inventory.csv \
    --category single_operations --operation linalg.matmul \
    --template experiments/02_matmul_study/config.json \
    --output experiments/02_matmul_study/results "$@"
