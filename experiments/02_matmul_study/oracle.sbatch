#!/usr/bin/env bash
#SBATCH --job-name=matmul-oracles
#SBATCH --partition=compute
#SBATCH --qos=c2
#SBATCH --constraint=bergamo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=experiments/02_matmul_study/logs/oracle_%j.out
#SBATCH --error=experiments/02_matmul_study/logs/oracle_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PROJECT_ROOT="$PWD"
source scripts/utils/environment.sh
export PYTHONUNBUFFERED=1
# Reserve 32 CPUs as requested; measurements retain evaluation's ONE thread.
# Disallow inherited vendor tuning/architecture overrides in all child workers.
unset BLIS_ARCH_TYPE BLIS_JC_NT BLIS_PC_NT BLIS_IC_NT BLIS_JR_NT BLIS_IR_NT
unset OPENBLAS_CORETYPE OPENBLAS_L2_SIZE OPENBLAS_BLOCK_FACTOR GOTO_NUM_THREADS
export BLIS_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1
export OPENBLAS_MAIN_FREE=1 OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE
bash experiments/02_matmul_study/build_oracles.sh
python -m unittest discover -s experiments/02_matmul_study -p test_oracles.py -v
python experiments/02_matmul_study/oracle_benchmarks.py "$@"
