#!/usr/bin/env bash
# Source from a launcher after setting PROJECT_ROOT. No workload is started here.
set -euo pipefail
if [[ -f "$PROJECT_ROOT/.env" ]]; then
    set -a
    source "$PROJECT_ROOT/.env"
    set +a
fi
if [[ -d "${CONDA_ENV:-}" ]]; then
    export PATH="$CONDA_ENV/bin:/opt/slurm/default/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
    export LD_LIBRARY_PATH="$CONDA_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
elif [[ -f "${CONDA_ENV:-}" ]]; then
    source "$CONDA_ENV"
else
    echo 'CONDA_ENV must point to the mlir environment directory or activation script' >&2
    return 1
fi
export PYTHONPATH="${LLVM_BUILD_PATH:?}/tools/mlir/python_packages/mlir_core:$PROJECT_ROOT:$PROJECT_ROOT/rl_autoschedular${PYTHONPATH:+:$PYTHONPATH}"
if [[ -d "$PROJECT_ROOT/rl_autoschedular/archived" ]]; then
    export PYTHONPATH="$PYTHONPATH:$PROJECT_ROOT/rl_autoschedular/archived"
fi
