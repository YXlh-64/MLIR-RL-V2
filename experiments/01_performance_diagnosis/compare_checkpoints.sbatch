#!/usr/bin/env bash
#SBATCH --job-name=exp01-model1000
#SBATCH --partition=compute
#SBATCH --constraint=bergamo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/compare_%j.out
#SBATCH --error=logs/compare_%j.err
set -euo pipefail
# Submit from the repository root: sbatch experiments/01_performance_diagnosis/compare_checkpoints.sbatch
# Preview: bash experiments/01_performance_diagnosis/compare_checkpoints.sbatch --dry-run
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
cd "$PROJECT_ROOT"
OUTPUT="experiments/01_performance_diagnosis/results/model_1000_all_backends"
SAMPLES="experiments/01_performance_diagnosis/sampled_benchmarks.csv"
CHECKPOINT_MANIFEST="config/v6/checkpoints_model_1000.json"
DRY_RUN=0
EVAL_ARGS=()
while (($#)); do
    case "$1" in
        --output|--samples|--checkpoint-manifest)
            [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
            case "$1" in
                --output) OUTPUT="$2" ;;
                --samples) SAMPLES="$2" ;;
                --checkpoint-manifest) CHECKPOINT_MANIFEST="$2" ;;
            esac
            shift 2 ;;
        --threads|--warmup|--repeats|--trials|--correctness-cases|--seed|--timeout|--rtol|--atol|--tensorflow-python|--profile-seconds|--profile-repeats|--max-input-mib|--max-source-mib)
            [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
            EVAL_ARGS+=("$1" "$2"); shift 2 ;;
        --no-perf|--retry-failed) EVAL_ARGS+=("$1"); shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --help|-h)
            echo 'Usage: compare_checkpoints.sbatch [--output DIR] [--samples CSV] [--checkpoint-manifest JSON] [--dry-run]'
            echo 'Runs MLIR baseline, MLIR RL, PyTorch eager, TorchInductor and TensorFlow XLA.'
            echo 'Options: --threads --warmup --repeats --trials --correctness-cases --seed --timeout --rtol --atol --tensorflow-python --profile-seconds --profile-repeats --max-input-mib --max-source-mib --no-perf --retry-failed'
            exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
source scripts/utils/environment.sh
export PYTHONUNBUFFERED=1
[[ -f "$SAMPLES" ]] || { echo "Missing sample CSV: $SAMPLES" >&2; exit 2; }
[[ -f "$CHECKPOINT_MANIFEST" ]] || { echo "Missing checkpoint manifest: $CHECKPOINT_MANIFEST" >&2; exit 2; }
POLICY_VALUES="$(python - "$CHECKPOINT_MANIFEST" <<'PY_POLICY'
import json
import sys
policies = json.load(open(sys.argv[1]))
if len(policies) != 1:
    sys.exit('The five-backend launcher requires exactly one checkpoint in its manifest.')
print(policies[0]['checkpoint'], policies[0]['config'], sep='\t')
PY_POLICY
)"
IFS=$'\t' read -r CHECKPOINT POLICY_CONFIG <<< "$POLICY_VALUES"
[[ -f "$CHECKPOINT" ]] || { echo "Missing checkpoint: $CHECKPOINT" >&2; exit 2; }
[[ -f "$POLICY_CONFIG" ]] || { echo "Missing policy config: $POLICY_CONFIG" >&2; exit 2; }
if [[ -n "${TF_BENCH_PYTHON:-}" ]]; then
    EVAL_ARGS=(--tensorflow-python "$TF_BENCH_PYTHON" "${EVAL_ARGS[@]}")
fi
EVALUATE=(python experiments/01_performance_diagnosis/execution_profiling.py run
          --category single_operations --samples "$SAMPLES"
          --checkpoint "$CHECKPOINT" --config "$POLICY_CONFIG" --output "$OUTPUT"
          --threads 8 --methods mlir_baseline mlir_rl torch_eager torch_inductor tensorflow_xla
          "${EVAL_ARGS[@]}")
printf 'Comparison command: '; printf '%q ' "${EVALUATE[@]}"; printf '\n'
if ((DRY_RUN)); then
    "${EVALUATE[@]}" --dry-run
    echo 'Defaults: 8 threads, sequential workers, 5 warmups, 5 timed calls, 3 trials, 3 correctness cases, seed 2026.'
    echo 'Dry run: no files written and no benchmark execution.'
    exit 0
fi
STATUS=0
if "${EVALUATE[@]}"; then
    STATUS=0
else
    STATUS=$?
fi
# Preserve coverage and partial-schedule visibility even if some backends failed.
CAMPAIGN_DIR="$OUTPUT/single_operations"
if [[ -f "$CAMPAIGN_DIR/campaign.json" && -f "$CAMPAIGN_DIR/comparison.csv" ]]; then
    python - "$CAMPAIGN_DIR" "$SAMPLES" <<'PY_REPORT'
import csv
import json
import math
from pathlib import Path
import sys

root = Path(sys.argv[1])
campaign = json.loads((root / 'campaign.json').read_text())
with (root / 'comparison.csv').open(newline='') as stream:
    rows = list(csv.DictReader(stream))
methods = campaign['methods']
with Path(sys.argv[2]).open(newline='') as stream:
    selected = {(row['dataset'], row['benchmark']) for row in csv.DictReader(stream)
                if row['category'] == 'single_operations'}
valid = {method: {} for method in methods}
partial, unknown, seen_rl = [], [], set()
for row in rows:
    identity = row['dataset'], row['benchmark']
    try:
        speedup = float(row['median_validated_speedup'])
    except (ValueError, TypeError):
        speedup = math.nan
    if int(row['valid_trials']) == campaign['trials'] and math.isfinite(speedup) and speedup > 0:
        valid[row['method']][identity] = speedup
    if row['method'] == 'mlir_rl':
        seen_rl.add(identity)
        path = root / row['artifacts'] / 'methods/mlir_rl/result.json'
        status = json.loads(path.read_text()).get('schedule_status') if path.is_file() else None
        if status == 'partial':
            partial.append('/'.join(identity))
        elif status != 'applied':
            unknown.append('/'.join(identity))
unknown.extend('/'.join(identity) for identity in sorted(selected - seen_rl))
common = set.intersection(*(set(values) for values in valid.values()))
lines = ['# Geometric mean speedups', '',
    f'All-five-backend common valid benchmarks: {len(common)}/{len(selected)}.',
    'Geometric means use only benchmarks with all correctness-validated trials in every backend.', '',
    '| Backend | Valid benchmarks | Common-set geometric speedup over MLIR baseline |',
    '| --- | --- | --- |']
for method in methods:
    value = math.exp(math.fsum(math.log(valid[method][key]) for key in common) / len(common)) if common else None
    display = f'{value:.4f}×' if value is not None else 'N/A'
    lines.append(f'| {method} | {len(valid[method])}/{len(selected)} | {display} |')
lines.extend(['', f'RL partial schedules: {len(partial)}. Unknown schedule status: {len(unknown)}.',
    'A validated partial schedule measures the code after its recorded fallbacks; it does not mean every requested transformation applied.'])
lines.extend(f'- partial: `{name}`' for name in partial)
lines.extend(f'- unknown: `{name}`' for name in unknown)
lines.extend(['', 'See comparison.csv for per-backend failures and artifacts/ for action outcomes, diagnostics and generated code.'])
(root / 'geometric_means.md').write_text('\n'.join(lines) + '\n')
print(root / 'geometric_means.md')
PY_REPORT
elif ((STATUS == 0)); then
    echo 'Evaluation produced no campaign records to report.' >&2
    exit 1
fi
exit "$STATUS"
