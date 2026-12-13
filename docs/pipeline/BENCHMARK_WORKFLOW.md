# Shared benchmark workflow

The default V6 workflow uses `config/v6/v6_training.json` and
`results/v6_training/`, with 1,200 fresh iterations on single operations and
blocks and 12 physical cores/OpenMP threads per benchmark. The complete manual
stage sequence and pending verification are in [V6_TRAINING.md](V6_TRAINING.md).
Shared entry points also accept explicit manifests, profiles and output paths.
General commands are in [TRAINING_COMMANDS.md](../TRAINING_COMMANDS.md); the MatMul study's commands
and Slurm dependencies are in [its README](../../experiments/02_matmul_study/README.md).

## Public stages

| File | Responsibility |
| --- | --- |
| [`scripts/data/prepare_v6.sh`](../../scripts/data/prepare_v6.sh) | Default V6 CSV staging through the generic preparer, preserving `config/v6/v6_training_benchmarks.csv` membership and split assignments. Direct `prepare_v6.py` remains an optional split generator. |
| [`scripts/data/prepare_benchmarks.py`](../../scripts/data/prepare_benchmarks.py) | Select inventory categories/operation types or read an existing CSV split; validate identities and MatMul dimensions; stage each selection. No compiler execution. |
| [`scripts/utils/check_execution.py`](../../scripts/utils/check_execution.py) / [`check_execution.sh`](../../scripts/utils/check_execution.sh) | Check the actual native OpenMP team and final V6 JIT placement through both worker execution paths. |
| [`scripts/baseline/measure_baselines.py`](../../scripts/baseline/measure_baselines.py) / [`measure_baselines.sh`](../../scripts/baseline/measure_baselines.sh) | Measure reference times in isolated workers; save resource/source/compiler metadata and failure coverage for both default splits. |
| [`scripts/train/train.py`](../../scripts/train/train.py) | Existing configuration-selected training driver; installs manifest-based execution when requested. Learning and policy code remain in the selected agent package. |
| [`scripts/train/train.sh`](../../scripts/train/train.sh) | Default V6 training when called without arguments; explicit configuration, compatible resume and CPU/CUDA routing remain available. |
| [`scripts/eval/evaluate_benchmarks.py`](../../scripts/eval/evaluate_benchmarks.py) | Strictly load one or several checkpoints, generate shared seeded fixtures, infer schedules, check outputs and collect paired repeated timings. |
| [`scripts/eval/eval.sh`](../../scripts/eval/eval.sh) / [`legacy_evaluation.py`](../../scripts/eval/legacy_evaluation.py) | Default final-checkpoint evaluation with no arguments, or adapt explicit legacy checkpoint/membership selectors into the same checked runner. |
| [`scripts/checkpoint/report.py`](../../scripts/checkpoint/report.py) | Validate and merge saved campaigns; produce geometric means and coverage. Adding `--manifest` also produces per-operation/per-benchmark CSVs and PNG plots. No benchmark execution. |
| [`scripts/run.sh`](../../scripts/run.sh) | Source the shared environment and execute a command in Bash or Slurm. Replaces separate baseline/evaluation environment wrappers. Default request: one node, 32 CPUs, 128 GB host RAM; override resources explicitly. |

The default `.sh` stage launchers require no arguments. Preparation reads the
canonical profile, execution checks/baselines/training use its generated configs,
and evaluation selects its final checkpoint and held-out manifest. Baselines
and checks request 96 physical cores/256 GiB on Jubail. Training uses an A100
driver with 4 CPU cores/32 GiB and eight 24-core/96-GiB Dask CPU workers,
each admitting at most two 12-core benchmark slots subject to RAM limits.
Evaluation requests 12 cores/256 GiB and defaults to one measurement worker.
Submit the stages using the manual's `afterok` chain to keep them sequential.

Generic `prepare_benchmarks.py` preparation requires `--inventory`, `--template`
and `--output`. Use
`--category single_operations` for the complete standalone-operation inventory,
or explicitly select `multi_operation_blocks`. Both categories retain all
selected rows, including duplicate-content sampling multiplicity. Full models
are explicitly unsupported by this preparation path; the diagnosis experiment
retains its separate full-model orchestration. An inventory containing unselected
full models requires an explicit category filter.

`--csv` consumes an existing `dataset,benchmark,split` selection. Both `train`
and `eval` must be nonempty; duplicate identities and identical contents across
splits are rejected. Standalone MatMul cases additionally reject matching
operand shapes/dtypes across splits and verify supplied `M,N,K` against source
types. This generic preparer consumes membership rather than choosing it;
`prepare_v6.py` supplies the default grouped, seeded split. Preparation writes inventory snapshots,
source hashes, manifests, symlinks and concrete configurations outside `data/`.
It preserves template architecture, seed and learning settings while setting
paths and single-node execution settings. Repeating compatible preparation is
idempotent; changed manifests/configurations require another output directory.

## Internal helpers

| File | Responsibility |
| --- | --- |
| [`scripts/utils/benchmark_data.py`](../../scripts/utils/benchmark_data.py) | Inventory validation, stable benchmark identities, source/compiler hashes, staging and JSON artifacts. |
| [`scripts/utils/benchmark_resources.py`](../../scripts/utils/benchmark_resources.py) | Discover allocated CPUs/RAM, admit workers to disjoint CPU slots within estimated RAM, and validate training baseline compatibility. |
| [`scripts/utils/benchmark_cache.py`](../../scripts/utils/benchmark_cache.py) | Resource/source/compiler context prefixes and cache sidecars; preserve and reject incompatible timing artifacts. |
| [`scripts/utils/benchmark_metrics.py`](../../scripts/utils/benchmark_metrics.py) | Global and per-operation geometric means, common valid coverage and failed/missing counts. Pure aggregation. |
| [`scripts/utils/benchmark_schedules.py`](../../scripts/utils/benchmark_schedules.py) | Bounded training schedule index and `SCHEDULE.md`; evaluation choices, application outcomes and artifact links in the Experiment 01 expandable format. |
| [`scripts/utils/benchmark_runtime.py`](../../scripts/utils/benchmark_runtime.py) | Shared subprocess lifetime/deadlines, progress artifacts, fixture preparation, schedule application, output comparison and timing. Native imports occur inside worker functions. |
| [`scripts/utils/benchmark_backends.py`](../../scripts/utils/benchmark_backends.py) | MLIR execution and checked translation of actual MLIR graphs to framework references; reused by evaluation and diagnosis. |
| [`scripts/train/benchmark_executor.py`](../../scripts/train/benchmark_executor.py) | Combined training dispatcher and private worker. Serialize sampled actions, admit CPU/RAM work, execute each schedule in a fresh interpreter, return rewards/cache data and preserve actual executed actions. It contains no PPO updates. |
| [`utils/implementation.py`](../../utils/implementation.py) | Existing policy selection/import resolution and artifact naming; also locates implementation source directories without importing a policy. |
| [`scripts/utils/environment.sh`](../../scripts/utils/environment.sh) | Source `.env` through Bash and configure Conda, native library paths and imports. Starts no workload itself. |

The combined executor still has two roles in one file: the training driver calls
`install_dispatch`, while a separate interpreter invokes its private `_worker`.
Combining files preserves isolation from native crashes and compiler hangs.
This dispatcher currently supports V6 on a single node with Dask disabled.
The generic filenames do not add support for other learning implementations.

The shared runtime and global execution checker do not import an experiment.
The native OpenMP control source/compiler helper live in `benchmark_runtime.py`;
Experiment 01 keeps compatible aliases alongside sampling, orchestration and
compilation reporting. Its compilation driver passes a callback to the runtime.
The sampled checkpoint launcher lives at
[`experiments/01_performance_diagnosis/compare_checkpoints.sbatch`](../../experiments/01_performance_diagnosis/compare_checkpoints.sbatch).

## Measurement contracts

Training baselines preserve the legacy protocol: zero inputs, two internal timer
samples, their median, and no excluded warmup. They are not numerical-correctness
certificates. Failed baselines remain nonpositive and prevent training. Baseline
metadata must match the current CPU model, compiler/tools, policy/runtime sources,
inventory, preprocessing, physical-core resource protocol and configured execution
thread budget. Default V6 baselines use 12 threads and are regenerated under
the new result namespace; old single-thread timings are not reused.

Checked evaluation uses the same nonzero seeded inputs for every checkpoint,
strict weight loading, evaluation mode, disabled gradients and greedy actions.
Defaults are three correctness cases, five warmups, five timed calls and
three trials, with one measurement worker and 12 physical cores/OpenMP threads.
`--threads N` overrides the budget independently of historical training settings;
`--workers auto` uses disjoint slots subject to CPU/RAM admission. Speedup is
unoptimized MLIR host-call latency divided by scheduled MLIR host-call latency.
Each benchmark uses the median trial speedup. Training baseline times are not
reused as evaluation reference times.

Policy implementation selection and execution implementation are separate:
the default executor follows each V5/V6 policy's implementation, and an explicit
`--executor-implementation` override is recorded in the protocol. Strict loading
retains the checkpoint's original architecture. `--schedule-only` saves greedy
whole-benchmark schedules without performance measurements. Both the direct
and legacy CLIs use this checked runner; historical baseline JSON values are
discarded when adapting legacy membership. The optional framework reference compares the actual MLIR
graph rather than an unrelated canonical model. Unsupported references and
missing constants remain explicit failures/limitations.

For valid per-benchmark speedups `s`, the aggregate is `exp(mean(log(s)))`.
Multiple checkpoints use their common valid benchmark intersection; failed,
missing, nonpositive and nonfinite values are excluded and reported. A complete
suite geometric mean exists only when every selected benchmark is valid.
Multi-operation blocks appear in each contained operation-type group, while
the global mean counts each benchmark once. Per-type groups therefore overlap.

Reports reject duplicate checkpoint/benchmark pairs, different input fixtures,
or mismatched protocols, hardware, inventory and runtime/compiler fingerprints.
Full reports also verify the supplied manifest hash. Older output artifacts
remain intact. Runtime fingerprints change with this consolidation, so new
measurements require fresh output directories and cannot be merged with older
campaigns under a different runtime fingerprint. Existing configurations using
`single_operations_manifest` still work; new preparation writes
`benchmark_manifest`.

CPU/RAM admission estimates are scheduling heuristics rather than peak-memory
guarantees. Large workloads remain visible as resource failures. Evaluation
persists input/output fixtures, which can cost substantially more storage than
zero-input training baselines. Native workers have deadline-bound process
groups, cleaned up on success, crash or timeout; their logs and last completed
stage remain under the configured output directory.

## Consolidation map

| Previous files | Replacement |
| --- | --- |
| `prepare_single_operations.py` and MatMul `prepare.py` | `scripts/data/prepare_benchmarks.py` |
| `baseline_single_operations.py` | `scripts/baseline/measure_baselines.py` |
| `eval_single_operations.py` | `scripts/eval/evaluate_benchmarks.py` |
| Specialized baseline/evaluation environment wrappers | Shared stage `.sh` files or `scripts/run.sh COMMAND ...` for explicit selections |
| `utils/single_operations_training.py` and `scripts/train/execute_benchmark.py` | `scripts/train/benchmark_executor.py` |
| `utils/single_operations.py` and `utils/checkpoint_comparison.py` | Data, resource and metric helpers under `scripts/utils/`; implementation lookup moved to `utils/implementation.py` |
| `compare_checkpoints.py` and `report_comparison.py` | `scripts/checkpoint/report.py` |
| Experiment 01 shared runtime/backend code | `scripts/utils/benchmark_runtime.py` and `benchmark_backends.py` |

Legacy evaluation arguments now adapt to the checked evaluator; original
training results, caches and checkpoint-side completion markers are preserved.
Specialized baseline tools, versioned policy packages and saved results retain
their distinct responsibilities. Historical
autoregressive checkpoints still require their original architecture (commit
`1288d1e`); this workflow consolidation does not migrate model weights.
