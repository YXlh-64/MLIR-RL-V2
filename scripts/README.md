# Shared training and benchmark scripts

The default V6 workflow lives in shared scripts, uses
`config/v6/v6_training.json`, and writes to `results/v6_training/`.
It trains the policy on an A100 from scratch for 1,200 iterations on single
operations and blocks, with 12 physical CPU cores/OpenMP threads per benchmark. See
[the V6 manual](../docs/pipeline/V6_TRAINING.md), [shared commands](../docs/TRAINING_COMMANDS.md), the
[file-by-file workflow guide](../docs/pipeline/BENCHMARK_WORKFLOW.md), and the
[MatMul experiment](../experiments/02_matmul_study/README.md).

| Stage | Entry point | Purpose |
| --- | --- | --- |
| Prepare default V6 | `data/prepare_v6.sh` | Stage exactly `config/v6/v6_training_benchmarks.csv` through the generic CSV preparer, preserving its train/eval assignments. |
| Prepare explicit selection | `data/prepare_benchmarks.py` | Read inventory categories/operations or a predefined CSV split, validate and stage benchmarks. |
| Check execution | `utils/check_execution.sh` / `utils/check_execution.py` | Native OpenMP control plus in-process/fresh-process final-JIT placement checks. |
| Training baseline | `baseline/measure_baselines.sh` / `baseline/measure_baselines.py` | Resource-matched reference measurements under the selected input/execution protocol. |
| Train | `train/train.py` / `train/train.sh` | Configuration-selected training, resume and CPU/CUDA routing. |
| CPU continuation | `train/train_cpu.sh` | Four-CPU/32-GiB policy driver without a GPU request; resumes the latest checkpoint. |
| Evaluate / infer | `eval/evaluate_benchmarks.py` | Compatible V5/V6 checkpoints, default 12 physical cores/OpenMP threads, checked paired timings or `--schedule-only`. |
| Legacy evaluation CLI | `eval/eval.py` / `eval/eval.sh` | Adapt old checkpoint/dataset selections into the same checked evaluator; old baseline values and timing caches are not consumed. |
| Report/merge | `checkpoint/report.py` | Compatible saved campaigns, common-valid geometric means, coverage, CSVs and plots. |
| Launch a command | `run.sh` | Shared environment and Slurm wrapper for Python stages. |

The six default stage `.sh` files accept no arguments. Training requests one
A100 on `condo`/QoS `c2`, `jubail&80g`, four CPU cores/32 GiB and four days. Its
`execution_backend=dask` pool creates four compute/Jubail worker jobs on
medium QoS, each with 24 physical CPU cores/160 GiB and no GPU. Policy sampling
and PPO stay on the GPU driver; JSON benchmark payloads are dispatched to CPU
workers, with up to two disjoint 12-core native slots per worker and eight
overall, subject to memory admission. Model weights and CUDA tensors stay local
to the driver. The target is four workers and the minimum is one. Startup waits
up to 21,600 seconds (six hours) only for that minimum, validates all currently
connected workers, and starts with those available. New workers are validated
and join between iterations; pending additional jobs do not stall training.
The active batch keeps a fixed worker list and each PPO iteration still collects
64 benchmarks. Each worker's CPU model, compiler/source fingerprints and resource
budgets must match the baseline evidence. Distributed throughput remains unmeasured.

The five training jobs together request 100 CPUs and 672 GiB host RAM. The
default GPU driver adds one A100; the current CPU continuation uses
`train/train_cpu.sh` with four CPUs/32 GiB and no GPU resource directive. It
is prepared to restore checkpoint 753 and start at iteration 754. The previous
driver `19812061`, its four workers and dependent archive/evaluation jobs were
cancelled at the user's request; no replacement jobs have been submitted.
Each worker's 152-GiB admission budget covers two largest current estimates of
62.64 GiB each, including process overhead; this is not a measured peak-RAM bound.
Shared account caps, QoS limits, priority and matching node availability apply;
the slot count is not a throughput guarantee. Execution checks and baselines
remain CPU-only compute/Jubail jobs: execution checks use 24 cores/96 GiB and
baselines use 96 cores/256 GiB; preparation
is CPU only too. Evaluation requests 12 cores/256 GiB. The V6 manual provides
an `afterok` submission chain so each stage waits for its prerequisite to succeed.
`run.sh` remains a generic one-node, 32-CPU/128-GB wrapper; its resources differ.
Override resources through `sbatch` when deliberately selecting another profile.
The repaired V6 default uses reproducible positive read-only floating inputs,
zero output/reduction initializers and the recovered Llama epsilon scalar.
Its fresh-process native limit is 900 seconds and whole-worker limit is 1200
seconds. The current CSV omits the two expensive cases investigated in the
[historical recovery](../docs/pipeline/V6_TRAINING.md#historical-recovery-from-the-six-failed-baseline-cases).
Previous inactive training and diagnostic folders are preserved in the single
`results/v6_previous_runs_20261206.tar.gz` archive after cleanup. Use one canonical
active folder: export `RUN_ROOT="$PWD/results/v6_training"` and
`SANITY_OUTPUT="$RUN_ROOT/sanity"`, then submit standard preparation, sanity,
both baseline splits, training and evaluation through the documented dependency
chain. The new worker settings require fresh matching sanity evidence; the prior
verification is preserved in the recovery artifacts. Verified artifact archival
on 2026-12-09 reduced the file count from 1,206,798 to 469,783. The four-worker
recovery repeats archive/verify/remove on completed execution artifacts after
training and before held-out evaluation, preserving checkpoints and metrics.
Jobs and archival commands are recorded in `experiments.json` and
`results/v6_training/four_worker_pool_change.json`.
The elastic implementation's audited baseline/cache adoption is recorded in
`results/v6_training/elastic_pool_recovery/receipt.json`; prepared configs use
`train.elastic_pool_compat.json`. Both runtime/reporting source fingerprints and
the prepared configuration changed, so generate fresh sanity before a manual
restart. See the [five-stage resume commands](../docs/TRAINING_COMMANDS.md#resume).
The default preparation wrapper reads the CSV directly; no exclusion list
or case-specific configuration is needed. Old evidence/caches are not silently
reused, and the general memory estimator remains input-based.

The new pool lives in `train/dask_benchmarks.py`, alongside the existing
`train/benchmark_executor.py` worker path. Legacy policy-distribution settings
remain disabled (`dask_node_count=0`, `DASK_NODES=0`, `DASK_TRAINING_ONLY=1`);
`execution_backend=dask` independently selects native benchmark dispatch. A
separate local profile sets `execution_backend=local` and needs a 96-core/256-GiB
driver allocation, for example:

```bash
sbatch --cpus-per-task=96 --mem=256G scripts/train/train.sh /path/to/local/config.json
```

Legacy profiles without the
new backend key retain local execution. Both modes keep the policy/reward/action
implementation unchanged.
V6 requires GPU policy execution unless `--cpu` is explicit; `--gpu` remains an
explicit alias. Use `train/train_cpu.sh` for a CPU policy run; that launcher
contains no GPU resource directive. For a configuration selecting local execution:

```bash
sbatch --cpus-per-task=96 --mem=256G \
    scripts/train/train_cpu.sh /path/to/local/config.json
```

Actual model devices/GPU name are written to
`results_dir/training_device.json`; no runtime GPU validation was performed here.
Submit from the repository root and create the log directory before submission.
Inside an existing suitable allocation, use Bash or direct Python commands after
sourcing `scripts/utils/environment.sh` with `PROJECT_ROOT` set to the repository.

`scripts/utils/benchmark_{data,resources,metrics,runtime,backends}.py` share data
handling, scheduling, aggregation and native execution. The combined training
dispatcher/private worker is `train/benchmark_executor.py`. Native policy imports
remain deferred until a worker has loaded its configuration. Preparation does
not start baseline measurement, training or evaluation.
`scripts/utils/benchmark_schedules.py` writes compact `SCHEDULE.md` reports for
training and checked evaluation, with links to the detailed worker artifacts.

The frozen sampled V5/V6 comparison is experiment-specific and now lives at
`experiments/01_performance_diagnosis/compare_checkpoints.sbatch`.
The default profile is `config/v6/v6_training.json`; earlier profiles remain for
checkpoint/configuration compatibility and historical reproduction.
Existing output directories and architecture-specific checkpoints remain intact;
the historical autoregressive weights require their original code.

Both evaluation entry points use `--threads 12` by default, independently of a
checkpoint's historical training thread budget. Use `--threads N` to override;
`--workers auto` admits disjoint N-core slots subject to CPU and memory limits.
Policy inference uses one Torch thread and the original policy architecture;
the generated MLIR executes with the separately configured LLVM OpenMP team.
Strict loading rejects incompatible architecture/configuration pairs.

Use a bound Slurm step (`srun --cpu-bind=cores`) for direct evaluator commands.
The legacy `eval.sh` supplies that binding and requests 12 CPUs with
`--hint=nomultithread`; override its Slurm request when using a larger budget or
more concurrent workers. Neither path requires retraining. Both accept single
operations and blocks, measure original/scheduled code in the same slot, and
reject incompatible or unversioned evaluation artifacts. Legacy JSONs supply
membership only; original training checkpoints and caches remain untouched.
Old native evaluation log layouts and completion markers are not reused.

See the [manual V6 and checkpoint commands](../docs/pipeline/V6_TRAINING.md)
and `config/v6/checkpoints_existing.json` for existing weights and inference-only
scheduling. No tests, scripts or jobs have been executed to validate the new
defaults during implementation. Legacy baseline tools,
JSON splitting, setup checks and plotting utilities remain available.
Dataset extraction/generation stays under `data_utils/`.
Historical scripts remain in [the archive](archived/README.md).
