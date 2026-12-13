# V6 training, evaluation and inference

This is the default V6 workflow. Its source configuration is [config/v6/v6_training.json](../../config/v6/v6_training.json). All stages use one canonical run folder, `results/v6_training/`. The standard preparation wrapper reads the CSV selection below; later shared stage scripts select its generated configuration through `RUN_ROOT`. The dependency chain keeps stages sequential.

The default is fresh training for 1,200 iterations on single operations and multi-operation blocks. The policy and PPO update stay on one A100 GPU; a Dask execution pool sends native benchmark work to four CPU jobs with 24 physical cores and 160 GiB each. Each compiled benchmark executes on 12 physical CPU cores/OpenMP threads, with up to eight benchmarks across the pool. The current V6 architecture, independent tiling heads, state representation, actions, legality masks, PPO settings and rewards remain unchanged. Historical configurations and checkpoints remain available for compatibility; they are not the new training default.


The current prepared continuation uses `scripts/train/train_cpu.sh`, a 4-CPU/
32-GiB compute/medium/Jubail driver with no GPU resource directive. It restores
checkpoint 753 and resumes at iteration 754; the original `train.sh` GPU default
remains separate. The four-worker target totals 100 CPUs/672 GiB across five
jobs, while the elastic minimum is one validated worker. The six-hour startup
limit applies only to that minimum. The elastic profile is prepared but not
launched: driver `19812061`, its four worker jobs, archive `19812067`, held-out
evaluation `19812072` and full-model evaluation `19812073` were cancelled at the
user's request; no replacement jobs have been submitted. On 2026-12-09, verified
archival of completed execution artifacts reduced the file count from 1,206,798
to 469,783. Checkpoints, metrics, diagnostics and central timings remain in
place. The recovery chain includes a second verified archival step after
training and before held-out evaluation to preserve file-count headroom; see
`results/v6_training/four_worker_pool_change.json` and `experiments.json`.

[v6_current_features.json](../../config/v6/v6_current_features.json) and
[v6_single_operations.json](../../config/v6/v6_single_operations.json) retain their
historical paths/settings for matching checkpoints. New default training uses
`v6_training.json`.

For the already prepared run, use the direct `sbatch` commands in
[TRAINING_COMMANDS.md](../TRAINING_COMMANDS.md#retry-the-prepared-v6-run).
The [resume commands](../TRAINING_COMMANDS.md#resume) queue fresh sanity, CPU
training, verified artifact archival, held-out evaluation and full-model evaluation with `afterok`
dependencies. Training preflight validates matching completed sanity evidence;
missing evidence must be generated before either CPU or GPU training. Source, compiler and
configuration guards stay in force. Training job `19746977` exposed a positional
constructor-argument mismatch with installed `dask-jobqueue 0.9.0`; the wrapper
now forwards `*args` and `**kwargs`. Sanity job `19747083` completed successfully
for that earlier configuration, but its evidence is stale after changing to two
160-GiB workers and is preserved in `sanity_before_two_worker_pool`. Fresh sanity
is required at the canonical path before training. The later training job
`19747155` timed out after only two of eight workers arrived within 1,800 seconds;
the shared account RAM cap prevented full startup. Evaluation requests medium
QoS and 72 hours, with a default 3,600-second worker timeout (or a larger training
worker limit); `evaluation_timeout_seconds` is an explicit configuration override.
Storage retention/quota needs review before the long run; these launchers
preserve the existing correctness and artifact protocol.

Current prepared configs use the explicitly documented derived baseline copies
`train.elastic_pool_compat.json`. All 9,445 timing values are byte-identical
to the originals; native measurement conditions remain unchanged. The elastic
startup/reporting baseline and cache adoption is recorded in
`results/v6_training/elastic_pool_recovery/receipt.json`. Earlier constructor and
scheduler-identity receipts, original timing files, metadata and prior
sanity/cache evidence remain preserved. The two changed runtime/reporting source
fingerprints and the prepared configuration require fresh sanity before restart.
Strict guards remain enabled. These adopted timing files are read-only inputs;
new baseline measurements require a fresh output, rather than retrying against
compatibility metadata.

## Current run: CSV selection

The current [selection CSV](../../config/v6/v6_training_benchmarks.csv) retains the
established split with only these two training rows removed:

- `dibaryon_dibaryon_96__mlir_rl_v1_paper`
- `dibaryon_hexaquark_256__mlir_rl_v1_paper`

Both are multi-operation blocks. The CSV retains every other row's established
split. The existing generic CSV preparer stages exactly that selection, without
an exclusion list or case-specific code/configuration. Dataset payloads, the
inventory catalog, completed historical studies and checkpoint files remain
intact. The previous inactive run and diagnostic folders are preserved in the
single archive `results/v6_previous_runs_20261206.tar.gz` after cleanup, including
the original CSV and measurements. The expected new composition is:

| Split | Single operations | Multi-operation blocks | Total |
| --- | ---: | ---: | ---: |
| Training | 2,149 | 5,474 | 7,623 |
| Evaluation | 453 | 1,369 | 1,822 |

These are expected counts until preparation has run. Inspect the input CSV,
generated `selection.json` and split manifests for retained membership. The
selection metadata records the CSV path and hash, along with split counts. Results
describe this reduced training scope; they do not establish coverage of every
original training case. The held-out evaluation membership is unchanged. No
policy architecture, action space, reward, seed or execution budget changes.

Preparation and both baseline sets are now complete and verified. Use the
direct submission commands above for the current run. The following sequence
documents a fresh start after the earlier archive; do not repeat preparation or baseline
generation for the current verified run. Execute fresh-start stages manually,
in order, in the same Bash session after the environment setup in section 1:

```bash
export RUN_ROOT="$PWD/results/v6_training"
export SANITY_OUTPUT="$RUN_ROOT/sanity"

PREP_JOB=$(sbatch --parsable --nodes=1 --ntasks=1 scripts/data/prepare_v6.sh)
PREP_JOB=${PREP_JOB%%;*}

SANITY_JOB=$(sbatch --parsable \
    --dependency="afterok:${PREP_JOB:?Preparation submission failed}" \
    --kill-on-invalid-dep=yes --nodes=1 --ntasks=1 scripts/utils/check_execution.sh)
SANITY_JOB=${SANITY_JOB%%;*}

BASE_JOB=$(sbatch --parsable \
    --dependency="afterok:${SANITY_JOB:?Sanity submission failed}" \
    --kill-on-invalid-dep=yes --nodes=1 --ntasks=1 scripts/baseline/measure_baselines.sh)
BASE_JOB=${BASE_JOB%%;*}

TRAIN_JOB=$(sbatch --parsable \
    --dependency="afterok:${BASE_JOB:?Baseline submission failed}" \
    --kill-on-invalid-dep=yes --nodes=1 --ntasks=1 scripts/train/train.sh)
TRAIN_JOB=${TRAIN_JOB%%;*}

EVAL_JOB=$(sbatch --parsable \
    --dependency="afterok:${TRAIN_JOB:?Training submission failed}" \
    --kill-on-invalid-dep=yes --nodes=1 --ntasks=1 \
    --qos=medium --constraint=jubail --cpus-per-task=12 --mem=256G scripts/eval/eval.sh)
EVAL_JOB=${EVAL_JOB%%;*}

FULL_JOB=$(sbatch --parsable \
    --dependency="afterok:${EVAL_JOB:?Evaluation submission failed}" \
    --kill-on-invalid-dep=yes --nodes=1 --ntasks=1 scripts/eval/full_models.sh)
FULL_JOB=${FULL_JOB%%;*}
printf 'Prepare=%s Sanity=%s Baselines=%s Training=%s Evaluation=%s FullModels=%s\n' \
    "$PREP_JOB" "$SANITY_JOB" "$BASE_JOB" "$TRAIN_JOB" "$EVAL_JOB" "$FULL_JOB"
```

There are no review holds in this chain. Each stage waits for its predecessor to
succeed; invalid dependencies cancel later jobs. The baseline job measures the
training and evaluation splits sequentially and returns failure if either split
has unsuccessful rows. Training's Dask worker jobs run concurrently within that
stage by design. Existing cancelled jobs are not reused.
The CSV preparation wrapper writes `logs/prepare_<jobid>.out` and `.err`.

Removing these cases resolves their inclusion in the new run, rather than their
underlying performance costs. General memory admission still estimates working
sets from input sizes; the exclusions do not make that estimate a proven bound
for other workloads. Fresh baseline checks and strict training preflight remain
required, and completion of the remaining cases is not guaranteed in advance.

## Historical recovery from the six failed baseline cases

This section records the earlier investigation. Its former `results/v6_training`
and `results/v6_execution_diagnostics` contents are in
`results/v6_previous_runs_20261206.tar.gz` after cleanup. The commands below refer
to that historical layout and are not steps for restarting the current run.
Do not run them against the newly prepared canonical folder.

The repaired default uses `benchmark_input_protocol=positive_readonly_zero_outputs_v1`.
Read-only floating inputs receive seeded, varied positive synthetic values;
destination, reduction and read/write initializers remain zero. Integer and boolean
inputs remain zero. The captured scalar in `llama3_2_1b_block_2` is restored to
`9.99999974e-6`, with a strict source-structure check and provenance to the original
model. Activation fixtures remain synthetic; this does not reconstruct original
model weights/activations or prove numerical equivalence for every program.
Baseline and optimized training executions use the same original-source input
plan and seed, reset outside the internal timer before each invocation. Paired
checkpoint evaluation uses the same fixture rules for all checkpoints and saves
the exact arrays shared by baseline and candidate.

`execution_timeout_seconds=900` bounds a fresh native baseline process;
`benchmark_timeout_seconds=1200` bounds the whole benchmark worker. Training uses
in-process native calls inside its disposable worker, so its actual hard limit
is the 1200-second whole-worker limit, including schedule replay. These are
diagnostic starting budgets, not evidence that the slow kernels will finish.
Native progress now records bufferization, lowering, engine creation, invocation
and cleanup phases. Invocation 1 can still include lazy LLVM materialization.
Stdout, stderr, partial metadata and source IR remain under each row's
`artifacts/<id>/jit/execution_*/`; timeout/crash reports retain the last phase.

The archive preserves the previous run's 7,619 successful old-protocol measurements.
The input protocol, seed, source fingerprints and manifest bind the new cache;
old zero-input timings cannot be reused as the new protocol. The recovery steps
below document the investigation that led to the two exclusions. Further retries
or profiling of those excluded cases are not prerequisites for the current run.

After the environment activation below, prepare only the six known failed cases:

```bash
export DIAG_ROOT="$PWD/results/v6_execution_diagnostics"
python scripts/utils/prepare_execution_diagnostics.py \
    --source-run "$PWD/results/v6_training" --output "$DIAG_ROOT"
```

The output must not already exist. This stages links/configuration only; it
does not execute any benchmark or change the original training membership.
First submit the execution check and inspect its result:

```bash
sbatch --cpus-per-task=12 --mem=256G scripts/utils/check_execution.sh \
    --config "$DIAG_ROOT/config.json" --output "$DIAG_ROOT/sanity"
```

After that job completes successfully and `sanity/result.json` is `verified`,
submit the six cases serially. The whole allocation has 256 GiB RAM; each case
uses 12 physical cores, and no other benchmark runs concurrently in this job.

```bash
sbatch --job-name=v6-execution-diagnostics --constraint=jubail \
    --cpus-per-task=12 --hint=nomultithread --mem=256G --time=02:15:00 \
    scripts/run.sh srun --cpu-bind=cores python scripts/baseline/measure_baselines.py \
    --manifest "$DIAG_ROOT/manifest.json" --config "$DIAG_ROOT/config.json" \
    --workers 1 --timeout 1200
```

Review `baselines/coverage.json` for all six rows, and each native `result.json`
for the last/active phase, timing samples, OpenMP places and assigned CPU mask.
An incomplete result is diagnostic evidence, not a successful timing. Increasing
the limit further requires reviewing the slow phase and memory behavior first.

### Retry the two remaining native timeouts

Diagnostic job `19713363` completed four cases and timed out on
`dibaryon_dibaryon_96` during invocation 1 and `dibaryon_hexaquark_256` during
invocation 2. The latter completed its first internal timing sample in 622.529
seconds. The 900-second native-process deadline covered setup and both samples;
the 1,200-second whole-worker limit would also be insufficient for two comparable
samples. The job recorded about 46.2 GiB peak RSS across its executions; this does
not identify which case reached that peak or establish twelve busy cores.

Prepare a bounded retry from the current diagnostic coverage. This selects only
unmeasured cases among the known diagnostic identities and preserves the four
successful results. It refuses an existing output folder and does not launch work.
Keep the retry under the same diagnostic parent:

```bash
export PROJECT_ROOT="$PWD"
source scripts/utils/environment.sh
export DIAG_ROOT="$PWD/results/v6_execution_diagnostics"
export RETRY_ROOT="$DIAG_ROOT/slow_retry"

python scripts/utils/prepare_execution_diagnostics.py \
    --source-diagnostics "$DIAG_ROOT" --output "$RETRY_ROOT" \
    --execution-timeout 3600 --timeout 3900
```

The new configuration preserves the original source-derived input plan, seed,
12-core budget and two-sample statistic. It enables the existing
`profiling=compilation` option for baseline phase resource accounting. Reported
average busy cores include the worker and its reaped children over the whole
phase, including setup and compilation. Reaped-child RSS is a cumulative largest
child high-water mark, not simultaneous process-tree memory. A native-child
timeout can still flush these measurements; killing the outer worker can prevent
the final flush. No training timeouts, policy, rewards or dataset membership change.

Submit fresh sanity evidence for this configuration, then queue the serial retry
with a success dependency. Execute these commands in the same Bash session:

```bash
RETRY_SANITY_JOB=$(sbatch --parsable --nodes=1 --ntasks=1 --cpus-per-task=12 --mem=256G \
    scripts/utils/check_execution.sh \
    --config "$RETRY_ROOT/config.json" --output "$RETRY_ROOT/sanity")
RETRY_SANITY_JOB=${RETRY_SANITY_JOB%%;*}

RETRY_JOB=$(sbatch --parsable \
    --dependency="afterok:${RETRY_SANITY_JOB:?Sanity submission failed}" \
    --kill-on-invalid-dep=yes \
    --job-name=v6-slow-retry --partition=compute --constraint=jubail \
    --nodes=1 --ntasks=1 --cpus-per-task=12 --hint=nomultithread --mem=256G --time=02:30:00 \
    scripts/run.sh srun --cpu-bind=cores python scripts/baseline/measure_baselines.py \
    --manifest "$RETRY_ROOT/manifest.json" --config "$RETRY_ROOT/config.json" \
    --workers 1 --timeout 3900)
RETRY_JOB=${RETRY_JOB%%;*}
printf 'Sanity job: %s\nRetry job: %s\n' "$RETRY_SANITY_JOB" "$RETRY_JOB"
```

Review `$RETRY_ROOT/sanity/result.json`, `$RETRY_ROOT/baselines/coverage.json`
and each row's `phase_resources` and `jit_execution` metadata. Both cases must
finish with positive measurements. Do not relabel previous timings or merge
incompatible metadata. These are diagnostic budgets, not global defaults; even
successful baselines do not establish that training's unchanged 1,200-second
whole-worker budget can admit comparably slow schedules. Both cases subsequently
finished in retry job `19714752`; the current run excludes them. A campaign that
retains them would require further runtime, memory-admission and training-budget
review. The previously cancelled dependent jobs require new submissions.

For the current run, use the exclusion workflow above. A separate campaign that
retains the slow cases would first need to resolve its runtime and resource
budgets. The canonical current-run folder is:

```bash
export RUN_ROOT="$PWD/results/v6_training"
export SANITY_OUTPUT="$RUN_ROOT/sanity"
```

Use the CSV preparation command above, then continue with execution checks,
both baseline splits, training and evaluation
through the current dependency chain. The old jobs tied to failed job
`19709498` do not automatically acquire dependencies on a replacement campaign.
Register the current run in `experiments.json` before submitting
its training/evaluation jobs, following the repository's run-registration rule.
The planned `v6_training` run is already registered for the folder shown
above; its state remains `prepared_not_launched`.

Recovery source changes are confined to execution and workflow controls:

| Files | Purpose |
| --- | --- |
| `scripts/utils/benchmark_inputs.py` | Original-source argument roles, constrained fixtures and captured-scalar provenance |
| `rl_autoschedular/rl_autoschedular_v6/{execution.py,execution_worker.py}` | Early CPU-slot bootstrap, durable native phases/logs, input reset and output ownership |
| `scripts/utils/{benchmark_data.py,benchmark_cache.py,benchmark_resources.py}` | Versioned input/seed/manifest identity, timeout validation and baseline guards |
| `scripts/baseline/measure_baselines.py` | Configured native/worker limits and source-derived baseline fixtures |
| `scripts/train/{benchmark_executor.py,preflight.py,train.py}` | Consistent original-source input plans and cache validation on the driver/workers |
| `scripts/train/dask_benchmarks.py` | CPU-only Dask batch dispatch, worker admission and pool lifetime; policy sampling/PPO remain on the driver |
| `rl_autoschedular/rl_autoschedular_v6/utils/dask_manager.py`, `scripts/utils/benchmark_schedules.py` | Report the new worker count and preserve independent artifacts/latest reports for repeated rollout cases |
| `experiments.json`, `tests/test_dask_{benchmarks,dispatch}.py` | Register the unlaunched Dask profile and prepare mocked dispatch/resource/failure regressions |
| `scripts/utils/benchmark_runtime.py`, `scripts/eval/evaluate_benchmarks.py` | Shared paired fixtures and recovery of native progress after worker failure |
| `scripts/utils/prepare_execution_diagnostics.py`, `config/v6/v6_training.json` | Six-case staging and repaired default workflow settings |
| `tests/test_{benchmark_inputs,execution_protocol,execution_diagnostics,v6_execution,multithreaded_execution,v6_workflow,single_operations}.py` | Prepared input, ownership, phase, cache, timeout, staging and compatibility regressions |
| `scripts/README.md`, this guide | Updated usage and manual recovery commands |

## Default resources and dataset

| Stage | Shared launcher | Allocation |
| --- | --- | --- |
| Prepare current CSV | `scripts/data/prepare_v6.sh` using `scripts/data/prepare_benchmarks.py --csv` | Compute partition, 2 CPUs, 8 GiB, Jubail; CPU only |
| Check execution | `scripts/utils/check_execution.sh` | Compute partition, 24 physical cores, 96 GiB, Jubail; CPU only |
| Baselines | `scripts/baseline/measure_baselines.sh` | Compute partition, 96 physical cores, 256 GiB, Jubail; CPU only |
| Train: GPU driver | `scripts/train/train.sh` | Condo partition, QoS `c2`, `jubail&80g`, one A100, 4 CPU cores, 32 GiB, up to four days |
| Train: CPU continuation driver | `scripts/train/train_cpu.sh` | Compute partition, QoS `medium`, Jubail, 4 CPU cores, 32 GiB, up to four days; no GPU |
| Train: CPU execution pool | Managed by `scripts/train/dask_benchmarks.py` | Four compute/Jubail jobs, QoS `medium`, 24 physical cores and 160 GiB each, up to four days; no GPUs |
| Evaluate / infer | `scripts/eval/eval.sh` | 12 physical cores, 256 GiB, compute partition, medium QoS, up to 72 hours; constrain the node type explicitly when required |
| Full programs | `scripts/eval/full_models.sh` | One serial CPU-only compute/Jubail job, 12 physical cores, 384 GiB, medium QoS, up to four days |

Benchmark stages use `--hint=nomultithread` and `srun --cpu-bind=cores`. Topology-aware admission chooses one logical CPU per physical core and assigns disjoint slots. The 96-core baseline allocation admits at most eight benchmarks; each 24-core Dask worker admits at most two. Memory admission can reduce these limits using the allocation minus an 8 GiB reserve and 512 MiB of configured interpreter overhead per training/baseline worker; execution checks use the same estimate. NUMA ordering groups nearby cores where possible without promising one NUMA domain per slot.

The default `train.sh` driver requests a GPU and uses CUDA for policy/PPO, with four PyTorch host threads. The current `train_cpu.sh` continuation performs policy/PPO on four CPU cores and requests no GPU. Checkpoint inference and isolated worker Torch/helper operations use one CPU thread; benchmark workers hide CUDA visibility. Final benchmark LLVM execution restores its CPU mask and sets `OMP_NUM_THREADS=12`, `OMP_THREAD_LIMIT=12` and explicit per-core places. Each 24-core CPU worker admits up to two native benchmarks, giving at most eight across four workers; RAM admission can reduce that count. The budget remains configurable through `execution_threads`; changing the per-benchmark thread budget requires compatible Slurm resources, fresh baseline/cache namespaces and current execution-check evidence. A 12-thread budget does not make a serial schedule perform parallel work.

The GPU driver uses the account's `condo`/`c2` profile and a four-day wall-time limit. Baseline and execution-check CPU-model fingerprints must match every CPU execution worker exactly. The GPU driver's CPU model is not the benchmark execution target in Dask mode. A worker mismatch aborts startup; regenerate matching CPU evidence in the clean run folder rather than weakening the checks. GPU availability, actual CUDA placement and distributed throughput remain unverified until user-run checks.

### Dask benchmark execution

The default configuration uses these independent execution settings:

| Configuration | Default |
| --- | --- |
| `execution_backend` | `dask` |
| `dask_benchmark_workers` | `4` |
| `dask_benchmark_min_workers` | `1` |
| `dask_benchmark_cpus_per_worker` | `24` |
| `dask_benchmark_memory_gib` | `160` |
| `dask_benchmark_partition` / `dask_benchmark_qos` | `compute` / `medium` |
| `dask_benchmark_constraint` | `jubail` |
| `dask_benchmark_walltime` | `4-00:00:00` |
| `dask_benchmark_startup_timeout_seconds` | `21600` (six hours for the initial minimum) |

Submitting `sbatch scripts/train/train.sh` remains the training command. Once its
prerequisites pass, the driver requests four CPU worker jobs and waits up to
21,600 seconds (six hours) for its minimum of one. It validates all workers
currently connected and starts with those available. Each later arrival is
validated before joining the next iteration; pending additional jobs never
cause a wait for the target pool. The active execution batch uses a fixed worker
list. Each iteration still collects 64 benchmarks and keeps the same PPO update.
Pending jobs do not count as available execution capacity. Inspect driver output
and the updated resource context for actual worker counts. The pool is closed
with the training run; it does not manage an unrelated interactive allocation.

The deadline is read once by the driver. Training job `19749999` started with
the previous 1,800-second setting, so edits on disk do not extend that running
wait. The six-hour setting applies on the next start. The configuration hash
changes, requiring fresh sanity; earlier evidence is preserved in
`results/v6_training/sanity_before_six_hour_timeout`. Baseline timings and their
cache identity remain compatible. No running job was restarted by this edit.

The driver samples schedules and retains the PPO update on its selected CPU or GPU device. Worker
payloads contain serialized MLIR, actions, input recipes and versioned timing
data, never policy weights, CUDA tensors or live compiler objects. One Dask batch
task owns each CPU worker's local admission queue; that task launches fresh native
processes in disjoint 12-core slots. Only the driver merges returned rewards,
executed/fallback histories and the central cache. Existing failure and reward
semantics remain unchanged.
Native compiler/execution failures retain the existing policy failure contract.
A lost CPU worker, mismatched resources or an incomplete transport result aborts
the run as an infrastructure error rather than becoming a policy penalty.

The legacy `dask_node_count=0`, `DASK_NODES=0` and `DASK_TRAINING_ONLY=1` remain
intentional: they disable the older distributed policy/trajectory collector.
The new native execution pool is selected by `execution_backend`; it does not
create CPU copies of the policy or use the legacy worker thread pool.

The four-worker training profile requests **100 CPUs and 672 GiB host RAM**
across five Slurm jobs: a 4-CPU/32-GiB driver plus four 24-CPU/160-GiB CPU
workers. The current CPU continuation uses medium QoS for all five and no GPU;
the original GPU launcher adds one A100 and uses C2 for the driver. The account's
shared limits apply across all five jobs. Headroom, priority and compatible
nodes must permit at least the minimum worker count to start within the startup
limit. Additional jobs may remain queued while training proceeds. Eight slots
are the full-target CPU upper bound, not a measured throughput or scaling result;
one admitted worker provides up to two 12-core benchmark slots.

The smaller jobs offer more packing flexibility but do not guarantee better
queueing reliability. Slurm may place several worker jobs on one physical node;
four jobs do not require four distinct hosts. Training uses the currently
validated subset, and benchmark batches do not steal work between workers. Medium
QoS currently allows ten running jobs per user, so four workers plus the CPU driver fit that limit
when other running medium-QoS jobs leave sufficient capacity. Shared CPU/RAM
limits and priority still apply.

Each 160-GiB worker has a 152-GiB admission budget after its 8-GiB reserve. The
largest remaining training estimate is about 62.64 GiB including the 512-MiB
process overhead. Two such estimates plus the reserve require 133.28 GiB;
the 160-GiB request leaves 26.72 GiB above the pair within the admission budget.
This covers two largest current estimates per worker, allowing eight benchmark
slots across the four workers. These estimates do not establish an actual
peak-memory bound. Native sanity retains a 24-core/96-GiB allocation for its
controls and one-case admission check; it does not execute two full benchmarks.

Changing only the Dask worker count, job cores and worker RAM keeps the
12-core baseline measurement conditions and timing-cache context unchanged. The
completed baselines remain reusable; preparation and baseline measurements
do not need restarting for that layout change. The prepared training configuration
hash does change, so generate fresh matching sanity evidence before training.
The earlier training job `19716424` failed because matching sanity evidence was
missing, and its dependent evaluation was cancelled. Those jobs cannot be
repaired by attaching a later dependency. Reuse the compatible completed
baselines and submit fresh training/evaluation jobs directly with `sbatch` after
obtaining matching sanity evidence. Capture their new IDs and dependencies as
shown above; the terminated jobs remain unchanged.

For deliberate local execution, prepare a separate configuration with
`execution_backend=local`, retain the desired input/thread protocol, and request
96 CPUs/256 GiB on the GPU driver:

```bash
sbatch --cpus-per-task=96 --mem=256G scripts/train/train.sh /path/to/local/config.json
```

Legacy configurations without `execution_backend` retain local execution. In
local mode the driver's CPU model must match the baseline/sanity evidence and
its allocation must fit the native workers. Selecting `--cpu` changes policy
placement; it does not choose the local/Dask execution backend.

The unchanged inventory contains 2,602 single-operation rows and 6,845 block rows: 9,447 eligible rows. Its 21 full-model rows are outside this workflow. The current selection CSV contains 9,445 rows and retains every remaining original train/eval assignment. These are static CSV counts, not successful measurements. The generic CSV preparer validates duplicate-content and single-MatMul shape/dtype overlap across splits. The separate split-generation tool retains its historical [MatMul split](../../experiments/02_matmul_study/matmul_benchmarks.csv) fallback and seeded grouping; the current CSV workflow does not regenerate membership.

Earlier general V6 runs used the same standalone-operation inventory for training and evaluation; their original general split/baseline JSON artifacts are absent. No broader historical held-out membership is assumed. Including blocks changes the data distribution, so comparison with an earlier single-operation policy cannot isolate the thread-budget effect by itself.

## 1. Activate the existing environment and run the prepared regression tests

Run from the repository root in the existing MLIR environment:

```bash
cd /scratch/ab13817/Code/MLIR-RL-V2
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mlir
set -a
source .env
set +a
export PYTHONPATH="$LLVM_BUILD_PATH/tools/mlir/python_packages/mlir_core:$PWD:$PWD/rl_autoschedular${PYTHONPATH:+:$PYTHONPATH}"
export CONFIG_FILE_PATH="$PWD/config/v6/v6_training.json"
export AUTOSCHEDULER_IMPL=rl_autoschedular_v6
export RUN_ROOT="$PWD/results/v6_training"
export SANITY_OUTPUT="$RUN_ROOT/sanity"
unset MLIR_RL_RUN_NATIVE_BLOCK_SANITY
python -m unittest discover -s tests -p 'test_multithreaded_*.py' -v
python -m unittest discover -s tests -p 'test_v6_workflow.py' -v
python -m unittest discover -s tests -p 'test_v6_training_launcher.py' -v
python -m unittest discover -s tests -p 'test_training_device.py' -v
python -m unittest discover -s tests -p 'test_dask_dispatch.py' -v
python -m unittest discover -s tests -p 'test_dask_benchmarks.py' -v
python -m unittest discover -s tests -p 'test_benchmark_inputs.py' -v
python -m unittest discover -s tests -p 'test_execution_protocol.py' -v
python -m unittest discover -s tests -p 'test_execution_diagnostics.py' -v
python -m unittest discover -s tests -p 'test_v6_execution.py' -v
PYTHONPATH="$PYTHONPATH:$PWD/tests" python -m unittest test_single_operations.CloneContracts -v
```

These tests cover preparation/configuration, physical-core admission, cache isolation, diagnostic sampling contracts, sanity orchestration and unchanged policy/update contracts. Some native-interface tests require the MLIR environment; review skips as well as failures. The actual native block regression is opt-in and is skipped here. Passing these ordinary tests does not demonstrate actual 12-thread benchmark execution.

Create log directories before submitting any job:

```bash
mkdir -p logs
```

## 2. Prepare the selected CSV

```bash
sbatch scripts/data/prepare_v6.sh
```

Record the submitted job ID. For this and every later stage, replace `YOUR_JOB_ID`
and `prepare` as appropriate. Preparation uses `prepare` log filenames:

```bash
JOB_ID=YOUR_JOB_ID
STAGE=prepare
squeue -j "$JOB_ID"
sacct -j "$JOB_ID" --format=JobID,JobName%24,State,ExitCode,Elapsed,AllocCPUS,NodeList
tail -n 100 "logs/${STAGE}_${JOB_ID}.out"
tail -n 100 "logs/${STAGE}_${JOB_ID}.err"
```

Wait for `COMPLETED` with `ExitCode=0:0`, including the execution step. A job disappearing from `squeue` does not prove success; use `sacct` and the logs.

Inspect the generated composition and resource settings:

```bash
cat "$RUN_ROOT/selection.json"
cat "$RUN_ROOT/train/manifest.json"
cat "$RUN_ROOT/eval/manifest.json"
cat "$RUN_ROOT/train/config.json"
cat "$RUN_ROOT/eval/config.json"
```

Confirm both categories appear in both splits, the manifests contain exactly the CSV-selected identities and their established splits, `execution_threads` is 12 and `nb_iterations` is 1200. The generated configuration is used by later stages. This CSV path writes `selection.json`; it does not create the splitter's `split_provenance.json` or a new root-level `benchmarks.csv`.

## 3. Verify physical-core placement and final LLVM execution

```bash
sbatch scripts/utils/check_execution.sh
```

Wait and inspect Slurm status/logs using the commands above with `STAGE=sanity`. Then inspect:

```bash
cat "$SANITY_OUTPUT/result.json"
```

Proceed only when its combined status is `verified` and all constituent checks pass. Review the requested 12-thread native OpenMP team, assigned physical-core slots, and the in-process and fresh-process LLVM JIT checks, including actual placement and thread settings. A configured value of 12 alone is insufficient. If sanity fails, preserve its artifacts and investigate before generating baselines or starting training.

The control source/compiler helper is shared in `scripts/utils/benchmark_runtime.py`.
Execution evidence fingerprints that file and `scripts/utils/check_execution.py`,
along with the configuration, manifest, agent/runtime sources and compiler.
The global execution path has no experiment-code dependency; historical inventory
and split CSVs remain its data provenance.

### Optional native two-operation block regression

This test compiles and executes a tiny MatMul → Generic block, checking traversal of both operation histories, worker execution, four reward entries, the terminal `log10(speedup)` reward and final JIT placement. It does not run a policy or establish output equivalence. Run it inside an allocated, bound compute step, rather than in the login process.

If a matching allocation is not already available, request a separate allocation from an appropriate shell:

```bash
salloc --partition=compute --constraint=jubail --nodes=1 --ntasks=1 \
    --cpus-per-task=96 --hint=nomultithread --mem=256G --time=00:30:00
```

Within that allocation, retain the environment setup from step 1 and run:

```bash
srun --cpu-bind=cores env MLIR_RL_RUN_NATIVE_BLOCK_SANITY=1 \
    PYTHONPATH="$PYTHONPATH:$PWD/tests" \
    python -m unittest test_multithreaded_sanity.NativeTwoOperationBlock -v
```

The flag is scoped to this command. Review the actual result before moving on. This optional test has not been executed during implementation.

## 4. Generate new training and held-out baselines

```bash
sbatch scripts/baseline/measure_baselines.sh
```

This job measures the training and evaluation splits sequentially using their generated configurations. Wait and inspect status/logs with `STAGE=baselines`, then inspect both coverage reports and metadata:

```bash
cat "$RUN_ROOT/train/baselines/train.json.metadata.json"
cat "$RUN_ROOT/eval/baselines/train.json.metadata.json"
less "$RUN_ROOT/train/baselines/coverage.json"
less "$RUN_ROOT/eval/baselines/coverage.json"
```

Require successful positive timings for every selected training row; review every failed or unsupported held-out row too. The baseline script's process exit alone does not establish complete coverage. Metadata must identify 12 execution threads, the expected CPU model/resource protocol and the current sources/compiler. Failed rows can be retried by resubmitting this same script, which already passes `--retry-failed`; compatible successful results are reused.

If code, compiler or resource conditions changed, keep previous artifacts, choose fresh output paths, prepare again, rerun sanity checks and regenerate baselines. Do not edit old metadata to bypass validation.

## 5. Start training from scratch

```bash
sbatch scripts/train/train.sh
```

The no-argument path starts from scratch and refuses existing training results. It checks that execution evidence matches the configuration, hardware/compiler and current sources; training validates its baseline and cache context again. In Dask mode, the configured minimum must connect and validate before training starts; all currently available workers are admitted, with additional validated arrivals joining between iterations. Inspect the driver log for worker startup and admission results. Do not pass resume options when starting this fresh default workflow.

V6 requires an allocated, visible CUDA GPU by default. `--gpu` is an explicit alias; `--cpu` deliberately selects CPU policy training. Missing CUDA or model parameters on the wrong device cause an error rather than a CPU fallback. CPU benchmark execution remains separate in both cases.

After model initialization, inspect the actual device record:

```bash
cat "$RUN_ROOT/train/agent/training_device.json"
```

For the default, verify CUDA policy/parameter devices and the real GPU name. The record also includes the requested device, Torch version and CUDA visibility; it is generated by training, not by preparation or a shell resource declaration.

To train the policy on CPUs, use the CPU-only launcher, which requests no GPU:

```bash
sbatch scripts/train/train_cpu.sh --resume "$RUN_ROOT/train/agent"
```

The CPU policy example retains the selected Dask benchmark backend. Selecting local execution additionally requires its separate configuration and larger driver allocation shown above. Keep the same baseline/sanity compatibility requirements. Previously submitted jobs retain their original Slurm resource snapshot; submit a fresh campaign after updating resources/configuration. Do not cancel the interactive allocation hosting the editor.

Monitor progress with `squeue`, `sacct` and the Slurm log commands, using `STAGE=train`. Training diagnostics and checkpoints are under:

```text
$RUN_ROOT/train/agent/diagnostics/iterations.jsonl
$RUN_ROOT/train/agent/diagnostics/decisions.jsonl
$RUN_ROOT/train/agent/logs/executions/
$RUN_ROOT/train/agent/models/
```

For a running job, inspect the latest diagnostic record:

```bash
tail -n 1 "$RUN_ROOT/train/agent/diagnostics/iterations.jsonl"
```

After completion, require a successful job exit and the final checkpoint:

```bash
ls -l "$RUN_ROOT/train/agent/models/model_1200.pt"
```

Intermediate checkpoints are saved every 50 completed iterations. A wall-time stop can leave useful intermediate checkpoints while training remains incomplete. Check the configured final file manually after completion; the evaluation entry point also refuses a missing final checkpoint.

## 6. Evaluate the final policy on both held-out categories

```bash
sbatch --constraint=jubail scripts/eval/eval.sh
```

Wait and inspect status/logs with `STAGE=eval`. This script selects `model_1200.pt`, the held-out manifest, the current V6 compiler pipeline and the configured 12-thread budget. One benchmark is active at a time; original and scheduled MLIR runs are sequential. Default output equivalence checks are retained.

These 1,822 entries are extracted operations and blocks, not full programs. The
direct `sbatch` chain schedules `scripts/eval/full_models.sh` after successful
held-out evaluation. It runs the checkpoint on each complete original program,
using a distinct full-model manifest and fresh paired timings under the same
12-thread protocol. See [full-model commands and resource limits](../TRAINING_COMMANDS.md#final-full-model-evaluation).
All 21 inventory programs remain in coverage; eight missing-weight exports and
one missing-external-state export are unsupported. The other twelve require
actual compilation/correctness validation. The 384-GiB RAM request follows a
conservative static estimate, not measured peak usage. Source model overlap with
extracted training cases means this is full-program transfer, not an independent
held-out-model test. No full-model benchmarking has been launched.

Read the generated evaluation coverage under:

```text
results/v6_training/evaluation/model_1200/evaluation/
```

Review failure/unsupported/correctness statuses alongside speedups. Evaluation uses a different, explicitly recorded timing protocol from training, so its speedups need not equal training reward-derived speedups.

Generate the report from saved measurements separately:

```bash
python scripts/checkpoint/report.py \
    --evaluation "$RUN_ROOT/evaluation/model_1200/evaluation" \
    --manifest "$RUN_ROOT/eval/manifest.json" \
    --output "$RUN_ROOT/evaluation/model_1200/report"
```

The report contains PNG figures, readable geometric-mean speedups in Markdown,
and coverage tables. Reporting does not execute benchmarks. Geometric means
include only valid paired cases; inspect their coverage before interpreting them.

## Preserve previous artifacts when retrying or changing sources

Use `results/v6_training` for the active run and its `sanity` subdirectory for
current verification. Slurm logs stay in root `logs/`, with unique job IDs.
The cleanup archive contains the previous inactive training and diagnostic
folders. Historical evidence can be restored into a separate temporary location;
do not extract it over the active run.

For an incompatible restart, preserve prior evidence in a verified archive and
clear only inactive outputs whose removal the user has authorized, then reuse the
canonical folder. This keeps one active run tree while retaining earlier data.
Never remove `data/`, checkpoints, active allocations or unrelated completed
studies as part of a run reset.

Repeat preparation, sanity, both baseline splits, training and evaluation in the
same order after a reset. Existing provenance guards intentionally reject
changed configuration, CSV membership, sources, compiler or failed sanity
evidence in occupied output paths. Do not edit metadata or timing caches to
bypass these guards. Preserve any later failed sanity evidence before replacing
its output; changing only its path does not make stale baselines compatible.

## Existing V5/V6 checkpoint evaluation without retraining

Only a prepared benchmark manifest is required; generating training baselines
or starting fresh training is unnecessary. If the held-out manifest
does not exist, run preparation (step 2) first. The checkpoint/configuration
pairs in [config/v6/checkpoints_existing.json](../../config/v6/checkpoints_existing.json) reference the existing weight files in
`checkpoints/`; strict loading will report incompatible weights/configurations
rather than silently migrate them. Actual compatibility has not been tested here.

Run direct evaluator commands inside a suitable bound Slurm allocation with at
least 12 physical cores and sufficient memory. Use the activated environment from
step 1. For example, manually request an allocation if one is not already available:

```bash
salloc --partition=compute --constraint=jubail --nodes=1 --ntasks=1 \
    --cpus-per-task=12 --hint=nomultithread --mem=256G --time=12:00:00
```

Evaluate both existing policies on the same held-out single-operation/block
manifest using the default 12-thread budget:

```bash
srun --cpu-bind=cores python scripts/eval/evaluate_benchmarks.py \
    --manifest "$RUN_ROOT/eval/manifest.json" \
    --checkpoint-manifest config/v6/checkpoints_existing.json \
    --output "$RUN_ROOT/existing_checkpoints_12_threads"
```

The default executor is selected from each checkpoint's implementation. Both
original and optimized schedules use that executor and the same slot. Older
training `execution_threads=1` settings do not reduce the evaluation default.
To evaluate another budget, pass `--threads N`, request at least N physical cores,
and use a fresh output directory. `--workers auto` fills disjoint slots subject to
memory admission; for example, 96 admitted cores and `--threads 12` allow at most
eight workers. The default is one worker for paired timing stability.

For greedy inference and saved schedules without benchmark timing, use a separate
output directory and `--schedule-only`:

```bash
srun --cpu-bind=cores python scripts/eval/evaluate_benchmarks.py \
    --manifest "$RUN_ROOT/eval/manifest.json" \
    --checkpoint-manifest config/v6/checkpoints_existing.json \
    --schedule-only --output "$RUN_ROOT/existing_checkpoint_schedules"
```

Scheduling-only records are not performance measurements and have no measured
speedup. Policy inference uses one Torch thread; scheduled MLIR timing, when
requested, uses the configured OpenMP budget.

The legacy wrapper accepts existing checkpoint paths or iteration numbers and
delegates to the same runner. Submit it separately, outside an already running
evaluator:

```bash
sbatch scripts/eval/eval.sh config/v5/v5_mlir_rl_v1_paper.json rl_autoschedular_v5 \
    --checkpoint checkpoints/v5_model_1200.pt \
    --manifest "$RUN_ROOT/eval/manifest.json" \
    --output "$RUN_ROOT/legacy_v5_1200_12_threads"
```

Without `--manifest`, the adapter uses prepared held-out membership or benchmark
names from the legacy evaluation JSON, discarding old timing values. Missing or
unsupported membership is reported explicitly. Legacy output is under the new
output root's `evaluation/` directory; native eval completion files, old training
caches and checkpoint-side log layouts are not reused. `EVAL_FORCE` cannot
overwrite prior results: choose a new output root.

The explicit V5 implementation argument above takes precedence over a previously
exported `AUTOSCHEDULER_IMPL=rl_autoschedular_v6`. With the legacy CLI, keep any
environment override consistent with the checkpoint's matching configuration.

Prepared regression tests for these adapters and shared controls can be run
manually with:

```bash
python -m unittest discover -s tests -p 'test_*evaluation*.py' -v
```

No command in this section was executed during implementation.

## Baseline, cache and timing contracts

Preparation stages symlinks to the existing dataset and writes the split manifests/configurations under `RUN_ROOT`; it does not modify dataset contents. The CSV alone defines membership and split assignments, recorded by path/hash and counts in `selection.json`. New training and held-out baselines are generated in `{train,eval}/baselines/`. Training uses the configured constrained input fixtures, two internal timer samples, their median and no excluded warmup. Successful terminal reward remains `log10(baseline_time / scheduled_time)`, with existing transformation/execution penalties unchanged.

Training validates baseline coverage, the configured thread count, physical-core resource protocol, CPU model, inventory/source contents, standard preprocessing, agent/runtime sources and compiler/runtime binaries. Resource-context prefixes and sidecars isolate schedule timing caches. Historical action-only caches and incompatible contexts are rejected and preserved; the default profile has no external timing cache. Relevant source/compiler changes require new baselines and current execution-check evidence in a clean run folder.

Checked evaluation measures original and scheduled MLIR in the same physical-core slot, with three correctness cases, five excluded warmups, five repetitions and three trials by default. The default correctness reference is original MLIR; independent framework comparison is optional. These host-call timings differ from training's internal timer. Failed, unsupported or incorrect cases remain explicit and do not become valid speedups. `--schedule-only` produces schedule evidence with no measured speedup.

## Diagnostics

`train/agent/diagnostics/iterations.jsonl` aggregates every sampled decision globally and per observed operation family: T/TP/TPF selection frequencies, legality/masking, probabilities conditioned on legality, type entropy, parameter entropy, rewards and valid/fresh/cached speedups. `decisions.jsonl` retains the first 200 decisions per iteration with complete type probabilities and masks; it is a bounded prefix rather than a random sample.

Sampled types are distinguished from constructed actions. Parameter entropy is the existing sampler's parameter-component entropy conditional on the sampled type and state, in nats; it is not averaged over every type head or the epsilon-mixture joint entropy. Entropy when TP is legal is recorded separately. Operation-family labels describe features seen after preprocessing. Diagnostic capture adds no policy forward pass or random draw and retains no autograd graph.

Worker artifacts under `train/agent/logs/executions/` record requests, resource context, CPU affinity, OpenMP settings, final JIT placement, transformation exceptions, skipped actions and visible vectorization fallbacks. Missing evidence remains distinct from zero failures, and failure fallback speedup `1.0` is excluded from valid timing statistics. The existing vectorizer suppresses its original exception message, so that text remains unavailable.

## Implementation layout and verification limits

| Files | Responsibility |
| --- | --- |
| `config/v6/v6_training.json` | Canonical fresh V6 profile, 1,200 iterations, both categories and configurable 12-thread benchmark budget |
| `config/v6/checkpoints_existing.json` | Matching configuration/checkpoint pairs for compatible existing V5/V6 policies |
| `scripts/data/prepare_v6.sh`, `scripts/data/prepare_benchmarks.py` | Standard wrapper and generic CSV staging; `prepare_v6.py` remains the optional historical split generator |
| `scripts/utils/check_execution.{py,sh}` | Native OpenMP control and both final-JIT execution checks with fingerprinted evidence |
| `scripts/baseline/measure_baselines.{py,sh}` | Resource-matched baseline generation and coverage, including worker memory overhead |
| `scripts/train/train.{py,sh}`, `scripts/train/preflight.py` | Default GPU policy request, explicit CPU override, actual CUDA/device guards and metadata, execution evidence, fresh/resume protections and checkpoint publication |
| `scripts/train/benchmark_executor.py` | Memory/CPU admission, full-history execution in isolated workers, actual action history and outcome evidence |
| `scripts/utils/benchmark_{data,resources,cache,runtime,backends}.py` | Inventory and fingerprints, physical-core slots, resource-aware caches, isolated scheduling/measurement and reused LLVM initialization |
| `rl_autoschedular/rl_autoschedular_v6/{execution.py,execution_worker.py}` | Preserve assigned resources through the final JIT boundary |
| V6 `diagnostics.py`, `model.py`, `ppo.py`, `env.py`, `utils/file_logger.py` | Optional diagnostics and cache preservation; architecture, PPO updates, masks and reward behavior are retained |
| `scripts/eval/{eval.py,eval.sh,legacy_evaluation.py,evaluate_benchmarks.py}` | Shared default/legacy checkpoint selection, strict greedy inference, checked timings and provenance |
| `scripts/checkpoint/report.py` | Saved-result coverage, PNGs and Markdown geometric means |
| `tests/test_v6_workflow.py`, `tests/test_v6_training_launcher.py`, `tests/test_training_device.py`, `tests/test_multithreaded_*.py`, `tests/test_*evaluation*.py` | Prepared workflow, GPU/CPU device guards, bound-step launcher, resource, cache, diagnostic, inference and compatibility contracts; not executed during implementation |

The moved helpers reuse existing transformation, lowering and LLVM placement mechanisms. Source inspection establishes intended control flow, not successful execution. The user must run tests, inspect real native/JIT execution checks, require complete training baseline coverage and review held-out correctness. Memory estimates can miss compiler/im2col peaks, and large blocks can expose existing transformation or ABI limitations. A configured budget or valid OpenMP places does not prove useful parallel work. Existing datasets, historical study outputs and checkpoints remain preserved.
