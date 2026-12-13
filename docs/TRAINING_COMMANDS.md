# Training, evaluation, and Slurm commands

The default V6 workflow is documented in
[V6_TRAINING.md](pipeline/V6_TRAINING.md). It uses
`config/v6/v6_training.json`, generates artifacts under `results/v6_training/`,
and trains for 1,200 iterations on single operations and blocks with 12 physical
CPU cores per benchmark. The policy and PPO update stay on one A100 by default:
the driver requests `condo`, QoS `c2`, `jubail&80g`, four CPU cores, 32 GiB and
four days. With `execution_backend=dask`, training creates four CPU-only
compute/Jubail worker jobs on medium QoS, each with 24 physical cores/160 GiB.
Each worker admits up to two 12-core native benchmarks, memory permitting;
eight is a concurrency bound, not a measured speedup. Model weights remain on
the driver. The five training jobs request 100 CPUs and 672 GiB, plus one A100
when using the default GPU launcher. The current continuation uses
`train_cpu.sh`: its 4-CPU/32-GiB driver requests no GPU.
The worker pool requests a target of four jobs and starts once its minimum of
one worker is validated. It uses all workers available at startup and validates
later arrivals between iterations; pending additional workers do not delay
training. Each iteration still collects 64 benchmarks.
Shared account/QoS limits and node availability still apply. Preparation,
execution checks and baselines remain CPU-only jobs; baseline/check CPU-model
fingerprints must match every CPU execution worker. Evaluation defaults to
12 cores/256 GiB.

## Retry the prepared V6 run

The elastic CPU continuation from checkpoint 753 is **prepared, not launched**.
Job `19812061`, its worker jobs, archive `19812067`, held-out evaluation
`19812072` and full-model evaluation `19812073` were cancelled at the user's
request. No replacement jobs have been submitted. Use the [resume section](#resume)
to queue fresh sanity and the manual five-stage chain. The earlier
preparation/retry history follows.

The current 7,623 training and 1,822 held-out baselines have complete coverage
and remain compatible with the 12-thread native runtime. Earlier training
job `19747155` failed before its first iteration: only two of eight requested
Dask workers arrived within 1,800 seconds because the shared account RAM limit
blocked the remaining allocations. The pool was then reduced to two workers;
the current prepared profile increases it to four 24-CPU/160-GiB workers.
The earlier constructor error in job `19746977` is fixed: the wrapper forwards
positional and keyword arguments to installed `dask-jobqueue 0.9.0`'s `SLURMJob`.

Prepared configs now reference `train.elastic_pool_compat.json` in each
split's baseline directory. These are byte-identical copies of all 9,445 original
timings, with explicit provenance for the transport-only elastic startup and
reporting changes; no timings were remeasured. All other native runtime, agent, compiler, input,
thread and manifest hashes were checked unchanged. Original baselines and their
metadata remain intact. The detailed receipt is
`results/v6_training/elastic_pool_recovery/receipt.json`; earlier constructor and
scheduler-identity receipts remain preserved.

The prior sanity folder and empty execution cache/context were preserved with
`before_dask_jobqueue_fix` names. CPU-only sanity job `19747083` verified the
earlier eight-worker configuration. Its evidence is preserved in
`results/v6_training/sanity_before_two_worker_pool`; the new configuration needs
fresh sanity at the standard `results/v6_training/sanity` path.
The worker-startup timeout is **21,600 seconds (six hours)** for the initial
minimum worker count. It does not wait for the target after that minimum is
available. Earlier job `19749999`
started with the earlier 1,800-second setting; changing JSON does not extend its
in-memory deadline. Its matching sanity job `19749998` is preserved in
`sanity_before_six_hour_timeout`. Generate fresh sanity before starting with the
new setting. No running job was restarted by this configuration change.
These derived baselines are read-only training inputs: do not rerun baseline
generation against them. Use a fresh run/output for new measurements.

Use direct `sbatch` submissions in one Bash session. Preparation and both baseline
sets can be reused; queue fresh sanity before training:

```bash
cd /scratch/ab13817/Code/MLIR-RL-V2
PROJECT_ROOT="$PWD"
source scripts/utils/environment.sh
export RUN_ROOT="$PWD/results/v6_training"
export SANITY_OUTPUT="$RUN_ROOT/sanity"
mkdir -p logs

SANITY_JOB=$(sbatch --parsable --export=ALL scripts/utils/check_execution.sh)
SANITY_JOB=${SANITY_JOB%%;*}

TRAIN_JOB=$(sbatch --parsable --export=ALL \
    --dependency="afterok:${SANITY_JOB:?Sanity submission failed}" \
    --kill-on-invalid-dep=yes scripts/train/train.sh)
TRAIN_JOB=${TRAIN_JOB%%;*}

EVAL_JOB=$(sbatch --parsable --export=ALL \
    --dependency="afterok:${TRAIN_JOB:?Training submission failed}" \
    --kill-on-invalid-dep=yes --constraint=jubail scripts/eval/eval.sh)
EVAL_JOB=${EVAL_JOB%%;*}

FULL_JOB=$(sbatch --parsable --export=ALL \
    --dependency="afterok:${EVAL_JOB:?Evaluation submission failed}" \
    --kill-on-invalid-dep=yes scripts/eval/full_models.sh)
FULL_JOB=${FULL_JOB%%;*}

printf 'Sanity=%s Training=%s Evaluation=%s FullModels=%s\n' \
    "$SANITY_JOB" "$TRAIN_JOB" "$EVAL_JOB" "$FULL_JOB"
```

The chain is `sanity → afterok training → afterok held-out evaluation → afterok full-model
evaluation`. `afterok` starts each stage only after its predecessor exits
successfully; `--kill-on-invalid-dep=yes` cancels a dependent job when success
becomes impossible. Slurm records the environment and dependencies at submission,
so all four jobs can be queued together. The configuration is validated when
training starts. Dask workers run concurrently inside the training stage. Check
`squeue -u "$USER"` before submitting to avoid duplicating jobs. These commands do not rerun preparation or
baselines. Existing checkpoints require the training launcher's explicit resume
workflow. For a fresh run, use the complete six-stage chain in
[V6_TRAINING.md](pipeline/V6_TRAINING.md#current-run-csv-selection).

The configured pool is **4 workers × 24 physical cores × 160 GiB**, with 12 threads
per benchmark. Each worker has a 152-GiB admission budget after its 8-GiB reserve.
The largest training estimate is 62.64 GiB including the 512-MiB process overhead;
two such estimates plus the reserve require 133.28 GiB. A 160-GiB worker leaves
26.72 GiB above that pair within its admission budget. This is a conservative
admission estimate, not a measured peak-memory guarantee. Sanity checks the
native controls and one-case admission in a 24-core/96-GiB CPU job. Either policy
driver keeps 4 cores/32 GiB; evaluation keeps 12 cores/256 GiB and the same Jubail
constraint. Evaluation requests medium QoS and 72 hours, with a 3,600-second
worker timeout by default (or a larger training worker limit).
`evaluation_timeout_seconds` can explicitly override that evaluation limit;
training retains its configured 1,200-second worker limit. The held-out baseline
timings imply approximately 29 hours for baseline invocations alone under the
default repeated evaluation protocol, before optimized schedules and compilation.
Incomplete training exits unsuccessfully after preserving its last safe
checkpoint, so dependent evaluation cannot run before the configured final step.

Native sanity job `19745487` verified an earlier runtime; its artifacts remain in
`sanity_before_dask_jobqueue_fix`. Job `19747083` verified the constructor fix
under the previous worker configuration. Changing worker count and RAM changes
the configuration hash, so training preflight requires fresh evidence for the
elastic profile. The two transport/reporting source changes require the audited
baseline/cache adoption above and fresh sanity evidence. Native per-benchmark
conditions and timing values remain unchanged.

The full held-out evaluation retains approximately 4.6 TiB of fixture/output
arrays under the existing protocol. The manual recovery chain archives and
verifies completed training execution artifacts before removing loose copies
and starting evaluation; checkpoints, metrics and central caches stay in place.
Evaluation retains its existing correctness coverage and full-artifact behavior.

## Final full-model evaluation

The 1,822 held-out cases above are extracted operations and blocks. The separate
final launcher [full_models.sh](../scripts/eval/full_models.sh) evaluates the
21 complete programs in the existing inventory, without extracting subgraphs.
It uses the trained checkpoint, fresh paired baseline/optimized timings, three
correctness input cases, three timing trials, five warmups and five repetitions.
Both methods receive identical inputs, CPU slots and 12-thread budgets.

The default request is one CPU-only compute/Jubail job, medium QoS, 12 physical
cores, **384 GiB**, up to four days. Models run serially. The largest source is
9.21 GiB; conservative source/tensor syntax estimates reach about 311 GiB before
the allocation's 8-GiB reserve. These are admission heuristics, not measured peak
RAM bounds. Training's four workers request 160 GiB each. Override the full
job allocation with `sbatch --mem=...`; `--threads`, `--timeout` and
`--max-source-mib` are configurable. An explicit `--memory-gib` caps the estimate
budget and must never exceed the actual allocation.

Read-only inspection works before the final checkpoint exists:

```bash
python scripts/eval/full_models.py --dry-run
```

The direct chain above already queues this final stage after held-out evaluation.
For a separately submitted held-out job, queue it once with its job ID:

```bash
FULL_JOB=$(sbatch --parsable \
    --dependency="afterok:${EVAL_JOB:?Held-out evaluation job ID required}" \
    --kill-on-invalid-dep=yes scripts/eval/full_models.sh)
FULL_JOB=${FULL_JOB%%;*}
```

Once training has finished, the same launcher can run independently:

```bash
sbatch scripts/eval/full_models.sh \
    --config "$RUN_ROOT/train/config.json" \
    --checkpoint "$RUN_ROOT/train/agent/models/model_1200.pt" \
    --output "$RUN_ROOT/full_models/model_1200"
```

No historical baseline timings or execution caches are reused. Existing output
must match manifest, checkpoint, source, compiler, correctness, timing and CPU
provenance; otherwise use a new output path. Strict checkpoint loading remains in
the shared evaluator, including compatible V5 checkpoints with their matching
configuration. Full-model inference uses the original training architecture;
it does not retrain or split programs.

Eight exports have elided weights; ResNeXt lacks required external BatchNorm
state. These nine entries are retained and reported as unsupported preparation,
with no substituted weights. The other twelve are eligible for an attempt;
compilation, correctness and profitability remain unverified until execution.
The job exits nonzero if any model is unsupported or fails, while retaining all
completed results. This is full-program transfer evaluation: source models may
overlap the origins of extracted training cases, so it is not an independent
held-out-model claim.

Outputs use `results/v6_training/full_models/model_1200/`: `manifest.json`,
`evaluation/comparison.csv`, `evaluation/evaluations.json`,
`evaluation/summary.json`, per-model schedules/IR/logs and `geometric_mean.md`.
The Markdown speedup includes valid/attempted coverage. Slurm logs use
`logs/full_models_<jobid>.out` and `.err`. No full-model job has been launched.

## Operation and block stages

Run membership comes solely from `config/v6/v6_training_benchmarks.csv`, including
its established train/eval assignments. The two expensive diagnostic cases are
omitted as CSV rows; there is no case-specific exclusion logic. Previous inactive
training and diagnostic folders are preserved in
`results/v6_previous_runs_20261206.tar.gz` after cleanup. Use one canonical active
folder and generate current preparation, sanity evidence and both baseline splits:

```bash
export RUN_ROOT="$PWD/results/v6_training"
export SANITY_OUTPUT="$RUN_ROOT/sanity"
```

After environment activation and `mkdir -p logs`, submit these stages through the
linked guide's `afterok` chain, or wait and inspect each result before manually
submitting its successor:

| Order | Default no-argument entry point |
| --- | --- |
| 1 | `sbatch scripts/data/prepare_v6.sh` |
| 2 | `sbatch scripts/utils/check_execution.sh` |
| 3 | `sbatch scripts/baseline/measure_baselines.sh` |
| 4 | `sbatch scripts/train/train.sh` |
| 5 | `sbatch scripts/eval/eval.sh` |
| 6 | `sbatch scripts/eval/full_models.sh` |

The standard preparation wrapper reads the CSV through the existing generic
preparer; it does not regenerate membership through the historical split generator.
Preparation logs use `logs/prepare_<jobid>.out` and `.err`. The expected selection
is 7,623 training and 1,822 evaluation cases; verify generated `selection.json`
and manifests after preparation. Removing two rows does not correct the general
memory estimator or guarantee that every remaining workload completes.

The training command requests four Dask CPU worker jobs after preflight and
waits up to 21,600 seconds (six hours) for at least one. It validates all workers
currently connected, starts with those available, and admits later arrivals
only between iterations. The active execution batch keeps a fixed worker list;
64 benchmarks per iteration and the PPO update remain unchanged. It does not reuse the
legacy distributed policy collector: `dask_node_count`, `DASK_NODES` stay zero
and `DASK_TRAINING_ONLY=1`; the new pool uses `execution_backend` instead.

The linked guide includes current execution checks, baseline/cache isolation,
manual reporting and checkpoint inference commands. Inspect the current sanity
result and job logs for native verification rather than relying on configuration
values alone.
Historical experiments retain their own selections and resource profiles; for
the MatMul study, use [its README](../experiments/02_matmul_study/README.md).
The sections below describe explicit overrides and shared command patterns.

Paths containing `EXPERIMENT` and job IDs such as `JOB_ID` are placeholders:
replace them with the actual experiment directory and numeric Slurm job IDs.
Submit from the repository root. Commands use explicit paths; no persistent
experiment-specific shell variables are required.

## Environment and logs

```bash
cd /scratch/ab13817/Code/MLIR-RL-V2
export PATH="/opt/slurm/default/bin:$PATH"
PROJECT_ROOT="$PWD"
source scripts/utils/environment.sh
export PYTHONUNBUFFERED=1
mkdir -p logs experiments/EXPERIMENT/logs
command -v sbatch
```

The shared environment helper sources `.env` through Bash and configures the
`mlir` Conda prefix, compiler libraries, and Python imports. Batch launchers source
it themselves; direct Python commands require this setup. `PROJECT_ROOT` is the
input expected by that helper. Log directories must exist before `sbatch`, since
Slurm opens stdout/stderr before executing the script.

Inspect the selected configuration before launching. The `implementation` field
chooses the agent package; architecture/action/learning fields must match the
checkpoint. Set `CONFIG_FILE_PATH` before importing an agent directly, since
configuration singletons load it on first use. The shell launchers do this for
you. Register new runs in root `experiments.json` before submission, then record
the printed job IDs there.

## Prepare benchmarks and baselines

Experiment-specific preparation is the preferred entry point when a CSV contains
an explicit training/evaluation split:

```bash
sbatch experiments/EXPERIMENT/prepare.sbatch
```

The reusable preparer reads the existing inventory categories and operation types.
Select a category explicitly when the inventory also contains full models. It
stages symlinks and preserves the template policy and learning settings:

```bash
python scripts/data/prepare_benchmarks.py \
  --inventory experiments/EXPERIMENT/benchmark_inventory.csv \
  --category single_operations multi_operation_blocks \
  --template config/v6/v6_training.json \
  --output experiments/EXPERIMENT/results/train --dry-run
```

Remove `--dry-run` to create symlinks, source hashes, manifests, and a concrete
configuration. Existing incompatible artifacts are refused. Keep original
`data/` payloads unchanged and store generated artifacts in the experiment.

For an existing CSV split, use the same command with
`--csv experiments/EXPERIMENT/benchmarks.csv`. Required CSV columns are
`dataset,benchmark,split`; values of `split` must be `train` or `eval`. Preparation
creates `train/` and `eval/` manifests without choosing a new split. Optional
`--operation linalg.matmul` selects the exact inventory operation name.

Measure baselines through the shared runner:

```bash
sbatch --partition=compute --constraint=jubail \
  --nodes=1 --ntasks=1 --cpus-per-task=32 --mem=128G \
  --output=experiments/EXPERIMENT/logs/baseline_%j.out \
  --error=experiments/EXPERIMENT/logs/baseline_%j.err \
  scripts/run.sh python scripts/baseline/measure_baselines.py \
  --manifest experiments/EXPERIMENT/results/train/manifest.json
```

The default configuration is the `config.json` beside the manifest; pass
`--config PATH` to use another. `--dry-run` checks resource admission without
native execution; `--retry-failed` retries unsuccessful rows while retaining
successful timings. Nonpositive or missing timings prevent training. A baseline
must match the rollout CPU model, compiler, selected agent sources, preprocessing,
and execution thread count. Prefer an experiment wrapper that measures baselines
and trains inside one allocation.

## Fresh training

Check argument/configuration routing without training or submission:

```bash
bash scripts/train/train.sh experiments/EXPERIMENT/results/train/config.json --dry-run
bash scripts/train/train.sh experiments/EXPERIMENT/results/train/config.json --gpu --dry-run
bash scripts/train/train.sh experiments/EXPERIMENT/results/train/config.json --cpu --dry-run
```

Submit an experiment's reviewed resource profile:

```bash
sbatch experiments/EXPERIMENT/train.sbatch
```

V6 policy training requires CUDA by default. The shared launcher's no-argument
path already requests the A100 resource profile. `--gpu` is an explicit alias;
`--cpu` deliberately opts out. Missing CUDA or parameters on the wrong device
cause an error rather than a CPU fallback. Explicit non-V6 profiles retain CPU
defaults unless GPU execution is requested.

For a prepared local CPU policy run (`execution_backend=local`) with valid
matching CPU baselines, use the CPU-only launcher and enlarge its driver
allocation. Device selection and execution backend are separate settings:

```bash
sbatch --cpus-per-task=96 --mem=256G --time=1-00:00:00 \
  --output=experiments/EXPERIMENT/logs/train_%j.out \
  --error=experiments/EXPERIMENT/logs/train_%j.err \
  scripts/train/train_cpu.sh experiments/EXPERIMENT/results/train/config.json
```

An explicit A100 80 GB driver request for a prepared Dask configuration is:

```bash
sbatch --partition=condo --qos=c2 --constraint='jubail&80g' --gres=gpu:a100:1 \
  --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=32G --time=4-00:00:00 \
  --output=experiments/EXPERIMENT/logs/train_%j.out \
  --error=experiments/EXPERIMENT/logs/train_%j.err \
  scripts/train/train.sh experiments/EXPERIMENT/results/train/config.json --gpu
```

`--mem` reserves host RAM; GPU memory is determined by the requested GPU type and
node constraint. The policy/model and PPO updates use CUDA; isolated benchmark
workers hide CUDA visibility and keep their 12-core LLVM OpenMP budget. Dask
workers independently enforce physical-core and RAM admission on each node.
Inspect `results_dir/training_device.json` after model initialization for the
requested/actual policy device, parameter devices and real GPU name. The metadata
is runtime evidence; no actual GPU run has been validated during implementation.

Baseline and sanity CPU-model/source fingerprints must match the CPU workers.
A mismatch aborts startup and requires fresh matching evidence. In local mode
the GPU driver's host CPU is the execution target and must match that evidence.
A local configuration requires `--cpus-per-task=96 --mem=256G` on the driver;
legacy configurations without `execution_backend` retain local execution.
Check available partitions and features with `sinfo -o '%P %G %f'`. Match
resources to the experiment and account limits rather than relying on shared
wrapper defaults. `sbatch` jobs survive terminal disconnection.

GPU partitions must also match your Slurm account associations. A visible
partition does not imply permission to submit there. For this account, `condo`
provides the GPU association; `nvidia` returns an invalid account/partition error.
Check associations and validate the experiment request before submitting:

```bash
sacctmgr -nP show assoc where user="$USER" format=Account,Partition,QOS
sbatch --test-only experiments/EXPERIMENT/train.sbatch
```

`--test-only` checks the request and prints an estimated start without queueing a job.

## Resume

After fresh matching sanity has passed, the prepared CPU-only V6 continuation
uses the launcher with no GPU resource directive:

```bash
sbatch scripts/train/train_cpu.sh --resume "$RUN_ROOT/train/agent"
```

This requests compute/medium/Jubail, four CPUs, 32 GiB and four days. It delegates
to the shared training wrapper with `--cpu`, requests the configured target of
four 24-core/160-GiB benchmark workers, and starts after its minimum of one
validates. It restores model/optimizer state from the
latest saved checkpoint. The GPU attempt's metrics/device record and checkpoint
backup are preserved under `train/agent/attempt_gpu_19750346/`; its schedule
snapshots remain beside the active schedule files. Native execution artifacts
are preserved in verified archives, and compatible central timing caches remain
in place. CPU job `19768814` completed
step 753 and failed during collection for 754 because the file-count quota was
exhausted. Resume restores `model_753.pt` and its optimizer, starting at 754;
policy, reward and action-space settings are unchanged.

Verified archival on 2026-12-09 reduced the file count from 1,206,798 to 469,783,
below both the 500,000 soft and 1,000,000 hard limits. Training execution and
baseline artifacts are preserved in `execution_artifacts_before_resume_753.tar.zst`
and `baseline_artifacts_before_resume_753.tar.zst` under `results/v6_training/`;
prior sanity is in `sanity_before_four_workers.tar.zst`. Checkpoints, metrics,
diagnostics and central timing caches remain in place. The recovery repeats the
approved archive/verify/remove operation after training and before held-out
evaluation, avoiding another file-count bottleneck. Archive hashes and
protected-file checks are recorded in
`results/v6_training/four_worker_pool_change.json`; the current archive-stage
batch script is saved in the elastic recovery receipt below.

The elastic pool keeps the direct scheduler query that avoids Dask's shared
worker-detail cache. It validates late workers before adding them to the next
iteration; an already running batch never changes workers. Worker count and
resource-context reporting follow the validated pool. Transport-only baseline
and execution-cache adoption is recorded in
`results/v6_training/elastic_pool_recovery/receipt.json`: native code, inputs and
12-thread budgets are unchanged, and prior timing values are preserved.
Prepared configs reference `train.elastic_pool_compat.json`. Previous sanity
evidence is preserved; the changed runtime/configuration fingerprints require a
fresh sanity job before resuming. Current metric files stay in place so
TensorBoard continues the same CPU curve.

The manual chain is `sanity → CPU training → artifact archive → held-out
evaluation → full models`. It is prepared but has not been submitted. To start
this recovery, submit once from the
repository root; the temporary archive script is copied by Slurm at submission:

```bash
export RUN_ROOT="$PWD/results/v6_training"
export SANITY_OUTPUT="$RUN_ROOT/sanity"
SANITY_JOB=$(sbatch --parsable --export=ALL --qos=medium scripts/utils/check_execution.sh)
SANITY_JOB=${SANITY_JOB%%;*}
TRAIN_JOB=$(sbatch --parsable --export=ALL \
  --dependency="afterok:${SANITY_JOB:?Sanity submission failed}" \
  --kill-on-invalid-dep=yes scripts/train/train_cpu.sh --resume "$RUN_ROOT/train/agent")
TRAIN_JOB=${TRAIN_JOB%%;*}
ARCHIVE_SCRIPT=$(mktemp /tmp/v6_archive.XXXXXX.sbatch)
python - "$RUN_ROOT/elastic_pool_recovery/receipt.json" "$ARCHIVE_SCRIPT" <<'PY'
import json, pathlib, sys
receipt = json.loads(pathlib.Path(sys.argv[1]).read_text())
pathlib.Path(sys.argv[2]).write_text(receipt['post_training_archive_script'])
PY
ARCHIVE_JOB=$(sbatch --parsable --export=ALL \
  --dependency="afterok:${TRAIN_JOB:?Training submission failed}" \
  --kill-on-invalid-dep=yes "$ARCHIVE_SCRIPT")
ARCHIVE_JOB=${ARCHIVE_JOB%%;*}
rm -- "$ARCHIVE_SCRIPT"
EVAL_JOB=$(sbatch --parsable --export=ALL \
  --dependency="afterok:${ARCHIVE_JOB:?Archive submission failed}" \
  --kill-on-invalid-dep=yes --constraint=jubail scripts/eval/eval.sh)
EVAL_JOB=${EVAL_JOB%%;*}
FULL_JOB=$(sbatch --parsable --export=ALL \
  --dependency="afterok:${EVAL_JOB:?Evaluation submission failed}" \
  --kill-on-invalid-dep=yes scripts/eval/full_models.sh)
FULL_JOB=${FULL_JOB%%;*}
```

These commands resume prepared data; they do not rerun preparation or baseline
measurement. Check `squeue -u "$USER"` before submitting another chain.

```bash
sbatch experiments/EXPERIMENT/train.sbatch \
  --resume experiments/EXPERIMENT/results/train/agent
```

The shared equivalent inside a suitable existing allocation is:

```bash
bash scripts/train/train.sh experiments/EXPERIMENT/results/train/config.json \
  --resume experiments/EXPERIMENT/results/train/agent
```

V6 resumes on CUDA by default; use `--cpu` with matching CPU Slurm overrides for
an intentional CPU resume. Resume selects the highest numeric `model_N.pt`,
restores compatible weights and available optimizer state, and continues at the
saved iteration plus one. Check the log for optimizer restoration; a weights-only
resume is different. `nb_iterations` is the target total, not an additional budget.
Architecture, action space, dataset, and baseline metadata must remain compatible.
Do not run two trainers against one output directory. Fresh training refuses
existing results, and canonical V6 preflight rejects `FORCE_NEW`; use a compatible
resume or a fresh `RUN_ROOT`.

## Evaluation

Use the experiment wrapper for the intended held-out manifest and checkpoint:

```bash
sbatch experiments/EXPERIMENT/eval.sbatch
```

The checked benchmark evaluator can also run independently:

```bash
sbatch --partition=compute --constraint=jubail \
  --nodes=1 --ntasks=1 --cpus-per-task=32 --mem=128G \
  --output=experiments/EXPERIMENT/logs/eval_%j.out \
  --error=experiments/EXPERIMENT/logs/eval_%j.err \
  scripts/run.sh python scripts/eval/evaluate_benchmarks.py \
  --manifest experiments/EXPERIMENT/results/eval/manifest.json \
  --config experiments/EXPERIMENT/results/train/config.json \
  --checkpoint experiments/EXPERIMENT/results/train/agent/models/model_ITERATION.pt \
  --output experiments/EXPERIMENT/results/evaluation/model_ITERATION/evaluation
```

Replace `ITERATION` with a saved iteration number. The manifest determines exactly
which benchmarks are evaluated; it must contain evaluation rows only for a
held-out study. Defaults are one measurement worker and 12 physical CPU cores/OpenMP threads, three
correctness cases, five warmups, five timed calls, and three trials. Increase
workers deliberately, since concurrent compilers and memory traffic affect final
timings. `--retry-failed` preserves successful outcomes. Changed settings require
a separate output directory rather than mixing protocols.

Results include `comparison.csv`, `summary.json`, and per-benchmark artifacts.
The checked evaluator also writes `SCHEDULE.md`, with expandable sections for
chosen actions, application outcomes and links to the transformed MLIR. The
manifest-based training dispatcher maintains `results_dir/SCHEDULE.md` and a
compact `schedules.json` index with the latest sampled schedule per benchmark.
Training samples and final-checkpoint greedy evaluation schedules are identified
separately. The MatMul training wrapper backfills available historical schedules
before resuming. Reports add only a few files; verbose worker artifacts can still
consume substantial file quota during long runs.
Numerical errors, compiler failures, timeouts, and incompatible checkpoints remain
explicit. Speedup summaries include only valid cases; inspect coverage as well.
Generate reports from saved measurements:

```bash
python scripts/checkpoint/report.py \
  --evaluation experiments/EXPERIMENT/results/evaluation/model_ITERATION/evaluation \
  --manifest experiments/EXPERIMENT/results/eval/manifest.json \
  --output experiments/EXPERIMENT/results/evaluation/model_ITERATION/report
```

The same report command merges compatible saved campaigns. With `--manifest`
it writes CSVs and plots; without it, `--output` is a JSON summary file:

```bash
python scripts/checkpoint/report.py \
  --evaluations experiments/EXPERIMENT/results/evaluation/first/evaluation \
                experiments/EXPERIMENT/results/evaluation/second/evaluation \
  --output experiments/EXPERIMENT/results/evaluation/combined_summary.json
```

The geometric mean is computed across the common set of valid benchmarks. A
failed, missing or numerically incorrect case is excluded and remains visible
in coverage; a partial-coverage geometric mean does not describe every selected
benchmark. Duplicate labels and incompatible protocols or fixtures are rejected.

`scripts/eval/eval.sh CONFIG --checkpoint ITERATION` now delegates to the same
checked evaluator. Legacy JSON values supply membership only; old timings and
native completion markers are not reused. With no arguments it selects the
default V6 run's final checkpoint and held-out manifest. Use
`config/v6/checkpoints_existing.json` with the shared evaluator for compatible
existing V5/V6 weights, and `--schedule-only` for greedy scheduling without timings.
Default execution follows each policy's compiler implementation; `--threads N`
overrides the 12-core evaluation budget independently of historical training.

## Order jobs with dependencies

Run the first command, replace `PREPARE_JOB_ID` with its returned numeric ID, then
replace `TRAIN_JOB_ID` with the ID returned by the second command:

```bash
sbatch --parsable experiments/EXPERIMENT/prepare.sbatch
sbatch --parsable --dependency=afterok:PREPARE_JOB_ID experiments/EXPERIMENT/train.sbatch
sbatch --parsable --dependency=afterok:TRAIN_JOB_ID experiments/EXPERIMENT/eval.sbatch
```

`afterok` starts a stage only after its prerequisite succeeds. A cancelled or
failed prerequisite can leave `DependencyNeverSatisfied`; resubmission needs a
new dependency. Verify the intended final checkpoint, since a graceful early stop
can otherwise return success after saving partial training progress.

## Monitor and stop jobs

```bash
squeue -u "$USER" -o '%.18i %.24j %.10T %.12M %.20N %R'
squeue --start -j JOB_ID
scontrol show job JOB_ID
tail -F experiments/EXPERIMENT/logs/train_JOB_ID.out \
        experiments/EXPERIMENT/logs/train_JOB_ID.err
sstat -j JOB_ID.batch --format=JobID,NTasks,AveCPU,AveRSS,MaxRSS
sacct -j JOB_ID --format=JobID,JobName,State,ExitCode,Elapsed,AllocCPUS,ReqMem,MaxRSS,NodeList
```

`Priority`/`Resources` means queued for an allocation; `Dependency` means waiting
for another job. Start estimates can change. `scontrol` shows exact log paths and
resources. Logs appear when a job starts. Inspect `sacct` after it leaves the
queue; `ExitCode` is `exit_status:signal`. Sampled CPU/RSS accounting does not
necessarily describe the aggregate instantaneous usage of all compiler workers.

To stop a particular batch job, inspect its ID and cancel that ID explicitly:

```bash
scontrol show job JOB_ID
scancel JOB_ID
```

Never cancel the interactive allocation hosting the editor/agent or use user-wide
cancellation. Cancellation can stop workers before a new checkpoint is saved;
resume from a complete existing checkpoint. In a foreground training session,
Ctrl+C once requests a stop at a safe boundary after training initialization.
Wait for the checkpoint-save message; a second signal forces interruption.

## Locate outputs

The configured `results_dir` is flat, with `models/`, `logs/`, and metadata; do not
assume a `run_N/` subdirectory. The checked evaluator writes to its explicit
`--output` directory, and reports to their own `--output`. Keep checkpoints,
baselines, native diagnostics, Slurm logs, and evaluation artifacts together in
an experiment's documented layout. Preserve existing outputs when changing the
architecture or execution hardware.

See [the V6 guide](pipeline/V6_TRAINING.md) for default paths and manual stages,
[benchmark workflow](pipeline/BENCHMARK_WORKFLOW.md) for protocol details,
and historical experiment READMEs for their explicit profiles.
