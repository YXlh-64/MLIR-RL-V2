# MatMul training and evaluation

Train the current V6 policy on the CSV's **389 training benchmarks**, then evaluate
on its **20 held-out benchmarks**. The Transformer, action space, PPO objective,
reward, rollout collection, and hyperparameters match
[`config/v6/v6_current_features.json`](../../config/v6/v6_current_features.json).
The policy uses CUDA during training; compiled MatMul benchmarks execute on CPU.
The optional oracle stage below compares the frozen evaluated schedules with
BLIS and OpenBLAS, without retraining.

## Current checkpoint 1200 comparison

[`oracle_current.sbatch`](oracle_current.sbatch) compares the general V6
checkpoint `results/v6_training/train/agent/models/model_1200.pt` with BLIS on
the original 20 evaluation rows. All 20 also belong to the current V6 held-out
split, with no training identity or source-content overlap. The 20 rows contain
15 unique source contents; the original row multiplicity is preserved.

The CPU-only job reserves 12 distinct physical cores and 64 GB on Bergamo. It
first freezes greedy schedules with the shared evaluator's `--schedule-only`
mode, then measures original MLIR, scheduled MLIR and BLIS with identical saved
inputs and affinity. MLIR receives 12 OpenMP threads; the installed BLIS uses
12 pthreads, checked through its own API. The protocol uses three nonzero input
cases, five warmups, ten timed repetitions and three shuffled paired trials.
Numerical failures are excluded from the common-valid geometric means. The saved
measurement audit confirms all 180 workers used CPU pool 0–11, a 12-thread
budget and identical call counts. The resource allocation and testing protocol
match; internal binding differs: LLVM OpenMP uses singleton core places, while
BLIS pthreads inherit the whole pool. Configured thread counts do not establish
that 12 threads were simultaneously busy. See
`results/analysis/model_1200_threads12/resource_verification.json`.

The prepared manifest, selection provenance and new outputs live under
`results/oracles/model_1200_threads12/`. Submit from the repository root:

```bash
sbatch experiments/02_matmul_study/oracle_current.sbatch
```

The final tables and geometric means are written under that run's
`measurements/` directory. Existing result reuse requires matching provenance,
inputs, checkpoint, compiler, CPU model and measurement settings.

Generate or refresh the PNG plots from the saved results without Slurm or new
benchmark executions:

```bash
conda activate mlir
python experiments/02_matmul_study/plot_evaluation.py \
    --input experiments/02_matmul_study/results/oracles/model_1200_threads12/measurements \
    --output experiments/02_matmul_study/results/analysis/model_1200_threads12
```

The plots show only the held-out checkpoint/oracle comparison:

- `figures/checkpoint_vs_oracle_gap.png`: paired oracle latency / checkpoint
  latency for each benchmark and the geometric mean. Above 1 means the
  checkpoint is faster; below 1 means the oracle is faster.
- `figures/checkpoint_vs_oracle_latency.png`: measured checkpoint and oracle
  latencies in milliseconds.

Both include all evaluation benchmarks on the same axes. Rerunning refreshes
only these derived evaluation outputs. The current campaign includes BLIS;
OpenBLAS was not measured in this run.

## Files and resources

[`config.json`](config.json) is the experiment template: 1,000 training iterations,
64 benchmark episodes per collection round, four PPO epochs, seed 42. Preparation
writes the concrete training configuration under `results/train/config.json`.
Edit the template before the first preparation. Existing outputs reject a changed
selection or template so that earlier results are preserved.

| Stage | Script | CPUs | Host RAM | Partition / constraint | GPU | Time limit |
| --- | --- | ---: | --- | --- | --- | --- |
| Preparation | [prepare.sbatch](prepare.sbatch) | 32 | 128 GB | compute / jubail | none | 30 minutes |
| Baselines + training | [train.sbatch](train.sbatch) | 32 | 128 GB | condo / 80g | 1 A100 80 GB | 24 hours |
| Held-out baselines + evaluation | [eval.sbatch](eval.sbatch) | 4 | 16 GB | compute / bergamo | none | 4 hours |
| BLIS + OpenBLAS oracles | [oracle.sbatch](oracle.sbatch) | 32 | 16 GB | compute / bergamo (c2) | none | 4 hours |

The training request is `--gres=gpu:a100:1 --constraint=80g`, using GPU types and
features reported by this cluster. A runtime check requires at least 64 GiB VRAM
visible to PyTorch. `--mem=128G` reserves separate host RAM. Queue availability and
account limits determine start time; the time limit is not a duration estimate.

This account's GPU association is with `condo`; `nvidia` rejects submissions with
`Invalid account or account/partition combination specified`. The `condo`
partition includes A100 80 GB nodes. Verify the current account associations and
validate requests without submitting jobs:

```bash
sacctmgr -nP show assoc where user="$USER" format=Account,Partition,QOS
sbatch --test-only experiments/02_matmul_study/train.sbatch
sbatch --test-only experiments/02_matmul_study/eval.sbatch
```

`--test-only` prints a scheduling estimate and does not queue a job.

[`scripts/data/prepare_benchmarks.py`](../../scripts/data/prepare_benchmarks.py) uses
`scripts.utils.benchmark_data.prepare_dataset` to
create symlinks, inventory snapshots, manifests, and configurations for each split.
It verifies CSV dimensions against source entry types and rejects duplicates,
unsupported operation categories, and matching cases across splits. Source MLIR
files are read only. No timings are invented, and preparation runs no compiler.

Training reuses `scripts/baseline/measure_baselines.py` and
`scripts/train/train.sh --gpu`. Baselines are measured inside the training
allocation so their CPU model matches the rollout CPU. The existing one-thread
benchmark protocol, native process isolation, and memory admission are retained.
Compiler workers remain CPU-only while the training driver samples and updates
its policy on CUDA. Without `--gpu`, the shared training launcher retains
its existing CPU behavior.

Evaluation uses only `results/eval/manifest.json`, strict checkpoint loading,
gradients disabled, and greedy actions in evaluation mode. It reuses
`scripts/eval/evaluate_benchmarks.py` and `scripts/checkpoint/report.py`.
The default is one CPU thread and one measurement worker, three correctness cases,
five warmups, five timed calls, and three trials (seed 2026). Both baseline and
scheduled code run on the evaluation CPU. Reported speedup uses this paired,
checked protocol rather than reusing training reward timings. The separate legacy
held-out baseline JSON is also populated for the standard agent configuration.

Evaluation requests four CPUs and 16 GB host RAM, with no GPU. Baseline workers
are capped by `SLURM_CPUS_PER_TASK`; final measurements still use one worker and
one thread. The Bergamo constraint matches the existing held-out baselines
(AMD EPYC 9754); reusing those baselines on Jubail is rejected. The largest
selected benchmark has a 3.6 GiB estimated evaluation working set, within the
8 GiB admission budget remaining after the runner's 8 GiB memory reserve.

The shared file responsibilities and consolidation map are documented in
[the benchmark workflow guide](../../docs/pipeline/BENCHMARK_WORKFLOW.md).
This directory contains its CSV, configuration, Slurm stages, oracle runner,
regression checks and this README. The preparation logic
lives in the reusable command rather than a separate experiment Python script.

## Review without submitting jobs

Run from the repository root. The job scripts source the existing `.env` through
`scripts/utils/environment.sh`; no additional environment variables are required.

```bash
cd /scratch/ab13817/Code/MLIR-RL-V2
mkdir -p experiments/02_matmul_study/logs
bash experiments/02_matmul_study/prepare.sbatch --dry-run
bash experiments/02_matmul_study/train.sbatch --dry-run
```

These checks write no prepared data and execute no training or compiler work.
A dry run checks configuration and routing; it does not validate CUDA hardware.

## Launch each stage independently

Stage 1 stages the selected files. It does not measure their execution time:

```bash
sbatch experiments/02_matmul_study/prepare.sbatch
```

Stage 2 measures training baselines and trains from scratch. It also repeats the
idempotent staging check, so it can be launched independently of stage 1:

```bash
sbatch experiments/02_matmul_study/train.sbatch
```

Stage 3 requires a saved checkpoint. The default is iteration 1,000; pass an
iteration explicitly to evaluate another existing checkpoint:

```bash
sbatch experiments/02_matmul_study/eval.sbatch
sbatch experiments/02_matmul_study/eval.sbatch 500
```

Choose the evaluation command for the intended checkpoint. These are separate
submission examples; the independent commands do not order jobs automatically.
Jobs submitted with `sbatch` continue after the terminal disconnects. Pending
training/evaluation entries are registered in root `experiments.json`; record
actual job IDs there after submitting.

## Launch in order with Slurm dependencies

The first command prints the preparation job ID. Replace `PREPARE_JOB_ID` in the
second command with that numeric ID, and `TRAIN_JOB_ID` in the third with the ID
printed by the second command:

```bash
sbatch --parsable experiments/02_matmul_study/prepare.sbatch
sbatch --parsable --dependency=afterok:PREPARE_JOB_ID experiments/02_matmul_study/train.sbatch
sbatch --parsable --dependency=afterok:TRAIN_JOB_ID experiments/02_matmul_study/eval.sbatch
```

`afterok` requires a successful predecessor. Training checks that its configured
final checkpoint exists before returning success, so a partial orderly stop does
not release evaluation. Failed or cancelled prerequisites require a new dependency
when the stage is resubmitted.

## Resume and retry

Resume from the latest checkpoint, including its optimizer state and iteration:

```bash
sbatch experiments/02_matmul_study/train.sbatch \
  --resume experiments/02_matmul_study/results/train/agent
```

Wait for any earlier training job to exit before resuming. The target remains
iteration 1,000. Existing baseline measurements are reused and failed entries are
retried. Baseline CPU/compiler/source metadata must still match the resumed job;
a mismatch fails rather than mixing timings from different hardware. A fresh run
in a directory containing checkpoints is refused; do not use `FORCE_NEW=1`.

Retry failed held-out evaluations using the same protocol and checkpoint:

```bash
sbatch experiments/02_matmul_study/eval.sbatch 1000 --retry-failed
```

## Monitor jobs

Replace `JOB_ID` and `TRAIN_JOB_ID` below with the returned numeric IDs:

```bash
squeue -u "$USER" -n matmul-prepare,matmul-train,matmul-eval \
  -o '%.18i %.24j %.10T %.12M %.20N %R'
scontrol show job JOB_ID
tail -F experiments/02_matmul_study/logs/train_JOB_ID.out \
        experiments/02_matmul_study/logs/train_JOB_ID.err
sacct -j JOB_ID --format=JobID,JobName,State,ExitCode,Elapsed,AllocCPUS,ReqMem,MaxRSS,NodeList
srun --jobid=TRAIN_JOB_ID --overlap --exact --nodes=1 --ntasks=1 --cpus-per-task=1 nvidia-smi
```

Slurm creates log files when each job starts. `PENDING (Dependency)` means that a
prior stage must finish; `Priority` or `Resources` means it is waiting for an
allocation. Read `sacct` and logs after a job leaves the queue. Training output
reports baseline coverage, the GPU name/VRAM, collection, PPO updates, and saved
checkpoints. The `srun` example inspects an existing training allocation.

## Results

All generated artifacts remain inside this experiment and are ignored by Git:

```text
logs/                              Slurm stdout/stderr, named by stage and job ID
results/selection.json              CSV/template hashes and split counts
results/train_inventory.csv         Training inventory snapshot
results/eval_inventory.csv          Evaluation inventory snapshot
results/train/benchmarks/           Symlinks for 389 training files
results/train/manifest.json         Training source hashes and identities
results/train/config.json           Concrete V6 training configuration
results/train/baselines/            Timings, metadata, coverage, worker artifacts
results/train/agent/models/         model_N.pt checkpoints
results/train/agent/SCHEDULE.md     Latest sampled training schedule per benchmark
results/train/agent/schedules.json  Compact schedule index retained across resume
results/train/agent/logs/           Policy and native execution diagnostics
results/eval/                       Held-out staging and legacy baseline artifacts
results/evaluation/model_1000/
  evaluation/comparison.csv         Per-benchmark speedups and status
  evaluation/summary.json           Valid coverage and speedup summary
  evaluation/SCHEDULE.md            Greedy choices, application outcomes and MLIR links
  report/summary.json               Checked report data
  report/per_benchmark_speedups.png Individual held-out results
  report/operation_type_speedups.png MatMul geometric mean over valid cases
```

`SCHEDULE.md` uses the expandable benchmark sections from Experiment 01. Training
recovers the latest available historical choices before resume and refreshes one
record per benchmark after each collection. These are sampled training choices,
not the final policy's greedy schedules. The report distinguishes chosen actions
from returned histories and records timing failures and vectorization fallback.
Missing historical artifacts are shown as missing rather than reconstructed.
Only two compact report/index files are added; the full execution traces remain
separate. They are not deleted automatically.

Evaluation writes its own `evaluation/SCHEDULE.md`, listing every selected
benchmark, the checkpoint, chosen actions, actual application outcomes and links
to `schedule.json`, `applied_actions.json` and `scheduled.mlir`. Failed or partial
schedules remain visible. Its measurement and correctness protocol is unchanged.

Retrieve the final checkpoint and inspect results with:

```bash
ls -lh experiments/02_matmul_study/results/train/agent/models/model_*.pt
cat experiments/02_matmul_study/results/evaluation/model_1000/evaluation/summary.json
head -n 25 experiments/02_matmul_study/results/evaluation/model_1000/evaluation/comparison.csv
```

Regenerate reports from saved measurements without executing benchmarks:

```bash
python scripts/checkpoint/report.py \
  --evaluation experiments/02_matmul_study/results/evaluation/model_1000/evaluation \
  --manifest experiments/02_matmul_study/results/eval/manifest.json \
  --output experiments/02_matmul_study/results/evaluation/model_1000/report
```

Use the `mlir` environment from the general [command guide](../../docs/TRAINING_COMMANDS.md)
for direct Python commands. Failed compilation, timeout, incompatible checkpoints,
and numerical failures remain explicit outcomes. Only valid cases contribute to
speedup summaries; inspect coverage before interpreting an average.

## Pipeline verification

```bash
PROJECT_ROOT="$PWD"
source scripts/utils/environment.sh
python -m unittest discover -s experiments/02_matmul_study -p 'test_pipeline.py' -v
bash -n experiments/02_matmul_study/prepare.sbatch experiments/02_matmul_study/train.sbatch experiments/02_matmul_study/eval.sbatch
```

## Benchmark selection and provenance

The benchmark CSV and extraction notes live in `experiments/02_matmul_study/`.

Task 1 originally produced [matmul_benchmarks.csv](matmul_benchmarks.csv): **428 files**,
comprising **202** from `data/mlir_rl_v1_paper/` and **226** from
`data/ops_and_blocks/`. Each row preserves the exact `.mlir` filename; resolve it
as `data/<dataset>/<benchmark>`.

The current CSV contains **409 files**: **202** from `mlir_rl_v1_paper` and **207**
from `ops_and_blocks`. Adding the split preserved this current row set and order.

The columns are `dataset,benchmark,M,N,K,split`, where the input matrices have shapes
`A[M,K]` and `B[K,N]`, and the output/accumulator has shape `C[M,N]`.
`linalg.matmul` computes `C_out = A @ B + C_in`. Dimensions come from the actual
operation operands, rather than filename suffixes (the paper dataset's suffixes
use the order `M,K,N`). Existing files with identical shapes or contents retain
their separate identities.

CSV generation reused the complete
[benchmark inventory](../01_performance_diagnosis/benchmark_inventory.csv) and
[`benchmark_data.inventory_entries`](../../scripts/utils/benchmark_data.py).
Selection required category `single_operations`, operation count `1`, and exact
operation type/count `{"linalg.matmul": 1}`. At extraction, the inventory covered
all **9,468** MLIR files across the three dataset folders, including full models,
with no incomplete, stale, or duplicate filename coverage.

Each selected file was additionally parsed using the existing MLIR bindings and
[`benchmark_backends.ir_inventory` / `tensor_type`](../../scripts/utils/benchmark_backends.py).
These checks required one defined `@main` entry with one direct `linalg.matmul`,
no other Linalg operations
(excluding `linalg.index`/`linalg.yield`, following the inventory convention), and
compatible static rank-2 operand shapes. No selected file failed these checks.
Only filenames were checked for inventory coverage across excluded files; their
operation classifications came from the existing inventory.

The [V6 operation classifier](../../rl_autoschedular/rl_autoschedular_v6/state.py)
uses actual MLIR operation names but groups `batch_matmul` under the broader
`OperationType.Matmul`. This extraction uses the exact 2D `linalg.matmul` type,
consistent with the separate `matmul`/`batch_matmul` cases in
[`scripts/baseline/get_pytorch_times.py`](../../scripts/baseline/get_pytorch_times.py).
Consequently, **53 standalone `linalg.batch_matmul` files are excluded**, along
with all multi-operation blocks and full programs. This is the scope distinction
to retain when interpreting the count. The selected files contain both `f32`
and `f64`; the CSV records dimensions, while element types remain in the MLIR.

During CSV generation, all four extraction tests passed. SHA-256 checks before
and after generation confirmed that all 428 selected source files were unchanged.
The CSV was also checked for reproducibility, positive dimensions, and unique
dataset/filename identities. The extraction script and its tests were removed
afterward at the user's request.

## Training and evaluation split

The `split` column contains `train` or `eval`: **389 training files** and
**20 evaluation files** (4.9% of the current CSV).

Every row is a `linalg.matmul` operation. The categories below describe source
model families, using the benchmark-name prefix convention from
[`scripts/data/split_json.py`](../../scripts/data/split_json.py).
Dimension-named `matmul_*` files form the plain `matmul` family.

| Source family | Training | Evaluation |
| --- | ---: | ---: |
| matmul | 383 | 2 |
| albert | 0 | 1 |
| bert | 0 | 1 |
| convnext_tiny | 0 | 1 |
| efficientnet_b0 | 0 | 1 |
| gat | 1 | 2 |
| gin | 2 | 2 |
| gpt2 | 2 | 2 |
| mobilenet_v3_small | 0 | 2 |
| resnet50 | 0 | 1 |
| resnext50 | 0 | 1 |
| vgg16 | 1 | 2 |
| vit_b_16 | 0 | 2 |
| **Total** | **389** | **20** |

Selection takes the smallest and largest `M*N*K` cases per family, with ties
ordered by `(M,N,K)`, dataset, and filename. Families with one file contribute
one evaluation file; families with two files contribute both. For plain `matmul`,
candidates are restricted to dimension/dtype combinations occurring once in the
current CSV, avoiding selection of one copy of a duplicated kernel.

All dimensions and operand types were checked against parsed MLIR. No identical
`(M,N,K,operand dtypes)` combination appears in both splits, including cases
shared by different model families. Some evaluation files still share cases
with each other, so 20 files represent 15 distinct dimension/dtype combinations.
Families with at most two files have no training rows under this selection.

The incomplete row for `ops_and_blocks/matmul_128_512_512.mlir` had its missing
`N=512` and `K=512` recovered from its MLIR operands. Existing populated values
and dataset files were preserved. This step changes only the CSV and its notes;
it launches no training or benchmark runs.

## BLIS and OpenBLAS oracles (Task 3)

[`oracle.sbatch`](oracle.sbatch) requests **32 CPUs, 16 GB host RAM, no GPU** on
`compute`, QoS `c2`, with the `bergamo` constraint. Measurements use **one worker
and one pinned CPU thread**, matching the completed policy evaluation. The extra
CPUs accelerate dependency compilation; they do not enable parallel timing runs.
The runner checks the CPU model (AMD EPYC 9754), compiler binaries and executor
sources against the saved evaluation before measuring.

The exact selection comes from `results/eval/manifest.json`, checked against
`results/evaluation/model_1000/evaluation/campaign.json` and `evaluations.json`.
All 20 rows are retained, including duplicate kernels from different model
families. The original MLIR parser and SSA reference translator extract shapes,
precision and semantics; filenames are not used to infer dimensions. These files
contain two f64 and eighteen f32 operations with contiguous row-major A, B and C:
`C_out = A @ B + C_in`. Consequently GEMM uses `alpha=1`, **`beta=1`**, no transpose,
and the original precision. Unsupported operations, layouts or precision are
rejected rather than silently converted.
The source tensor types do not encode physical strides. Row-major storage comes
from the existing executor's C-contiguous NumPy/memref ABI; the library runner
uses those same `(K,1)`, `(N,1)`, `(N,1)` strides. Encoded/custom layouts are not
assumed equivalent to that ABI.

### Dependencies

The existing `mlir` environment supplies Python, NumPy, MLIR bindings, GNU Make,
Git and the Conda GCC compiler. Its installed OpenBLAS is used directly through
CBLAS, with the resolved library path, binary hash, build configuration and CPU
target recorded. Check it with:

```bash
conda list -n mlir libopenblas
ls /home/ab13817/.conda/envs/mlir/lib/libopenblas.so.0
```

Only if missing, install OpenBLAS before running the experiment:

```bash
conda install -n mlir -c conda-forge libopenblas
```

[`build_oracles.sh`](build_oracles.sh) downloads and builds official BLIS **2.1**
at commit `caf0db6be1202d9c83c79b51e75eceb96aa8b556`, using shared LP64 CBLAS,
pthreads and the upstream `zen3` configuration. The batch script calls this
automatically. Its source/build tree and installed library stay under `deps/`;
the build does not install into Conda or change training dependencies. Internet
access is needed once for the Git clone. If compute-node network access is
restricted, fetch the source from a login node before submission:

```bash
mkdir -p experiments/02_matmul_study/deps
git clone --depth 1 --branch 2.1 https://github.com/flame/blis.git experiments/02_matmul_study/deps/blis-2.1
```

Upstream BLIS 2.1 has no dedicated Zen 4/4c configuration. This run measures its
optimized Zen 3 implementation on Bergamo; it does not establish an upper bound
for every vendor library/build. BLIS's configured native GEMM kernel, available
symbol, MR/NR/MC/NC/KC block sizes and small-matrix thresholds are saved using
[`blis_metadata.c`](blis_metadata.c). These are context settings, **not a dynamic
trace of the kernel taken by each call**; small/unpacked dispatch can differ.
See the official [BLIS build guide](https://github.com/flame/blis/blob/2.1/docs/BuildSystem.md),
[BLIS query API](https://github.com/flame/blis/blob/2.1/docs/BLISObjectAPI.md#query-function-reference)
and [OpenBLAS thread controls](https://www.openmathlib.org/OpenBLAS/docs/runtime_variables/).

### Launch and monitor

Run from the repository root after the saved model_1000 evaluation is complete:

```bash
mkdir -p experiments/02_matmul_study/logs
sbatch --test-only experiments/02_matmul_study/oracle.sbatch
sbatch --parsable experiments/02_matmul_study/oracle.sbatch
squeue -u "$USER"
tail -f experiments/02_matmul_study/logs/oracle_JOB_ID.out
sacct -j JOB_ID --format=JobID,JobName,State,Elapsed,AllocCPUS,MaxRSS,ExitCode
```

Replace `JOB_ID` with the number printed by `sbatch`. To launch after a running
evaluation, use its job ID as the dependency:

```bash
sbatch --dependency=afterok:EVALUATION_JOB_ID experiments/02_matmul_study/oracle.sbatch
```

The first standalone campaign is job **19610023**, executed on **bn011** with the
same CPU model as the saved evaluation. It excludes bn013 because newly created
Slurm steps stalled there during the initial attempt; the editor allocation was
preserved. The completed dependency build and its binaries were retained.

```bash
squeue -j 19610023
tail -f experiments/02_matmul_study/logs/oracle_19610023.out
cat experiments/02_matmul_study/results/oracles/model_1000/summary.json
head -n 21 experiments/02_matmul_study/results/oracles/model_1000/oracle_speedups.csv
```

The runner's read-only preflight checks all selected MLIR files, fixtures and
frozen schedules without compiling or measuring:

```bash
bash -c 'PROJECT_ROOT="$PWD"; source scripts/utils/environment.sh; python experiments/02_matmul_study/oracle_benchmarks.py --preflight'
```

Run registration lives in root `experiments.json`; record subsequent job IDs there.
The scripts do not cancel or change any existing training or interactive job.
Restarting with the same campaign reuses valid completed benchmarks. Retry failed
benchmarks with:

```bash
sbatch --nodelist=bn011 experiments/02_matmul_study/oracle.sbatch --retry-failed
```

Use the original run's node for a retry (`bn011` for the first campaign).
Hardware, library and protocol fingerprints must still match. For a fresh run or
a different host/build, preserve the existing results and select a new directory:

```bash
sbatch experiments/02_matmul_study/oracle.sbatch --output experiments/02_matmul_study/results/oracles/model_1000_repeat
```

### Timing, correctness and results

[`oracle_benchmarks.py`](oracle_benchmarks.py) reuses the original evaluation's
nonzero `inputs.npz` fixtures and fully applied scheduled MLIR; it never samples
another policy schedule. Each of three trials runs original MLIR, frozen RL,
BLIS and OpenBLAS serially on the same pinned core in seeded shuffled order.
Each method has three correctness cases, an untimed first call, five warmups and
five timed calls. Inputs, including C, are reset before **every** call, outside
the timer. Each trial's latency is the median synchronous host-call duration,
using the same `scripts/utils/benchmark_runtime.py` harness as policy evaluation.
Compilation, input restoration, output copying and reference checking are excluded.
MLIR's internal `nanoTime` samples remain diagnostic only. Host latency includes
the respective MLIR/CBLAS Python invocation overhead; it is not pure kernel time.
These are shared-node measurements with warm input-reset/cache conditions, as in
the saved evaluation; clock frequency and other tenants are not controlled.

Both libraries and RL must match all original MLIR outputs with the evaluation's
`rtol=1e-4`, `atol=1e-5`, matching shapes/dtypes and finite values. The libraries
also undergo an independent higher-precision scalar NumPy contraction check
(`einsum`, `optimize=False`: f64 accumulation for f32, long double for f64).
Both checks run outside timing and preserve their maximum absolute errors.
Every candidate speedup uses **the same original-MLIR median from that trial**.
The CSV reports the median of the three paired speedup ratios. RL is remeasured
to share this denominator with the oracles; `prior_rl_speedup` separately retains
the earlier evaluation result. Training reward/baseline JSONs are not denominators.
The unoptimized baseline is the original unscheduled MLIR with the evaluator's
standard lowering and LLVM `-O3` settings.

All results are under `results/oracles/model_1000/`:

| File | Contents |
| --- | --- |
| `oracle_speedups.csv` | Exact filename, dataset, M/N/K, RL/BLIS/OpenBLAS speedups, status, precision/layout and latency diagnostics. |
| `summary.json` | Common-valid coverage and geometric mean speedups over that same set. Check `complete` before using the means. |
| `campaign.json` | Evaluation/fixture/schedule/library/compiler hashes and full timing protocol. |
| `allocation_JOB_STEP.json` | Actual node, Slurm job/step, allocated CPU affinity and selected measurement core. |
| `SCHEDULE.md` | Copy of the frozen evaluation's chosen schedules. |
| `benchmarks/ID/evaluation.json` | All paired trial latencies, numerical checks and method order. |
| `benchmarks/ID/trial_N/METHOD/` | Raw samples, output arrays, CPU affinity, worker log; each library has `library.json` metadata. |
| `deps/blis/config.mk` (under the experiment) | Compiler flags and complete BLIS build configuration, with `source_commit.txt`. |

An incorrect, failed or incomplete benchmark retains its row with blank speedups.
It is excluded from **all three** common-set means; no fallback speedup is treated
as a valid measurement. The process exits nonzero if any selected benchmark fails.
Results are updated after each benchmark; a partial CSV is not a completed campaign.

The initial full-fixture validation is saved in
`results/oracle_validation/correctness.json` (40 library/benchmark checks).
Nineteen benchmarks pass both checks for both libraries. For
`vgg16_matmul_0.mlir` (`K=25088`, f32), BLIS's maximum reference error is about
`4.1e-5`; OpenBLAS's is about `2.9e-6`. BLIS exceeds the fixed pointwise reference
tolerance for some elements, while OpenBLAS passes that check but differs from
original MLIR beyond the pointwise tolerance. These observations are preserved
as validation failures; the runner does not loosen tolerances or change precision
to obtain a speedup. Any corresponding failed campaign row remains blank.
The expected nonzero exit for such a campaign makes Slurm report `FAILED` even
when all measurements ran; inspect the row/trial statuses and output checks to
distinguish that case from a worker or infrastructure failure.

Job 19610023 measured all **20/20** selected benchmarks in **12 minutes 4 seconds**.
All 240 method/trial workers completed measurement on one pinned core, using one
thread. The strict VGG check leaves **19 common-valid benchmarks**; Slurm records
`FAILED`, exit `1:0`, for that validation failure. Peak recorded job-step RSS was
about 1.9 GiB. The geometric means below apply to the same 19-row subset:

| Method | Geometric speedup vs paired original MLIR |
| --- | ---: |
| Frozen RL schedule | 21.00x |
| BLIS | 28.47x |
| OpenBLAS | 19.04x |

`processed_benchmarks == expected_benchmarks` indicates all cases were measured.
`complete` additionally requires every case to pass validation, so it is `false`
for this campaign. These are not geometric means over all 20 benchmarks.

Verification: eight oracle checks, seven shared-workflow checks and ten isolated
worker lifecycle checks passed. The existing V5 parallel-helper suite passed five
checks and skipped its model-initialization check because the MLIR environment
was not sourced for that auxiliary suite; it emitted existing unclosed-file
ResourceWarnings. Python compilation, shell syntax and whitespace checks passed.

Focused regression checks (after setting up the usual MLIR environment) are:

```bash
python -m unittest discover -s experiments/02_matmul_study -p test_oracles.py -v
bash -n experiments/02_matmul_study/oracle.sbatch experiments/02_matmul_study/build_oracles.sh
```

## Evaluation plots

Use the `plot_evaluation.py` command in the current-checkpoint section above.
It reads saved per-trial evaluation measurements and correctness checks, then
writes checkpoint/oracle latency and direct-gap PNGs, a CSV and a concise
geometric-speedup summary. It does not execute benchmarks or inspect training
convergence. Distribution, feature and shape analysis code has been removed.

The direct ratio is `median_trial(oracle_ns / checkpoint_ns)` per benchmark,
followed by a geometric mean across valid evaluation rows. It does not divide
separately aggregated unoptimized-baseline speedups.

```bash
python -m unittest discover -s experiments/02_matmul_study -p test_evaluation_plots.py -v
```

## Task 5 — Explicit action and schedule comparison

The comparison covers **all 20 evaluated MatMuls**, with **19 valid speedup
comparisons**. Read these in order:

1. [ACTION_SPACE.md](results/schedule_comparison/model_1000/ACTION_SPACE.md):
   the complete six-action V6 implementation, exact parameter ranges, frozen
   experiment restrictions, and BLIS-to-action mapping with support categories.
2. [COMPARISONS.md](results/schedule_comparison/model_1000/COMPARISONS.md):
   one side-by-side section per benchmark, including ordered policy decisions,
   applied actions, original-axis tile sizes, loop hierarchies, actual BLIS
   driver/kernel arguments, packing, vector arithmetic, unrolling and speedups.
3. [REPORT.md](results/schedule_comparison/model_1000/REPORT.md):
   action/parameter frequencies, winning and losing cases, geometric means,
   verified observations, limits and controlled experiments for hypotheses.

The unified [schedules.csv](results/schedule_comparison/model_1000/schedules.csv)
contains one row per benchmark. List/dictionary columns are JSON strings; scalar
M/N/K, tile sizes, speedups and status are ordinary CSV columns. Failed original
oracle cases keep their schedules but have blank speedups. They are excluded
from every performance plot/statistic. All 20 schedules contribute to action and
parameter frequencies. The CSV also distinguishes BLIS context caps from
**runtime-observed panel lengths** and records the actual observed kernels.

Three 300-DPI **PNG** figures are under
[`results/schedule_comparison/model_1000/figures/`](results/schedule_comparison/model_1000/figures/):

- `action_selection.png`: actions, exact sequences and interchange orders.
- `parameter_distributions.png`: physical M/N/K policy parameters compared with
  BLIS output blocks and leaf reduction spans (these quantities are labeled
  separately because they are not all equivalent cache parameters).
- `schedules_vs_speedup.png`: actual side-by-side speedups and descriptive
  relationships with BLIS driver, K and selected tile group.

### Regenerate the analysis using the saved trace

Run from the repository root; this reads existing data and executes no MatMuls:

```bash
conda activate mlir
python experiments/02_matmul_study/compare_schedules.py
```

The analysis reuses `plot_evaluation.load_schedule_results` to validate timing records,
correctness eligibility, paired baseline definitions and identities, and the
shared benchmark hashing/JSON helpers. It links existing fixtures, MLIR and JIT
artifacts instead of copying them. Reports, CSV and figures are regenerated in
one directory; there are no per-benchmark copies of the original artifacts.

### Capture effective BLIS paths again

The saved trace covers all 20 cases on bn043, AMD EPYC 9754, one pinned CPU,
one BLIS thread. It observes GEMV/fused AXPY, unpacked SUP (`var1n` and `var2m`),
and packed native GEMM using the **same binary hash as the saved oracle**.
The original timed calls were not traced: replay observations and source
reconstructions are clearly labeled and do not claim retrospective proof.

For a new trace, run within an existing compute allocation with the same CPU
model. This performs one **untimed** BLIS call per benchmark using its saved
fixture case 0; it does not rerun RL, training or oracle performance measurements.
NumPy, Matplotlib and the Conda GCC compiler come from `mlir`; GDB is available
at `/usr/libexec/gdb` on the current HPC system. An alternative GDB location may
be passed with `--gdb /path/to/gdb`.

```bash
conda activate mlir
python experiments/02_matmul_study/compare_schedules.py --trace-blis
```

That explicit flag refreshes the comparison's `blis_trace.json`, then all derived
outputs. To preserve the current trace while capturing a new one:

```bash
python experiments/02_matmul_study/compare_schedules.py --trace-blis --output experiments/02_matmul_study/results/schedule_comparison/model_1000_repeat
```

`blis_trace.json` retains actual entry arguments, SUP packing flags, packed
objects, context values and one-case numerical checks. A passing diagnostic
case does not change the original campaign's three-case correctness status.
The debugger changes timing, so **none of its durations is a performance result**.
BLIS tuning environment overrides are cleared; threads are explicitly set to 1.
`evidence.json` records original source/schedule/code/CSV fingerprints and static
instruction summaries for the replay-selected computational kernels.

### Files and focused verification

- `compare_schedules.py`: extraction, interpretation, BLIS debugger capture,
  unified CSV, Markdown tables/report, and figures; it imports no policy model.
- `trace_blis.c`: small untimed CBLAS driver using the original library and
  saved A/B/C inputs; debug types let GDB inspect optimized BLIS objects without
  rebuilding BLIS. Its executable and raw temporary arrays stay outside the
  repository and are automatically disposed of.
- `test_schedule_comparison.py`: axis remapping, repeated tiling, actual driver
  interpretation, failed-case exclusion, vector-width checks, complete output
  generation, and a small real-fixture GDB integration check when supported.

```bash
python -m unittest discover -s experiments/02_matmul_study -p test_schedule_comparison.py -v
python -m unittest discover -s experiments/02_matmul_study -p test_evaluation_plots.py -v
```

## Training learning curve

Read [LEARNING_CURVE.md](results/train/LEARNING_CURVE.md) or open
[learning_curve.png](results/train/learning_curve.png) to inspect the 1,000-iteration
training history. The figure shows training geometric mean speedup, mean episode
return, PPO entropy, value loss, the logged KL proxy and clipped fraction, with
25-iteration smoothing. The Markdown report contains the geometric mean values
and a cautious convergence assessment. These are sampled training measurements;
only one held-out checkpoint was evaluated, so held-out convergence is unknown.

Regenerate from saved logs without loading models or executing benchmarks:

```bash
conda activate mlir
python experiments/02_matmul_study/plot_learning.py
python -m unittest discover -s experiments/02_matmul_study -p test_learning_curve.py -v
```

`plot_learning.py` aligns scalar streams with completed iterations in both Slurm
stdout logs, including the resume at iteration 992 and variable rollout lengths.
`test_learning_curve.py` checks this alignment and metric aggregation. Only the
PNG and Markdown summary are generated; existing logs and checkpoints are read only.
