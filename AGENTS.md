# MLIR-RL-V2 — Coding Guidelines

Guidance for agents modifying the RL policy, learning algorithms and MLIR
autoscheduler implementation. Python 3.11+, LLVM/MLIR 19, Slurm HPC.
The user's Conda environment is named **`mlir`**. Run commands from
`/scratch/ab13817/Code/MLIR-RL-V2` unless a script explicitly requires otherwise.

## Environment

```bash
cd /scratch/ab13817/Code/MLIR-RL-V2
conda activate mlir
set -a
source .env
set +a
export PYTHONPATH="$PWD:$PWD/rl_autoschedular${PYTHONPATH:+:$PYTHONPATH}"
# Select the configuration BEFORE constructing configuration singletons:
export CONFIG_FILE_PATH=config/v5/v5_single_node.json
```

- Actual environment prefix: `/home/ab13817/.conda/envs/mlir`.
- If Conda is not initialized in the shell, first run
  `source "$(conda info --base)/etc/profile.d/conda.sh"`.
- `.env` supplies `CONDA_ENV`, `LLVM_BUILD_PATH`, `MLIR_SHARED_LIBS`, and the
  AstDumper/PreVec/Vectorizer paths. `CONDA_ENV` is an environment directory.
- `.env` contains Bash parameter expansions. Source it through Bash when setting
  up subprocess environments; do not assume python-dotenv expands all its syntax.
- Main `scripts/train/train.sh` and `scripts/eval/eval.sh` source `.env`, activate
  the configured Conda prefix and add repository/agent paths. Other launchers may
  retain older paths: inspect them before use.
- Local compiler: `llvm-project/build`; helpers: `tools/*/build/bin/`. Copied
  build caches retain old paths; configure a fresh build directory for rebuilding.

## Data and workspace protection

- **Never delete files without explicit permission.** Preserve unrelated edits.
- **`data/` contains irreplaceable local datasets.** Benchmark payloads are ignored;
  do not assume Git/GitHub can recover them. Never run `git clean`, remove `data/`,
  or include it in cleanup sweeps. Change dataset contents only when requested.
- Preserve checkpoints, training outputs and generated artifacts. Use distinct
  output directories when changing model architecture or training behavior.
- **Never cancel the interactive Slurm allocation** hosting the editor/agent.
- “Cleanup <branch>” refers to tracked content on `origin/<branch>`, not local
  untracked files. Clarify ambiguous destructive cleanup requests.
- LLVM, native build output, datasets, local `.env`, weights and most result
  artifacts are excluded by ignore rules. Inspect the relevant `.gitignore`
  before adding files; do not force-add large generated directories.

## Code map and imports

| Location | Responsibility |
| --- | --- |
| `rl_autoschedular/rl_autoschedular_v5/` | V5 policy, environment, transformations, execution and distributed rollout collection |
| `rl_autoschedular/rl_autoschedular_v5_no_transformer/` | Separate V5 LSTM ablation |
| Other `rl_autoschedular/rl_autoschedular_*` directories | Historical agents and paper/ablation implementations |
| `scripts/train/train.py`, `scripts/eval/eval.py` | General training/evaluation entry points, selected through configuration |
| `utils/implementation.py` | Implementation selection/imports and legacy artifact-path helpers |
| Root `utils/` | Utilities used by shared scripts |
| Each agent's `utils/` | That package's own config, logger, dispatch and binding helpers |
| `data_utils/` | Model conversion, extraction, synthetic generation and postprocessing |
| `tools/{ast_dumper,pre_vec,vectorizer}/` | Tracked C++ helper source and CMake files; local builds are ignored |
| `dashboard/`, `scripts/plots/` | Result visualization and report generation |

V5's key files are `model.py` (`HiearchyModel`, spelling in code), `ppo.py`,
`env.py`, `state.py`, `observation.py`, `trajectory.py`, `benchmarks.py`,
`actions/`, `transforms.py`, `execution.py`, `distributed.py` and `full_model.py`.
The repository suffix “V2” does not select the older `rl_autoschedular_v2` agent.

- Keep agent versions standalone: **do not introduce cross-version imports**.
- Root utilities and package-local utilities are distinct implementations.
  Inspect the actual import before changing configuration, logging or parallelism.
- Config singletons load `CONFIG_FILE_PATH` on first construction. Some imports
  construct them indirectly, so load the environment/config before agent imports.
- `utils/implementation.py` resolves an `AUTOSCHEDULER_IMPL` environment override
  before configured implementation values. Shell wrappers can set that override.
- Do not assume empty `json_file`/`eval_json_file` fields are automatically derived:
  V5's Config reads fields as supplied, and `Benchmarks` opens the selected path.
  Current configs explicitly supply baseline JSONs; legacy path helpers are separate.
- V5 benchmarks execute on CPU, but its package `device` selects CUDA when
  available for PyTorch. Benchmark CPU placement and policy device are separate.
- At the end of each coding iteration, make sure to report which files were created/modified and what they are used for
- Make sure to always keep the repository clean, consistent and delete any code files generated for achieveing an intermediary task

## Training and evaluation

```bash
# Always pass an existing config; wrapper no-argument defaults reference legacy paths.
sbatch scripts/train/train.sh config/v5/v5_single_node.json
sbatch scripts/train/train.sh config/v5/v5_single_node.json --resume results/path/to/agent
sbatch scripts/eval/eval.sh config/v5/v5_single_node.json --checkpoint 500
```

Submit from the repository root: wrappers use `SLURM_SUBMIT_DIR`, and Slurm log
paths are relative `logs/`. Inspect resources before submission. Current training
wrapper defaults are 8 CPUs/8G; evaluation defaults are 64 CPUs/16G, both on the
`compute` partition with the `bergamo` constraint. Override for the workload and
allocation rather than assuming these defaults fit every compiler/model.

- Register training/evaluation runs in root `experiments.json` before launch.
  Inspect existing entries for the schema.
- Ensure configured datasets, baseline timing JSONs and checkpoint architecture
  match. `config/v5/v5_mlir_rl_v1_paper.json` sets `dask_node_count=16`; it is not
  a lightweight single-node default. Use an appropriate single-node/smoke config.
- Evaluation uses `results_dir/models/` unless `EVAL_DIR` overrides it;
  `--checkpoint` restricts the iteration. Read the Python entry point for selection.
- Resume uses an explicit experiment directory. `FORCE_NEW=1` bypasses fresh-run
  protection and can overwrite outputs; use it only for an intentional fresh run.
- File loggers use a flat configured `results_dir`, with `models/`, `logs/` and
  metadata such as `tags` (a file). Evaluation/reporting add `eval/` and `csvs/`.
  Historical docs may still show `run_N/` or other older layouts.

## Parallelism, execution and failures

- Root `utils/dask_manager.py` has `ENABLED=False`. V5's package-local manager is
  conditional: `DASK_NODES` overrides config `dask_node_count`, and
  `DASK_TRAINING_ONLY=1` disables it. The general training entry point selects
  distributed trajectory collection when that package manager is enabled.
- Without Dask, V5's dispatch uses a `ThreadPoolExecutor` with
  `SLURM_CPUS_PER_TASK` workers (default 1). Match resources to the chosen mode;
  a distributed driver allocation and a single-node rollout allocation differ.
- Binding isolation is also package-specific: V5's module-level `ENABLED`
  defaults to false and is controlled by `ENABLE_BINDINGS_PROCESS`; root
  `utils/bindings_process.py` currently defaults to true. There is no universal
  `BindingsProcess.ENABLED` class setting. Do not enable V5 fork-based binding
  calls casually; native MLIR state and multiprocessing can interact badly.
- In V5 `env.py`, transformation failure receives `-5`, execution failure `-20`,
  and successful terminal reward is `log10(old_time/new_time)`. Failed execution
  can produce speedup `1.0` in this environment. Other evaluation/reporting paths
  can represent failures differently: inspect status/error fields and never
  interpret a fallback number as evidence of a valid measured speedup.
- Shaped-reward/entropy-collapse guidance belongs to the selected historical
  agent/config; do not apply one universal reward formula to all packages.

## Datasets and input semantics

Dataset roots are `data/ops_and_blocks/`, `data/mlir_rl_v1_paper/` and
`data/full_models/`. See `data/README.md` for provenance and structure. Counts
and contents can change; inspect inventories/configs rather than assuming old
counts or split-directory layouts.

Data flow: model → MLIR → extracted operations/blocks → baseline timing →
train/eval splits. Entry points include `data_utils/convert_model.py`,
`data_utils/extract_from_model.py`, `data_utils/cli.py`,
`data_utils/extract/extract_blocks.py`, `scripts/baseline/get_base.py` and
`scripts/data/split_json.py`.

Agents expect tagged linalg operations. The standard execution ABI uses `@main`
returning `(tensor output(s), i64 timing delta)` with a `@nanoTime()` wrapper.
V5's `full_model.py` adapts eligible raw tensor entries in memory. Its historical
elided-resource materialization substitutes values; that does not establish
numerical equivalence. Correctness checks must retain actual constants and
record unsupported inputs instead of treating substituted weights as real data.

## Changing policies and learning algorithms

Start by identifying the target agent package, its configuration and the desired
behavioral change. Trace the training path through the actual imports before
editing. Preserve other agent versions unless the request explicitly covers them.

| Change | Inspect together |
| --- | --- |
| Encoder, policy or value architecture | `model.py`, `observation.py`, config fields and checkpoint loading |
| Observation/state representation | `state.py`, `observation.py`, feature extraction and model input dimensions |
| Action choices or parameterization | `actions/`, action masks, policy heads, `env.py` and `transforms.py` |
| Reward or objective | `env.py`, `trajectory.py`, `ppo.py` and metric definitions |
| Rollout collection or learning paradigm | `ppo.py`, `trajectory.py`, `distributed.py` and training entry points |
| Compiler transformations | Action application, `transforms.py`, `execution.py` and program correctness |

### Preserve learning and interface contracts

- Keep tensor shapes, dtypes, devices, batch dimensions and action indices
  consistent across observation construction, sampling, storage and updates.
- Apply the same action legality rules during sampling and loss evaluation.
  Check masks and parameter bounds when changing action heads or available actions.
- Distinguish true episode termination from rollout truncation when computing
  returns and bootstrapped values. Preserve operation-to-operation transitions
  within a benchmark; they are not automatically episode boundaries.
- When retaining PPO, keep behavior-policy log probabilities, importance ratios,
  clipping, entropy, advantage estimation and value targets consistent. Avoid
  retaining autograd graphs in stored rollout data or using stale policy data
  without an explicit algorithmic reason.
- When introducing another learning paradigm, define its data requirements,
  objective, update schedule and evaluation behavior explicitly. Update the
  collector, trajectory storage, optimizer and configuration together instead
  of assuming the existing PPO assumptions still apply.
- Keep training exploration and evaluation action selection explicit. Evaluate
  with gradients disabled and the intended model mode; deterministic evaluation
  should not inherit training dropout or exploration accidentally.
- Preserve failure handling through reward, rollout storage and reporting.
  A compiler error or timeout must not silently become a successful transition.
- For distributed collection, check policy-weight synchronization, worker seeds,
  returned tensor devices and aggregation semantics. A change in worker count
  should not silently redefine loss scaling or the effective batch size.

### Configuration and compatibility

- Put tunable architecture/learning settings in the selected package's config
  and relevant JSON profiles. Validate values and provide deliberate defaults.
- Document changes to observation dimensions, action spaces and model parameter
  names that make existing checkpoints incompatible. Keep strict loading unless
  implementing an explicit, checked migration; do not hide incompatible weights.
- Resume semantics include optimizer state and iteration counters as well as
  model weights. State clearly when a new algorithm requires a fresh run.
- Seed relevant random generators for reproducible comparisons. Preserve the
  dataset split and baseline definition when assessing a learning change.
- Keep compiler correctness separate from learning performance: transformed code
  must compute the intended outputs before its timing is used as a valid reward.

## Editing and verification

Keep changes small and tied to the request. Prefer existing helpers and standard
library primitives; avoid new dependencies or abstractions without a concrete need.
Report what changed, what was verified and any remaining limitation concisely.

- Python edits: `python -m py_compile <changed_files>`.
- Shell edits: `bash -n <changed_scripts>`.
- Distributed/helper changes: inspect `tests/test_v5_parallel.py` and run relevant
  `unittest` checks (`python -m unittest discover -s tests -p 'test_v5_parallel.py' -v`).
  Environment-dependent tests can skip; report skips/failures accurately.
- Policy/learning changes: use a small rollout and update to check valid actions,
  finite losses/gradients, expected tensor shapes and parameter updates. Check
  save/load compatibility when architecture or optimizer state changes.
- Transformation changes: check output equivalence and compilation on a small
  relevant workload. Use suitable compute resources for native compilation.
- Run focused verification first. Launch long training only when required for
  the requested task; a smoke check does not establish policy improvement.
- Documentation edits: check paths, commands and `git diff --check`; expensive
  compiler/profiling runs are unnecessary solely to validate prose.
- Do not claim a test/build/benchmark passed without checking its actual output.

Local guidance currently available under `.agents/skills/` covers
`systematic-debugging`, `test-driven-development` and
`verification_before_completion_skill.md`. Inspect applicable instructions when
using them. Do not assume older `/graphify`, `/ponytail`, feature-pipeline plugins,
RTK binaries or skill folders are installed. Use available tools; bound search
output and exclude LLVM/build/result trees when searching project source.

## Documentation

- **User preference:** Always save geometric mean results in a `.md` file containing only the speedup in x and any details necessary in a readable format

- [Training and evaluation](docs/pipeline/TRAINING_AND_EVALUATION.md)
- [Training manual](docs/pipeline/TRAINING_MANUAL.md)
- [Agent versions](docs/design/VERSIONS.md)
- [Configuration design](docs/design/CONFIG.md)
- [HPC hardware](docs/hpc/HPC_HARDWARE.md)
- [Dataset guide](data/README.md)

Treat historical READMEs and `docs/design/{done,todo}/` as context; confirm current
implementation in code. In particular, distributed V5 code exists even though
its design document remains under `todo/`.
