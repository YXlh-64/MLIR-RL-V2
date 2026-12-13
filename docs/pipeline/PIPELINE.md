# MLIR-RL Pipeline Overview
> Current default: [V6 training, evaluation and inference](V6_TRAINING.md).
> Earlier version diagrams and one-shot examples below are retained as historical context.

---

## Pipeline Summary

```
┌─────────────────────────────────────────────────────────────┐
│  Baselines (once per dataset, shared)                       │
│                                                             │
│  get_base.py        → exec_times/base.json    (MLIR raw)    │
│  get_pytorch_times  → exec_times/pytorch.json (PyTorch)     │
│  split_json.py      → exec_times/base_train.json            │
│                     → exec_times/base_eval.json             │
└─────────────────┬───────────────────────────────────────────┘
                  │
    ┌─────────────┼─────────────┬─────────────┬─────────────┐
    ▼             ▼             ▼             ▼             ▼
┌────────┐  ┌────────┐  ┌────────┐  ┌────────┐  ┌────────┐  ┌────────┐
│baseline│  │  v1    │  │  v2    │  │  v3    │  │  v4    │  │  v4.5  │
│ LSTM   │  │ +HW obs│  │+shaped │  │+transf.│  │+Pad/Pk │  │+Robust │
│6 action│  │ 6 act  │  │ reward │  │ encoder│  │ 9 act  │  │ Isolation
└───┬────┘  └───┬────┘  └───┬────┘  └───┬────┘  └───┬────┘  └───┬────┘
    │  train    │  train    │  train    │  train    │  train    │  train
    │  eval     │  eval     │  eval     │  eval     │  eval     │  eval
    └─────┬─────┴─────┬─────┴─────┬─────┴─────┬─────┴─────┬─────┘
          │           │           │           │           │
          ▼           ▼           ▼           ▼           ▼
        ┌──────────────────────────────────────────────────┐
        │  Historical comparison dashboard (retired)       │
        │  Current V6 monitoring: TensorBoard               │
        └──────────────────────────────────────────────────┘
```

---

## Implementation Versions

| Package | Agent Dir | Key Feature | Actions | Reward | Encoder | Reliability |
|---|---|---|---|---|---|---|
| `rl_autoschedular_v0` | `old_agent` | Baseline | 6 | Sparse terminal | LSTM | In-process |
| `rl_autoschedular_v1` | `v1_agent` | Hardware-aware observation | 6 | Sparse terminal | LSTM + HW concat | In-process |
| `rl_autoschedular_v2` | `v2_agent` | Shaped intermediate reward | 6 | Dense shaped + sparse terminal | LSTM | In-process |
| `rl_autoschedular_v3` | `v3_agent` | Transformer loop-nest encoder | 6 | Sparse terminal | Transformer | In-process |
| `rl_autoschedular_v4` | `v4_agent` | Extended action space | 9 | Sparse terminal | LSTM | In-process |
| `rl_autoschedular_v4_5`| `v4_5_agent`| Robust Integration | 9 | Success-Contingent | Transformer | Isolated Process |

---

## Current global V6 workflow

The default configuration is [`config/v6/v6_training.json`](../../config/v6/v6_training.json).
It prepares single-operation benchmarks and multi-operation blocks, then trains
V6 from scratch for 1,200 iterations using 12 physical cores/OpenMP threads per
benchmark. Generated artifacts live under `results/v6_training/`, with flat
training outputs under `train/agent/`. Selected canonical profile fields are:

```json
{
  "implementation": "rl_autoschedular_v6",
  "nb_iterations": 1200,
  "execution_threads": 12,
  "results_dir": "results/v6_training/train/agent"
}
```

Run the shared stages manually: `scripts/data/prepare_v6.sh`,
`scripts/utils/check_execution.sh`, `scripts/baseline/measure_baselines.sh`,
`scripts/train/train.sh`, and `scripts/eval/eval.sh`. Each accepts no arguments
for this default profile. Review each stage before submitting the next.
The training driver requests one A100, 4 CPU cores and 32 GiB; its Dask pool
creates eight CPU-only Jubail jobs with 24 physical cores and 96 GiB each.
Baselines use a separate 96-core/256-GiB job. Each CPU worker admits at most two
disjoint 12-core benchmark slots subject to RAM limits. Evaluation uses the
shared checked V5/V6 runner and defaults to 12 cores and 256 GiB.

See [V6_TRAINING.md](V6_TRAINING.md) for activation, exact manual commands,
split provenance, resource/cache guards, reporting and existing-checkpoint
inference. The new defaults have been prepared without running scripts, tests,
checks or jobs; runtime validation remains pending. Earlier configurations,
checkpoints and study results are preserved for compatibility.

Each agent version remains standalone. Historical version-specific pipeline
details below do not replace the explicit configurations/manifests used by V6.

---

## Historical one-shot pipeline

These older command examples describe the previous multi-version orchestration.
Use the manually reviewed V6 stages above for the current default workflow:

```bash
bash scripts/pipeline.sh config/baseline.json
bash scripts/pipeline.sh config/baseline.json "rl_autoschedular_v0,rl_autoschedular_v1,rl_autoschedular_v3"
```

### Config Derivation

The first argument is the **base config** used for shared steps. For per-implementation steps, the script auto-derives `config/<version>.json` from each implementation name:

| Implementation | → Config |
|---|---|
| `rl_autoschedular_v0` | `config/baseline.json` |
| `rl_autoschedular_v1` | `config/v1.json` |
| `rl_autoschedular_v3` | `config/v3.json` |
| unknown / custom | fallback to base config |

This ensures each version gets its own hyperparameters (v3 gets transformer fields, v2 gets reward shaping, etc.).

### Failure Resilience

If any implementation's train or eval submission fails, the pipeline continues with remaining versions. Progress is tracked in:
- `pipeline_logs/pipeline_<timestamp>.log` — full stdout/stderr
- `pipeline_logs/pipeline_<timestamp>.status` — JSON status file (which steps passed/failed)

### Steps executed:

1. `baseline/get_base.sh` (Slurm) — shared MLIR baseline
2. `get_pytorch_times.py` (local) — PyTorch baselines
3. `split_json.py` (local) — stratified train/eval split
4. `train/train.sh` (Slurm) × N implementations (parallel, each with its own config)
5. `eval/eval.sh` (Slurm) × N (dependent on train)

---

## Manual Pipeline (per step)

### Benchmark generation

```
synthetic:  mlir_generators.py → build_benchmark.py → JSON dataset
from model: vision2mlir.py / transformers2mlir.py → _linalg.mlir
            → wrap_mlir.py → code_files/*.mlir
            → get_base.py  → exec_times/base.json
```

### RL training

```
config JSON + exec_times/base_train.json + benchmarks_folder_path/*.mlir
→ train.py → results/<experiment>/<impl>_agent/run_N/{models/, logs/, exec_data.json}
```

### Evaluation

```
config JSON + trained checkpoint (.pt)
→ eval.py → results/<experiment>/<impl>_agent/run_N/logs/eval/{speedup/, exec_time/}
```

### Understanding Train vs. Eval (`train.sh` vs `eval.sh`)

- **In-Training Evaluation (`train.sh`)**: The RL agent periodically pauses training to measure validation progress on an evaluation set. This step tells you if the model is actually learning, and it saves intermediate model checkpoints (e.g., `model_200.pt`) while updating `exec_data.json`.
- **Standalone Verification (`eval.sh`)**: Run *after* training is finished. It relies on the `.pt` checkpoints created by `train.sh` and evaluates each one rigorously against the full `base_eval.json` split (with RL randomness disabled). This populates the final statistics needed for the Dashboard to compare checkpoint-vs-baseline performance.

### Comparison

Comparison is done interactively via the **Dashboard** (see below). The Head-to-Head tab provides per-implementation speedup, win/loss/tie matrix, and Wilcoxon tests.

---

## Results Directory Layout

```
results/<experiment>/
├── exec_times/                         # SHARED across all implementations
│   ├── base.json                       #   All benchmarks, unoptimized MLIR
│   ├── base_train.json                 #   Train split
│   ├── base_eval.json                  #   Eval split
│   └── pytorch.json                    #   PyTorch eager/compile/jit
│
├── old_agent/                          # rl_autoschedular_v0 (baseline)
│   └── run_0/
│       ├── models/model_*.pt           # Checkpoints
│       ├── exec_data.json              # Schedule→exec_time cache
│       └── logs/
│           ├── train/                  # reward, entropy, final_speedup
│           ├── train_ppo/              # policy_loss, value_loss, clip_frac
│           ├── train_value/            # value model loss
│           └── eval/
│               ├── speedup/<bench>     # Per-benchmark speedup per eval step
│               ├── exec_time/<bench>   # Per-benchmark exec time per eval step
│               ├── average_speedup     # Mean speedup across eval benchmarks
│               ├── cumulative_reward   # Cumulative reward per eval batch
│               ├── reward, entropy     # Per-step eval metrics
│               └── final_speedup       # Final speedup per benchmark
│
├── v1_agent/                           # rl_autoschedular_v1
├── v2_agent/                           # rl_autoschedular_v2
├── v3_agent/                           # rl_autoschedular_v3
├── v4_agent/                           # rl_autoschedular_v4
```

---

## Config Files

| File | Implementation | Description |
|---|---|---|
| `config/baseline.json` | `rl_autoschedular` | PPO training config for baseline |
| `config/v1.json` | `rl_autoschedular_v1` | With hardware-aware observation |
| `config/v2.json` | `rl_autoschedular_v2` | With shaped reward |
| `config/v3.json` | `rl_autoschedular_v3` | With transformer encoder |
| `config/v4.json` | `rl_autoschedular_v4` | With extended action space |

Configs no longer need `json_file` or `eval_json_file` — train/eval split paths are auto-derived from `results_dir` + implementation. The `Benchmarks` class first checks for implementation-specific split files (backward compatibility), then falls back to the shared `base_train.json` / `base_eval.json`.

---

## Auto-Derived File Resolution

When `json_file` is not set in the config, the `Benchmarks` class resolves paths like this:

```
Training benchmarks:
  1. results/<exp>/exec_times/old_base_train.json  (if exists, backward compat)
  2. results/<exp>/exec_times/base_train.json       (shared fallback)

Eval benchmarks:
  1. results/<exp>/exec_times/old_base_eval.json
  2. results/<exp>/exec_times/base_eval.json
```

This lets all implementations share the same baseline and split files while preserving backward compatibility.

---

## Dashboard

Current V6 training uses the [live TensorBoard monitor](../../dashboard/README.md).
It reads existing logs for speedups, returns, failures, action probabilities,
entropy and PPO metrics without restarting or changing training. The older
Streamlit comparison dashboard has been removed.

After the one-time installation documented above, run from the repository root:

```bash
.venv/tensorboard/bin/python dashboard/live_training.py
```

Forward port **6006** in VS Code. Current and archived attempts remain separate;
rollout steps are training iterations, while PPO steps are minibatch records.

---

## Quick Commands Cheat-Sheet

```bash
# Environment
source ~/envs/mlir/bin/activate && set -a && source .env && set +a

# Shared baselines (once)
sbatch scripts/baseline/get_base.sh config/baseline.json
python scripts/get_pytorch_times.py --config config/baseline.json
python scripts/split_json.py --config config/baseline.json

# Train + eval per version (each with its own config)
sbatch scripts/train/train.sh config/baseline.json
sbatch scripts/train/train.sh config/v3.json rl_autoschedular_v3
sbatch scripts/eval/eval.sh config/baseline.json
sbatch scripts/eval/eval.sh config/v3.json rl_autoschedular_v3

# One-shot pipeline (all versions, with auto-derived configs)
bash scripts/pipeline.sh config/baseline.json
bash scripts/pipeline.sh config/baseline.json "rl_autoschedular,rl_autoschedular_v1,rl_autoschedular_v3"

# Monitor pipeline
cat pipeline_logs/pipeline_*.status | python3 -m json.tool

# Monitor current V6 training (from the repository root)
.venv/tensorboard/bin/python dashboard/live_training.py
```
