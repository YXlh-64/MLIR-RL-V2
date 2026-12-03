# scripts/fusion_data — index

Scripts of the fusion-layer experiments on `rl_autoschedular_v6` (branch `fusion-v6`).
Exact commands, in order: [COMMANDS.md](COMMANDS.md). History, decisions and results:
[`rl_autoschedular_v6/fusion/CHANGES.md`](../../rl_autoschedular/rl_autoschedular_v6/fusion/CHANGES.md).
Other docs: [`fusion/README.md`](../../rl_autoschedular/rl_autoschedular_v6/fusion/README.md) (the fusion layer),
[`fusion/BLOCKS7_DATA.md`](../../rl_autoschedular/rl_autoschedular_v6/fusion/BLOCKS7_DATA.md) (how the blocks7 data is made),
[`fusion/COST_MODEL_DATA.md`](../../rl_autoschedular/rl_autoschedular_v6/fusion/COST_MODEL_DATA.md) (cost-model data: inventory and plan).

Everything big (data, baselines, runs, checkpoints) lives outside git: `data/`, `results/` (git-ignored) and
`/scratch/mh8826/fusion_runs/`. `pack_results.sh` bundles it into one zip to copy elsewhere.

## Rows blocks7 A, B, C, D (current experiment)
| script | what it does |
|---|---|
| `build_blocks.py` | builds the 7-op blocks (`fusion/blocks.py`) + manifest, split, baseline JSONs |
| `run_blocks7.sh` | one Slurm chain: build → baselines → split + bench-json |
| `train_blocks7.sh [rows]` | submits the trainings (64 cores, 8 x 8, 32G, 3 days) |
| `status_blocks7.sh` | jobs, data, iterations, training time, TF outcomes (read-only) |
| `plot_blocks7_all.py` | training curves of A–D + training time (iterations vs hours, total per row) |
| `plot_blocks7.py` | older A–C curves (kept) |
| `tf_stats.py` | tiled-fusion outcomes per row from `logs/train/tf_actions` |
| `smoke_multi_tf.py` | offline check of multi-producer TF on real blocks |
| `candidate_stats.py` | candidate producers per TF-eligible op (choice of K for rows E / E_rand; COMMANDS.md §13) |
| `eval_blocks7.sh [rows\|v5]` | full-model eval, raw + pre-fused versions, output check (`EVAL_OUT=` to extend a folder) |
| `plot_eval_blocks7.py` | eval heatmap + geomean raw vs pre-fused (works while jobs run) |
| `plot_eval_blocks7_bars.py` | eval bars, one panel per model |
| `pack_results.sh` | zip of data, results, runs (logs + final checkpoints), evals, plots, for another machine |

## Units rows A, A′, B, C, D, D+ (earlier experiment)
| script | what it does |
|---|---|
| `export.py`, `setup_export_env.sh`, `validate.py`, `check_control.py`, `control.py` | export the training models with torch-mlir, validate them; control file `data/fusion_units/models.json` |
| `build_units.py`, `split.py`, `linalg_profile.py` | closed units (`fusion/units.py`), split by model, profile report |
| `run_pipeline.sh`, `status.sh` | one Slurm chain for the whole units pipeline; progress |
| `eval_compare.sh`, `plot_eval_compare.py` | full-model eval of the latest checkpoints + comparison (also used as the blocks7 summary job) |
| `plot_training.py` | training curves (`--set blocks7` for A–D) |
| `eval_set_tools.py` | the evaluation set (`config/fusion/eval_set.json`) and its eval JSON |

## Job helpers
| file | what it does |
|---|---|
| `submit.sh` | submits training / eval with the explicit CPU split (EXEC_WORKERS x OMP_NUM_THREADS = cores) |
| `sbatch/_env.sh`, `sbatch/_threads.sh` | environment and CPU split sourced by every job |
| `sbatch/*.sbatch` | one job per pipeline step (export, validate, units, blocks, baselines, eval, step) |
