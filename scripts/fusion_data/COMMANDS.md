# From the current state to training every ablation row (A, A′, B, C, D, D+)

## Short path (state of 2026-11-24 morning): one command
Already done overnight: tests, configs download, `data/full_models` link, `.env` fix, torch 2.5 in `mlir-export`,
`experiments.json` entries, commit on branch `fusion-v6`. So, from the repo root, in a **fresh** shell
(do not `source scripts/analysis/gap1/env.sh` first):
```bash
cd /scratch/mh8826/MLIR-RL
git push -u origin fusion-v6                       # the push needs your GitHub login
bash scripts/fusion_data/run_pipeline.sh           # submits every job of every row, chained with dependencies
bash scripts/fusion_data/status.sh                 # progress, any time
```
`run_pipeline.sh` = steps 3–6 below, automated. Use the step-by-step sections only to redo one part.

---

All commands run from the repo root `/scratch/mh8826/MLIR-RL`. Lines marked **login** are light
(seconds, or network-only). Everything heavy is an `sbatch` job on `--partition=compute --constraint=bergamo`,
the node type that `train.sh`/`eval.sh` already use (AMD EPYC 9754).

## 0. Checks and one-time setup (login)
```bash
cd /scratch/mh8826/MLIR-RL
source scripts/analysis/gap1/env.sh
# pytest is not in MLIR-ENV: install it to a private folder (the conda env stays unchanged)
python -m pip install --quiet --target $HOME/.local/pytest-lib pytest
for f in $(find rl_autoschedular/rl_autoschedular_v6 scripts/fusion_data -name "*.py" -not -path "*__pycache__*"); do python -m py_compile "$f" || echo "FAIL $f"; done
PYTHONPATH=$HOME/.local/pytest-lib:$PYTHONPATH python -m pytest rl_autoschedular/rl_autoschedular_v6/fusion/tests -q
python scripts/fusion_data/check_control.py                     # control file valid, prints the 37 enabled models
ln -s /scratch/mh8826/data/full_models data/full_models          # eval configs use data/full_models
mkdir -p logs
```

## 1. Export environment (after you approve option B; see CHANGES.md Part 2)
```bash
# our LLVM is 19.1.7 (release/19.x): torch-mlir 43506726 (2024-08-07) + torch 2.5.0, see CHANGES.md
export TORCH_MLIR_COMMIT=43506726853b35ae9c253aa1d1c61b76ad9b4c13
bash scripts/fusion_data/setup_export_env.sh create-env          # login (network): conda env mlir-export
sbatch --export=ALL scripts/fusion_data/sbatch/build_torch_mlir.sbatch
bash scripts/fusion_data/setup_export_env.sh check               # login, after the build job
```

## 2. Model configs (login, network, a few KB each)
```bash
(cd /scratch/mh8826/model_survey && $HOME/.conda/envs/mlir-export/bin/python download_models.py \
    /scratch/mh8826/MLIR-RL/data/fusion_units/models.json --cache hf_cache)
# fixes needed if it reports a missing repo (e.g. resnet26): edit data/fusion_units/models.json, re-run check_control.py
```

## 3. Compatibility test: resnet18, distilgpt2, deit_tiny (go/no-go for the export env)
```bash
sbatch scripts/fusion_data/sbatch/compat_test.sbatch
# read logs/fd_compat_<id>.out and data/fusion_units/compat/validation.json: all 3 ok, tm_tensor lines = 0
```

## 4. Data pipeline (chained jobs)
```bash
J1=$(sbatch --parsable scripts/fusion_data/sbatch/export.sbatch)
J2=$(sbatch --parsable --dependency=afterok:$J1 scripts/fusion_data/sbatch/validate.sbatch)
J3=$(sbatch --parsable --dependency=afterok:$J2 scripts/fusion_data/sbatch/units.sbatch)
sbatch --dependency=afterok:$J2 scripts/fusion_data/sbatch/profile.sbatch      # report only, not blocking
J5=$(sbatch --parsable --dependency=afterok:$J3 scripts/fusion_data/sbatch/baselines_units.sbatch)
sbatch scripts/fusion_data/sbatch/baselines_eval.sbatch                         # independent; long (full models)
```
After J3 (login, seconds):
```bash
python scripts/fusion_data/split.py split                       # by model, stratified by family, seed 0 (written once)
```
After J5 (login, seconds):
```bash
python scripts/fusion_data/split.py bench-json --times results/fusion_units_results/baselines/mlir/all_units.json
# -> results/fusion_units_results/baselines/mlir/base_train.json and base_val.json
```
Check before training: `data/fusion_units/profile/report/report.md` (section 4b) and
`data/fusion_units/units/units_manifest.json` (skipped units, missing op names).

## 5. Register the runs (experiments.json, as AGENTS.md requires)
One entry per run, e.g.
`{"name": "fusion_D", "config": "config/fusion/D.json", "results_dir": "/scratch/mh8826/fusion_runs/fusion_D_agent", "mode": "train", "seed": 42, "state": "pending", "description": "fusion layer row D: units + prefuse + producer_select"}`.
For more seeds: copy the config, change `seed` and `results_dir` (and the eval twin's `results_dir`).

## CPU usage (applies to every job below)
Every job that executes MLIR code uses one explicit split: **8 programs at a time × 8 OpenMP threads = 64 cores**
(`scripts/fusion_data/sbatch/_threads.sh`).
- The `scripts/fusion_data/sbatch/*` jobs set it themselves.
- Training and evaluation must be submitted through `scripts/fusion_data/submit.sh`, which passes the split with
  `--export` (overriding an `OMP_NUM_THREADS=1` your shell may carry from `scripts/analysis/gap1/env.sh`) and checks
  that it matches `--cpus-per-task`.
- To verify after a job: `seff <jobid>` (CPU efficiency well above 1/64), and the first line of the sbatch logs prints
  `exec_workers=8 omp_threads=8`.

## 6. Training, one job per row (all from scratch; never --resume from a v5 run)
The fusion configs are single-node, so give the job the single-node size (see train.sh's header):
```bash
bash scripts/fusion_data/submit.sh --cpus-per-task=64 --mem=16G scripts/train/train.sh config/fusion/A.json        # A : blocks, layer off
bash scripts/fusion_data/submit.sh --cpus-per-task=64 --mem=16G scripts/train/train.sh config/fusion/A_prime.json  # A′: units, layer off
bash scripts/fusion_data/submit.sh --cpus-per-task=64 --mem=16G scripts/train/train.sh config/fusion/C.json        # C : units + prefuse
bash scripts/fusion_data/submit.sh --cpus-per-task=64 --mem=16G scripts/train/train.sh config/fusion/D.json        # D : + producer_select
bash scripts/fusion_data/submit.sh --cpus-per-task=64 --mem=16G scripts/train/train.sh config/fusion/D_plus.json   # D+: + tile guard
sbatch scripts/fusion_data/sbatch/config_b.sbatch                                                                  # B : no training (layer alone)
```
**Row A needs its own baselines first** (none exist on this machine for `data/ops_and_blocks`):
```bash
sbatch scripts/fusion_data/sbatch/baselines_blocks.sbatch          # 8,093 files, resumable (re-submit to continue)
# after it finishes (login):
python scripts/data/split_json.py --input results/ops_and_blocks_results/baselines/mlir/base.json
# -> base_train.json / base_eval.json, the paths config/fusion/A.json reads; then submit A's training
```
It does not depend on the export env or the unit pipeline, so it can run right away, in parallel with everything else.
Known caveat: all 6,693 blocks in `ops_and_blocks` come from the 18 eval models, so A has seen eval-model structures.

**Checkpoints** are written outside the git repo, under `/scratch/mh8826/fusion_runs/fusion_<row>_agent/models/`:
`model_<step>.pt` every 50 iterations (model + optimizer + step; `scripts/train/train.py:206`) plus a final one
(`train.py:224`). Logs, exec cache and `train_results.json` are in the same folder. To continue a stopped run:
`bash scripts/fusion_data/submit.sh --cpus-per-task=64 --mem=16G scripts/train/train.sh config/fusion/D.json --resume /scratch/mh8826/fusion_runs/fusion_D_agent`.

## 7. Evaluation (after training; N = a saved checkpoint, e.g. 500)
Full models (`eval_fullmodel.json`, written by `baselines_eval.sbatch`):
```bash
bash scripts/fusion_data/submit.sh --cpus-per-task=64 scripts/eval/eval_fullmodel.sh --checkpoints-dir /scratch/mh8826/fusion_runs/fusion_A_agent/models      --checkpoint N --jobs 4 config/fusion/A_eval_fullmodel.json
bash scripts/fusion_data/submit.sh --cpus-per-task=64 scripts/eval/eval_fullmodel.sh --checkpoints-dir /scratch/mh8826/fusion_runs/fusion_A_prime_agent/models --checkpoint N --jobs 4 config/fusion/A_prime_eval_fullmodel.json
bash scripts/fusion_data/submit.sh --cpus-per-task=64 scripts/eval/eval_fullmodel.sh --checkpoints-dir /scratch/mh8826/fusion_runs/fusion_C_agent/models       --checkpoint N --jobs 4 config/fusion/C_eval_fullmodel.json
bash scripts/fusion_data/submit.sh --cpus-per-task=64 scripts/eval/eval_fullmodel.sh --checkpoints-dir /scratch/mh8826/fusion_runs/fusion_D_agent/models       --checkpoint N --jobs 4 config/fusion/D_eval_fullmodel.json
bash scripts/fusion_data/submit.sh --cpus-per-task=64 scripts/eval/eval_fullmodel.sh --checkpoints-dir /scratch/mh8826/fusion_runs/fusion_D_plus_agent/models  --checkpoint N --jobs 4 config/fusion/D_plus_eval_fullmodel.json
```
(Each full model is one program: `--jobs 4` runs 4 models × 8 threads = 32 of the 64 cores.)
Held-out unit validation (`base_val.json`), optional:
```bash
bash scripts/fusion_data/submit.sh --cpus-per-task=64 --mem=16G scripts/eval/eval.sh config/fusion/D.json --checkpoint N   # same for A_prime, C, D_plus
```

## 8. Row A_blocks7: producer-keeping 7-op blocks from the new models (added 2026-11-30)
Blocks grown backward from each seed consumer, keeping every producer that fits, exactly 7 Linalg ops each
(`fusion/blocks.py`). Built from the training models of `data/fusion_units/models.json` (leakage guard on).
Not submitted yet. resnet18 is already built (login node, 2026-11-30); the job skips it because it is in the manifest.
```bash
J1=$(sbatch --parsable scripts/fusion_data/sbatch/blocks.sbatch)                                   # ~15 s per model
J2=$(sbatch --parsable --dependency=afterok:$J1 scripts/fusion_data/sbatch/baselines_blocks7.sbatch)
```
After J1 (login, seconds): check `data/fusion_blocks7/build_errors.json` and the TOTAL line in `logs/fd_blocks7_<J1>.out`, then
```bash
python scripts/fusion_data/build_blocks.py split            # units split restricted to the blocks models (same val models)
```
After J2 (login, seconds):
```bash
python scripts/fusion_data/build_blocks.py bench-json --times results/fusion_blocks7_results/baselines/mlir/all_blocks.json
# -> results/fusion_blocks7_results/baselines/mlir/base_train.json and base_val.json
```
Training and full-model evaluation:
```bash
bash scripts/fusion_data/submit.sh --cpus-per-task=64 --mem=16G scripts/train/train.sh config/fusion/A_blocks7.json
bash scripts/fusion_data/submit.sh --cpus-per-task=64 scripts/eval/eval_fullmodel.sh --checkpoints-dir /scratch/mh8826/fusion_runs/fusion_A_blocks7_agent/models --checkpoint N --jobs 4 config/fusion/A_blocks7_eval_fullmodel.json
```

## 9. Rows blocks7 A, B, C: three agents on the 7-op blocks, 1,200 iterations each (added 2026-11-30)
Supersedes the single-row commands of §8 (A_blocks7 stays as it was; use these rows).
| row | config | prefuse | producer_select | multi_producer_tf |
|---|---|---|---|---|
| A: v5 agent on the new blocks | `config/fusion/blocks7_A.json` | off | off | off |
| B: fusion, producers[-1] | `config/fusion/blocks7_B.json` | on | off | off |
| C: fusion, all producers | `config/fusion/blocks7_C.json` | on | off | on |

All three: data `data/fusion_blocks7/blocks`, baselines `results/fusion_blocks7_results/baselines/mlir/base_{train,val}.json`,
uniform sampling, seed 42, `nb_iterations` 1200, results `/scratch/mh8826/fusion_runs/blocks7_<row>`;
jobs on compute + bergamo, 64 cores (8 programs x 8 OpenMP threads via submit.sh), 32G, 3 days.

Two commands, in order (login node, repo root). The second can be run right after the first: the trainings wait
for the data chain (afterok).
```bash
cd /scratch/mh8826/MLIR-RL
bash scripts/fusion_data/run_blocks7.sh     # build (all models) -> baselines -> split + bench-json
bash scripts/fusion_data/train_blocks7.sh   # 3 trainings, afterok on bench-json; prints the job ids
```
Progress:
```bash
squeue -u $USER                                   # pending / running jobs
bash scripts/fusion_data/status_blocks7.sh        # jobs, data, baselines, iterations, TF outcomes per row
tail -f logs/train_<jobid>.out                    # one training's log
python3 scripts/fusion_data/plot_training.py --set blocks7   # -> /scratch/mh8826/fusion_runs/plots_blocks7/training_curves.png
python3 scripts/fusion_data/tf_stats.py --last 50 /scratch/mh8826/fusion_runs/blocks7_{A,B,C}   # TF outcomes, last 50 it.
```
Job ids: `/scratch/mh8826/fusion_runs/blocks7_jobs.txt`. A failed data job leaves the rest pending with reason
`DependencyNeverSatisfied`: fix it, `scancel` the pending ones, re-run the two scripts (build and baselines resume).
Checkpoints: `/scratch/mh8826/fusion_runs/blocks7_<row>/models/model_<step>.pt` every 50 iterations.
Full-model evaluation afterwards (N = a checkpoint, e.g. 1200):
```bash
for row in A B C; do
  bash scripts/fusion_data/submit.sh --cpus-per-task=64 scripts/eval/eval_fullmodel.sh --checkpoints-dir /scratch/mh8826/fusion_runs/blocks7_$row/models --checkpoint N --jobs 4 config/fusion/blocks7_${row}_eval_fullmodel.json
done
```
Smoke check of multi-producer TF (login, no job; ~10 min for 100 blocks):
`CONFIG_FILE_PATH=config/fusion/blocks7_C.json python scripts/fusion_data/smoke_multi_tf.py --limit 100 --check 20 --out <json>`

## 10. Row blocks7 D: all producers WITHOUT prefuse (added 2026-12-01)
Question: are the differences of row C caused by the pre-fusion or by fusing all producers?
D is row C without prefuse, so the four rows form a 2 x 2 design (only these flags differ;
checked by `fusion/tests/test_blocks7_configs.py`):

| row | config | prefuse | multi_producer_tf (all producers) |
|---|---|---|---|
| A | `config/fusion/blocks7_A.json` | off | off |
| B | `config/fusion/blocks7_B.json` | on | off |
| C | `config/fusion/blocks7_C.json` | on | on |
| D | `config/fusion/blocks7_D.json` | off | on |

B vs A = effect of prefuse alone; D vs A = effect of all producers alone; C vs B and C vs D = the two together.
Same data, seed 42, 1,200 iterations and resources as A, B, C (compute + bergamo, 64 cores = 8 x 8 OpenMP, 32G, 3 days).
Results: `/scratch/mh8826/fusion_runs/blocks7_D`.

Submit (login node, repo root; the data chain is already done, so D starts as soon as Slurm schedules it):
```bash
cd /scratch/mh8826/MLIR-RL
bash scripts/fusion_data/train_blocks7.sh D      # prints the job id; refuses if blocks7_D already exists
```
Progress, curves and training time of all four rows:
```bash
squeue -u $USER
bash scripts/fusion_data/status_blocks7.sh                    # iterations, Slurm start/elapsed/end, TF outcomes (A-D)
source scripts/analysis/gap1/env.sh                           # matplotlib
python3 scripts/fusion_data/plot_blocks7_all.py               # -> /scratch/mh8826/fusion_runs/plots_blocks7/
#   blocks7_all_curves.png  (speedup, % faster, iterations vs hours)
#   blocks7_timing.md       (start, end, training time, min per 50 it., estimated end, per row)
#   blocks7_all_per_iteration.csv
```
Training time per row = Slurm job start -> time of `model_1200.pt` (the final checkpoint); while running, "so far".
Note: D starts about a day after A, B, C. Compare rows at the same iteration, not at the same date.
Full-model evaluation afterwards: as in §9 with `config/fusion/blocks7_D_eval_fullmodel.json`.

## 11. Full-model evaluation of blocks7 A, B, C: raw and pre-fused versions (added 2026-12-02)
Each agent is evaluated twice on the same 12 full models (`eval_fullmodel_no_llama.json`), from `model_1200.pt`:

| version | configs | what the agent schedules |
|---|---|---|
| raw | `config/fusion/blocks7_<row>_eval_raw.json` (prefuse off) | the full model as exported |
| prefused | `config/fusion/blocks7_<row>_eval_prefused.json` (prefuse on) | the full model after the green pre-fusion (done in MLIR, `fusion/prefuse.py`, at load time) |

C keeps `multi_producer_tf` on in both versions (it is how C's TF action works).
Speedup is always against the **raw** baseline (no fusion): pre-fusion gains are part of the prefused speedup.
Every evaluated program is also compared with the raw model on random inputs (output check,
`fusion/output_check.py`, run after timing; it never changes a time). Models whose weights are not in the file
(resnet50, efficientnet_b0, vgg16, convnext_tiny) are checked with zero weights: marked "(w)", weak check.

Submit (login node, repo root): 6 jobs (3 agents x 2 versions) + one summary job after them:
```bash
cd /scratch/mh8826/MLIR-RL
bash scripts/fusion_data/eval_blocks7.sh            # rows A B C; prints the job ids
# row D (finished 2026-12-02), added to the SAME folder as A-C so one comparison covers all four agents:
EVAL_OUT=/scratch/mh8826/fusion_runs/eval_blocks7/20261202_0233 bash scripts/fusion_data/eval_blocks7.sh D
```
Per job: compute + bergamo, 64 cores (8 models at once x 8 OpenMP threads), 256G, 2 days
(change with EVAL_CPUS / EVAL_MEM / EVAL_TIME, e.g. `EVAL_CPUS=32 EVAL_MEM=128G bash ...` to fit a busy queue).
Progress: `squeue -u $USER` (jobs `eval-b7-<row>_<version>`), logs `logs/fd_eval_full_<jobid>.out`.
Results: `/scratch/mh8826/fusion_runs/eval_blocks7/<timestamp>/`
- `comparison.md` / `.csv` / `.png`: speedup per model and agent version, geomeans, and the output-check table
  (right / WRONG / not checked, geomean of the right ones);
- `<row>_<version>.json`: exec times; `<row>_<version>_output_check/<model>.json`: check per model;
  `<row>_<version>_logs/`: one eval log per model.
To redo the summary by hand: `python3 scripts/fusion_data/plot_eval_compare.py /scratch/mh8826/fusion_runs/eval_blocks7/<timestamp>`.
Plot the evaluation at any time, also while the jobs run (login node, no job; reads finished models from the
running jobs' temp folders, shows the rest as "pending"):
```bash
source scripts/analysis/gap1/env.sh
python3 scripts/fusion_data/plot_eval_blocks7.py          # latest eval_blocks7/<timestamp>; or give the folder
# -> <folder>/results_blocks7.png (per-model heatmap + geomean raw vs pre-fused), results_blocks7.md, .csv
```
Reference checkpoint v5_model_1200 (the v5 agent not trained here), both versions, into the same folder:
```bash
EVAL_OUT=/scratch/mh8826/fusion_runs/eval_blocks7/20261202_0233 bash scripts/fusion_data/eval_blocks7.sh v5
```
Per-model bars (one panel per model, raw and pre-fused bars per agent, + a geomean panel; login node, no job):
```bash
source scripts/analysis/gap1/env.sh
python3 scripts/fusion_data/plot_eval_blocks7_bars.py     # -> <folder>/results_blocks7_per_model.png
```

## 12. Push the code, export the data (added 2026-12-02)
Code and docs are in git (branch `fusion-v6`, nothing big tracked). Push (from a shell with GitHub access):
```bash
cd /scratch/mh8826/MLIR-RL && git push origin fusion-v6
```
Everything big stays outside git; bundle it into one zip (login node, a few minutes; ~1.8 GB before compression):
```bash
bash scripts/fusion_data/pack_results.sh                  # -> /scratch/mh8826/fusion_export_<timestamp>/fusion_export_<timestamp>.zip
bash scripts/fusion_data/pack_results.sh --list-only      # just the file list + MANIFEST.txt, no zip
ALL_CHECKPOINTS=1 bash scripts/fusion_data/pack_results.sh   # + every checkpoint (+~25 GB)
FULL_MODELS=1 bash scripts/fusion_data/pack_results.sh       # + the 12 exported full models (+24 GB)
```
Then on your own machine: `scp mh8826@<cluster login host>:/scratch/mh8826/fusion_export_<timestamp>/fusion_export_<timestamp>.zip .`
Run it after the eval jobs finish, or the eval results in the zip are partial (the script warns).

## 13. Learned producer subset, Phase 0: candidates per consumer (added 2026-12-03, updated the same day)
Read-only statistics to choose K and whether init producers are offered (see `rl_autoschedular_v6/fusion/CHANGES.md`,
2026-12-03). Nothing is timed or transformed. It uses the same candidate builder as the agent
(`fusion/learned_subset.build_candidates`), so run the tests of §14 step 1 first.
Denominator: TF-eligible ops; groups all / train (blocks in `base_train.json`) / val / no_baseline / per model.
```bash
cd /scratch/mh8826/MLIR-RL
# quick trial on the login node (100 blocks, a few minutes), in a subshell so the login shell keeps no OMP=1
( source scripts/analysis/gap1/env.sh
  CONFIG_FILE_PATH=config/fusion/blocks7_C.json python scripts/fusion_data/candidate_stats.py --limit 100 \
      --out /scratch/mh8826/fusion_runs/candidate_stats/trial100.json )
# full run (4,498 blocks, prefused as rows B/C/E train on): one light job (2 cores, 16G, 4 h limit)
sbatch --mem=16G --time=04:00:00 --job-name=fd-candidate-stats --export=ALL,CONFIG_FILE_PATH=config/fusion/blocks7_C.json \
    scripts/fusion_data/sbatch/step.sbatch \
    python scripts/fusion_data/candidate_stats.py --out /scratch/mh8826/fusion_runs/candidate_stats/blocks7_prefused.json
# optional: raw blocks (rows A/D)
sbatch --mem=16G --time=04:00:00 --job-name=fd-candidate-stats-raw --export=ALL,CONFIG_FILE_PATH=config/fusion/blocks7_C.json \
    scripts/fusion_data/sbatch/step.sbatch \
    python scripts/fusion_data/candidate_stats.py --no-prefuse --out /scratch/mh8826/fusion_runs/candidate_stats/blocks7_raw.json
```
Outputs: `<out>.json` (all groups), `<out>.md` (table + K coverage, also printed; log `logs/fd_step_<jobid>.out`),
`<out>_records.jsonl` (one line per op). The script refuses to overwrite `<out>`.
Send back `blocks7_prefused.md`.

## 14. Rows blocks7 E (learned producer subset) and E_rand (random subset) (added 2026-12-03)
Design: `rl_autoschedular_v6/fusion/LEARNED_SUBSET_DESIGN.md`. Both rows = row C without `multi_producer_tf`, plus
`learned_subset_tf` = `learned` (E) or `random` (E_rand); same data, seed 42, 1,200 iterations, prefuse on, resources
as A–D. Results: `/scratch/mh8826/fusion_runs/blocks7_E`, `/scratch/mh8826/fusion_runs/blocks7_E_rand`.
In order (repo root, login node):
```bash
cd /scratch/mh8826/MLIR-RL
# 1. compile + tests (subshell: env.sh exports OMP_NUM_THREADS=1, which must not leak into the submitting shell)
( source scripts/analysis/gap1/env.sh
  for f in $(find rl_autoschedular/rl_autoschedular_v6 scripts/fusion_data -name "*.py" -not -path "*__pycache__*"); do python -m py_compile "$f" || echo "FAIL $f"; done
  PYTHONPATH=$HOME/.local/pytest-lib:$PYTHONPATH python -m pytest rl_autoschedular/rl_autoschedular_v6/fusion/tests -q )
#    the new / extended tests: fusion/tests/test_learned_subset.py, fusion/tests/test_regression_v5.py (switch off = v5)

# 2. candidate statistics: §13 (trial, then the full job). Send back blocks7_prefused.md.

# 3. set K / init from the results: edit "learned_subset_params" (max_candidates, include_init_candidates; also
#    linked_rule / empty_subset if decided) in ALL SIX files, identically:
#      config/fusion/blocks7_E.json, blocks7_E_eval_raw.json, blocks7_E_eval_prefused.json,
#      config/fusion/blocks7_E_rand.json, blocks7_E_rand_eval_raw.json, blocks7_E_rand_eval_prefused.json
#    (test_row_e_configs checks that the six files agree); optionally also the defaults in
#    fusion/learned_subset.py (SubsetParams); re-run step 1.

# 4. training (each refuses if its results dir exists; afterok / no dependency as for A-D)
bash scripts/fusion_data/train_blocks7.sh E E_rand
squeue -u $USER
python3 scripts/fusion_data/tf_stats.py --last 50 /scratch/mh8826/fusion_runs/blocks7_{C,E,E_rand}   # TF outcomes
tail -n 1 /scratch/mh8826/fusion_runs/blocks7_E/logs/train/tf_actions        # subset_* keys: chosen classes, failure rate per class

# 5. evaluation, added to the existing blocks7 eval folder (can be submitted while training still runs: the evals
#    then wait for the training jobs with afterok, added 2026-12-05):
EVAL_OUT=/scratch/mh8826/fusion_runs/eval_blocks7/20261202_0233 bash scripts/fusion_data/eval_blocks7.sh E E_rand
```
Interim evaluation while E / E_rand are still training (added 2026-12-04): any saved checkpoint, own new folder
(do NOT use EVAL_OUT=.../20261202_0233 here, or the final model_1200 eval can no longer be added there):
```bash
STEP=850 bash scripts/fusion_data/eval_blocks7.sh E E_rand
( source scripts/analysis/gap1/env.sh
  python3 scripts/fusion_data/plot_blocks7_all.py                 # training curves A-D + E, E_rand so far
  python3 scripts/fusion_data/plot_eval_blocks7.py  /scratch/mh8826/fusion_runs/eval_blocks7/<new timestamp>
  python3 scripts/fusion_data/plot_eval_blocks7_bars.py /scratch/mh8826/fusion_runs/eval_blocks7/<new timestamp> )
```
E_rand in evaluation: the tiles are greedy (as every row) but the subset bits stay random (p = 0.5 per candidate),
so its full-model numbers vary with the seed.
