# Cost-model data: what we have, what is missing, how to build it

Status: **idea / tracking document** (opened 2026-12-02). Nothing below has been built yet.
Goal: a dataset for a cost model that predicts the execution time of a scheduled program
(features of the ops + the transformations applied + fusion context → time), built first from
measurements we already have, then extended with new measurements where needed.

---

## 1. What we already have

### 1.1 Training measurements: (block, full schedule) → time (the main source)
Every schedule tried during training was compiled, run and timed; the times are cached per run.

| run | file | blocks | measured (block, schedule) pairs |
|---|---|---|---|
| blocks7_A (v5 agent, no fusion) | `/scratch/mh8826/fusion_runs/blocks7_A/logs/exec_data.json` | 4,199 | 76,064 |
| blocks7_B (prefuse, TF on producers[-1]) | `.../blocks7_B/logs/exec_data.json` | 4,199 | 76,041 |
| blocks7_C (prefuse + TF on all producers) | `.../blocks7_C/logs/exec_data.json` | 4,199 | 76,090 |
| blocks7_D (TF on all producers, no prefuse) | `.../blocks7_D/logs/exec_data.json` | 4,199 | 76,029 |

About 304,000 measurements in total (36 MB of JSON per run). Older runs (units rows A′, C, D, D+, blocks row A /
D_blocks, `/scratch/mh8826/fusion_runs/fusion_*_agent/logs/exec_data.json`) have the same format on other data.

Format: `{block name: {schedule key: time in ns}}`, e.g.
```
"minilm_l6_block7_5": {
  "I(2,0,1)T(0,0,1)NT()|I(1,0,2)T(1,0,8)NT()|I(1,2,0)TP(4,32,0)V(True)|I(0,1,2)TP(0,0,1)V(False)|...": 12883875.5
}
```
- One `|`-separated segment per op of the block; each segment = that op's actions in order
  (`I` interchange, `T` tiling, `TP` tiled parallelization, `TPF(producers;sizes)` tiled fusion, `V` vectorization,
  `NT` no transformation). Order of the segments: the order of the transformation history
  (`execution.get_code_cache_key`); to confirm against the op tags when the dataset is built.
- Fusion details are inside the key: `TPF(operation_5+operation_0;...)` = multi-producer TF (rows C, D;
  1,010 such entries in C).
- Time = median of 2 runs of the whole block (`@nanoTime` around `@main`), 8 OpenMP threads, on Bergamo nodes
  (`execution.py`, `_exec_child_worker`). Failed executions are not in the file.

Everything needed to recompute the inputs exists:
- the block programs: `data/fusion_blocks7/blocks/*.mlir` (+ `blocks_manifest.json`: source model, positions, op names, edge classes);
- the program the agent actually saw: rows B, C = the block after `fusion/prefuse.py` (deterministic); A, D = the block as is;
- per-op features: AstDumper (`state.extract_bench_features_from_code`), the same features the agent used;
- edge classes of producers: `fusion/classify.py` / `fusion/producer_select.edge_class`;
- baselines (unscheduled block time): `results/fusion_blocks7_results/baselines/mlir/all_blocks.json`;
- how each row was trained: `config/fusion/blocks7_<row>.json` (flags, seed 42, 1,200 iterations, data) and
  `rl_autoschedular_v6/fusion/CHANGES.md`.

### 1.2 Training statistics (not per measurement)
- `logs/train/final_speedup`, `reward`, `entropy` (per episode / action), `logs/train_ppo/*`.
- `logs/train/tf_actions`: per iteration, TF outcomes (all_fused / fallback / primary_only / failed) and edge
  classes of the extra producers fused / left out (all rows; non-zero only for C, D).

### 1.3 Full-model evaluation (12 models × A, B, C, D, v5 reference × raw / pre-fused)
Folder `/scratch/mh8826/fusion_runs/eval_blocks7/20261202_0233/`:
- `<agent>_<version>.json`: end-to-end time of each full model with the agent's schedule;
- `<agent>_<version>_logs/<model>.log`: **the full per-op schedule** the agent chose (`operation_N: [...]`),
  the pre-fusion summary (ops before → after), errors;
- `<agent>_<version>_output_check/<model>.json`: outputs right / WRONG vs the raw model;
- baselines: `results/fusion_units_results/baselines/mlir/eval_fullmodel_no_llama.json`.
About 120 (model, agent, version) points: few, but on real full models.

---

## 2. What is missing

| missing | why it matters | how to get it |
|---|---|---|
| **Time per operation** | a per-op cost model needs per-op labels; today every label is a whole block (7 ops) or a whole model | new measurements: time each op of a block separately (one timer per op, or one program per op) — a profiling job |
| Features stored next to each measurement | convenience | recompute (deterministic), see 1.1 |
| When (which iteration) a pair was measured | to weight early random schedules vs late ones | not recoverable from `exec_data.json`; for new runs, log the iteration |
| Repeat count / variance | 2 runs per schedule is noisy for short blocks | re-measure a sample with more repeats |
| Correctness of each measured schedule | some TF schedules compute wrong outputs (smoke check, 2026-11-30) and are still timed | run `fusion/check.py` on a sample, or on all (slow); flag in the dataset |
| Failed schedules | the reason a schedule fails is a useful negative label | only in console logs of training/eval; not in `exec_data.json` |

---

## 3. Plan

### Step 1 — dataset from existing data (no new runs)
A builder script (to write, e.g. `scripts/fusion_data/build_costmodel_data.py`), for every (block, schedule, time)
of the 4 blocks7 runs:
1. program = block file, pre-fused for rows B, C (as training saw it);
2. features per op (AstDumper), op names, loop bounds, accesses, producers, edge classes;
3. parse the schedule key into per-op action lists (interchange, tile sizes, parallel tile sizes, fusion +
   fused producers + their edge classes, vectorization);
4. label: block time (ns), baseline time, speedup = baseline / time;
5. metadata: row, prefuse, multi_producer_tf, source model, dataset split (train / val by model), hardware
   (Bergamo, 8 threads), measurement = median of 2 runs.
Output: one Parquet/JSONL table (one row per measurement) + one per-op table.
Plus the ~120 full-model points from the evaluation logs (schedule per op + model time).

### Step 2 — per-op labels (new measurements)
Profiling job: for a sample of (block, schedule) pairs, put a `@nanoTime` pair around each op of the scheduled
block (or extract each op as its own program) and record per-op times; check that the per-op times add up to
the block time.

### Step 3 — the model
Start simple (gradient-boosted trees on per-op features + actions, block time = sum of per-op predictions),
then the transformer state encoder of the agent. Evaluate by ranking quality of schedules per block.

---

## 4. Why some full-model evaluations fail (context for "failed" labels)
A failure = the agent's schedule produced a program that cannot be compiled or run, so there is no time.
The evaluation itself works. Known causes (all seen in earlier experiments 02 / 03):
- **bart, bert, vit_b_16 (agents A, C)**: after parallelization + vectorization a value of an unsupported type is
  left inside an OpenMP loop (`unrealized_conversion_cast` in `omp.wsloop`); LLVM translation fails.
- **convnext_tiny (all agents)**: valid program, but LLVM's own optimizer crashes on it
  (assertion in `SLPVectorizer.cpp`, LLVM 19 bug).
- **t5 (A raw, C raw)**: process killed (exit 137), most likely out of memory (8 models in one 256 GB job).
Open: bisect the schedule to find which op / action triggers the first two (offered, not done).

---

## 5. Log
- 2026-12-02: document opened. Inventory as above. No builder or profiling job written yet.
- 2026-12-03: A–C full-model evals finished (D, v5 queued); bert / vit_b_16 also fail in the raw versions of A and C with the same LLVM translation error. Still nothing built.
