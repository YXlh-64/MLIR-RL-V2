# The blocks7 dataset: how the new 7-op blocks are made

This document explains the training data used by rows blocks7 A, B, C and D: what it is,
how it is built step by step, why each choice was made, and where each step is in the code.

---

## 1. Overview

**What it is.** 4,498 small MLIR programs ("blocks"). Each block is a piece cut out of a
real neural network, made runnable on its own, with **exactly 7 Linalg operations**.

**Where it is.**

| What | Path |
|---|---|
| Block files | `data/fusion_blocks7/blocks/<model>_block7_<k>.mlir` |
| Description of every block | `data/fusion_blocks7/blocks/blocks_manifest.json` |
| Train / validation split | `data/fusion_blocks7/split.json` |
| Models that failed to build | `data/fusion_blocks7/build_errors.json` |
| Baseline times (ns) | `results/fusion_blocks7_results/baselines/mlir/all_blocks.json` |
| Train / val sets read by training | `results/fusion_blocks7_results/baselines/mlir/base_train.json`, `base_val.json` |

**Numbers.**

| | count |
|---|---|
| Source models | 30 (levit_128s skipped: its `export_log.json` entry is from a later, failed re-export, so it has no input shapes; its raw file is from an earlier export) |
| Places in the models where a 7-op block was found (occurrences) | 12,748 |
| Distinct blocks = files on disk | **4,498** |
| Baseline measured OK / failed | 4,360 / 138 |
| Training blocks (28 models) | **4,199** |
| Validation blocks (electra_small, resnet18) | **161** |
| Blocks with an op that has ≥ 2 data producers inside the block | 1,515 (34%) |

**The pipeline in one picture.**

```
 training models (data/fusion_units/models.json, never the eval models)
        │  raw/<model>_linalg.mlir
        ▼
 1. parse the model, number its top-level ops (positions)
 2. decide which ops may go into a block (candidates)
 3. for EVERY candidate holding a Linalg op (a "seed"):
        grow a block backwards through its producers until it has exactly 7 Linalg ops
 4. group the blocks by structure (signature): same structure = one file, weight = count
 5. cut each distinct block out as a runnable program (timed @main), check it has 7 ops, write it
        ▼
 data/fusion_blocks7/blocks/*.mlir + blocks_manifest.json
        ▼
 6. measure the baseline time of every block (64-core job)
 7. split by model into train / val (same val models as the units rows)
        ▼
 base_train.json / base_val.json  →  training rows blocks7 A, B, C, D
```

---

## 2. Why a new dataset at all

The old blocks (`data_utils/extract/extract_blocks.py`, folder `data/ops_and_blocks`) had two problems:

1. **They lost producers.** They followed **one** path backwards from an op
   (consumer → producer → producer …), cut it into windows of 5 ops (stride 3), and kept
   only the edge to the previous op on the path. Every other input became a function
   argument. So no op in an old block ever had two producers inside the block, which
   is exactly the situation the fusion work is about (an add that reads a relu *and* a
   matmul, a conv that reads its input *and* its zero-init fill).
2. **They came from the evaluation models.** All old blocks were cut from the 18 models
   later used for evaluation, so the agent had seen the test structures.

The new blocks keep the same basic idea (grow a block backwards from a consumer), but
**keep every producer that fits**, and come only from the **new training models**.

*Decided by: the user (task definition).*

---

## 3. The strategy, step by step

Each step: **what** happens, **why**, and **where in the code**.

All code is in `rl_autoschedular/rl_autoschedular_v6/fusion/blocks.py` unless another file is named.
It reuses helpers from the closed-units builder (`fusion/units.py`, `fusion/unit_extract.py`) so the
two datasets cut and run programs the same way.

### Step 0 — Which models

**What.** Every model that is enabled in the control file `data/fusion_units/models.json`
and passed validation (`data/fusion_units/validation.json`). Read from
`data/fusion_units/raw/<model>_linalg.mlir`.

**Why.** These are the training models chosen for the fusion work. The evaluation models
are listed in `config/fusion/eval_set.json`; a **leakage guard** refuses any of them, so an
evaluation model can never become training data.

**Code.** `scripts/fusion_data/build_blocks.py`, function `build` (line 65) picks the models;
`build_blocks` (blocks.py:235) raises `EvalModelLeakage` if the model is in the eval set.

### Step 1 — Parse the model and number its ops

**What.** The model's main function is parsed with the MLIR Python bindings. Each top-level
op in its body gets a number, its **position** (0, 1, 2, …). The Linalg ops are tagged
`operation_0, operation_1, …` in the same order the AstDumper (the tool that turns a program
into the agent's features) uses.

**Why.** Positions are how blocks are described (a block = a set of positions). Using the
AstDumper's numbering means "7 Linalg ops" is counted exactly the way the agent will see them.

**Code.** `plan_blocks` (blocks.py:170): `parse_module`, `tag_module` (views.py),
`public_function`, `stamp_positions` (unit_extract.py).

### Step 2 — Which ops may be inside a block (candidates)

Not every op of the model can take a place in a block. Three kinds are kept out:

| Kind | Example | What happens to it | Why |
|---|---|---|---|
| **Free ops**: compute a constant from nothing | `tensor.empty`, zero fill, scalar constants | Never a candidate; **copied into** any block that uses it | They have no inputs to pass in; every block that needs a zero-init buffer gets its own copy, as in the real model. |
| **Weights**: tensor constants | conv kernels, matmul weights | Become **function arguments** of the block | They are data, not computation. |
| **Weight-only ops**: computed only from weights | BatchNorm `eps → sqrt → reciprocal` chain on the running variance; transpose of an FC weight | Not candidates; their **results become function arguments** | In the real model these are computed once from fixed parameters; they are not part of the activation flow the agent should schedule. Before this rule they took block slots (resnet18: 64 seeds skipped, BatchNorm chains everywhere). |
| Timing ops (`nanoTime`) | | Ignored | Benchmark plumbing. |

How weight-only ops are recognised: torch-mlir moved some model buffers (BatchNorm running
statistics, attention masks) into **function arguments**, placed *before* the real input(s).
The export log records the real inputs' shapes, so the real inputs are the **last N
arguments**, N = number of inputs in `data/fusion_units/raw/export_log.json`. Everything
before them is a weight. This was checked on all 33 exported models (shapes match in every one),
and it is checked again for every model when building (a mismatch is an error).
An op is weight-only if everything it reads (including inside its body) comes from
weights, free ops, or other weight-only ops.

Across the dataset: 6,004 weight-only ops were turned into block inputs.

*Decided by:* free ops and weights: existing units builder. Weight-only rule: the user
(after seeing the resnet18 trial); the "last N arguments" detection: Claude, verified on all models.

**Code.** `units._sequence` (units.py:93) removes free ops, weights and timing ops;
`_data_args` (blocks.py:125) finds the real inputs; `_weight_only` (blocks.py:144) finds
weight-only ops; `plan_blocks` removes them from the candidates.

### Step 3 — Seeds: where a block starts

**What.** Every candidate that holds at least one tagged Linalg op is a **seed**. One block
is grown from every seed.

**Why.** "Each block is grown backwards from a seed consumer", as in the old builder.
Using *every* op as a seed means every op gets to be the "last op" of some block, so nothing
in the model is missed.

**Consequence: overlap.** Because there is a block for every op (there is no stride), blocks
of neighbouring ops share most of their ops: on average 5 shared positions between the
blocks of two consecutive seeds, and each op sits in 5.4 blocks on average. The old builder
used windows of 5 with stride 3 (2 shared ops). See section 5.

*Decided by: the user's spec ("Seeds: candidate ops that contain ≥ 1 tagged Linalg op").
The loss of the old stride was not flagged by Claude before building (it should have been).*

**Code.** loop `for seed in seq` in `plan_blocks` (blocks.py:170).

### Step 4 — Producers of an op

**What.** The producers of an op are the candidates that define the values it reads, in
**operand order**: its own inputs (`ins`), then its outputs/init (`outs`), then values read
inside its body. Duplicates removed.

**Why.** A fixed, deterministic order makes the blocks reproducible. `ins` before `outs`
means data producers are tried before init producers.

**Code.** `_producers` (blocks.py:112).

### Step 5 — Size: what "7 ops" means

**What.** The size of a block = the number of Linalg ops the AstDumper will number **in the
extracted file**. That includes the free ops copied in: a matmul and its zero-init fill
count as 2.

The count is done over the **union** of what each op pulls in: if two matmuls in a block
share one zero fill, the fill is copied once, so it counts once.

**Why.** The agent schedules exactly the ops the AstDumper numbers; "7" must mean 7 for the
agent. Counting the union matches what the extraction really writes.

*Decided by: the user (count includes the copied free ops); union counting: Claude, approved.*

**Code.** inside `plan_blocks`: `closure` = `unit_extract._free_closure` per position,
`total_of(block)` counts the tagged ops in the union.

### Step 6 — Growth: building one block

**What.** Breadth-first, backwards from the seed:

```
block = {seed}
queue = producers of seed
while queue not empty and size(block) < 7:
    p = next in queue
    if size(block + p) <= 7:   add p, put p's producers at the end of the queue
    else:                      skip p (it would overshoot), try the next one
if size(block) < 7:  no block for this seed (reason: not_enough_producers)
```

Non-Linalg ops (reshapes, slices, pads, concat) count 0, so growth goes *through* them and
they are included for free. That is why a block can span more than 7 positions.

**Why.**
- Breadth-first = the nearest producers first. The block stays a compact neighbourhood of
  the seed, and **all** producers of an op are tried before going further back, which is what
  keeps multi-producer ops inside blocks.
- Skipping an op that overshoots (instead of stopping) lets a smaller producer further in the
  queue fill the last slots, so more seeds reach exactly 7.
- Exactly 7, never fewer: every block has the same size, so the dataset is uniform.

Across the dataset: 12,748 seeds reached 7; 727 seeds could not (`not_enough_producers`:
e.g. the first conv next to the image input, the classifier head).

*Decided by: the user (algorithm), Claude implemented it as given.*

**Code.** `grow` (blocks.py:83), a pure function (tested on its own).

### Step 7 — Same structure, one file (signature and weight)

**What.** Each block gets a **signature**: a hash of its structure (op names, attributes,
types, internal connections, inputs numbered by first use), independent of SSA names and
of where it sits in the model. Blocks with the same signature are the same program
(for example the same residual block repeated in 4 stages, or the same transformer layer).
Each distinct signature becomes **one file**; its **weight** = how many times it occurs.

12,748 occurrences → 4,498 distinct signatures → 4,498 files.

Two different seeds can never produce the same set of positions (the seed is in its own
block and everything else is one of its ancestors; equal sets would need a cycle). The code
checks this and stops loudly if it ever happens.

**Why.** Writing a repeated structure once avoids training on exact copies. The weight is
kept in case we want to sample in proportion to how often a structure occurs; the four
blocks7 rows do **not** use it (uniform sampling, like the old row A).

**Code.** `units._signature` (units.py:170), grouping in `build_blocks` (blocks.py:235).

### Step 8 — Cut out a runnable program

**What.** For each signature, the first occurrence is cut out with `extract_unit`:
- the block's ops move into a new `@main`;
- values from outside become **function arguments** (activations, weights, weight-only results);
- free ops it needs are **copied in**;
- **every** value the rest of the model uses is **returned** (all live-outs);
- the result is wrapped in the timed `@main` the execution engine expects.
If cutting fails (e.g. the program does not verify), up to 2 more occurrences are tried.

**Why.** Same extraction as the units dataset: real shapes, all edges kept, runnable and
timeable alone. Retrying other occurrences avoids losing a structure because of one odd place.

**Code.** `unit_extract.extract_unit` (unit_extract.py:98), loop in `build_blocks`.

### Step 9 — Check, then write

**What.** The cut-out program is analysed again (`_unit_stats`): if it does not have
**exactly 7** Linalg ops it is rejected (recorded in `failed`), never written. Files are never
overwritten. The manifest records, per block: file, signature, weight, seeds, positions,
op counts, edge classes, op names, and how many ops have ≥ 2 producers inside the block.

Result: 0 blocks rejected.

**Why.** A guarantee, not a hope: every file on disk has exactly 7 ops.

"Multi-producer" is counted without init edges (the fill → matmul edge), so a matmul with its
fill does not count as multi-producer; only real data producers do (rules R4 / A1′).

**Code.** `units._unit_stats` (units.py:221), `_non_init_multi_producer_ops` (blocks.py:226),
`build_blocks` (blocks.py:235).

### Step 10 — Baselines, split, training sets

**What.**
1. Every block is run unchanged and timed (`scripts/baseline/baseline_fullmodels.py`, 64-core
   Bergamo node, 8 OpenMP threads per program, timeout 300 s). Blocks with a failed baseline
   (138) are left out.
2. Split **by model**: the same validation models as the units rows (electra_small, resnet18);
   every other model goes to training.
3. `base_train.json` (4,199 blocks) and `base_val.json` (161 blocks) are written.

**Why.** Splitting by model means validation blocks come from models the agent never trained
on. Reusing the units split keeps the comparison with the earlier rows fair.

**Code.** `scripts/fusion_data/build_blocks.py` subcommands `split` (line 119) and
`bench-json` (line 137); jobs `scripts/fusion_data/sbatch/blocks.sbatch`,
`baselines_blocks7.sbatch`; whole chain `scripts/fusion_data/run_blocks7.sh`.

---

## 4. A worked example

Test model `fusion/tests/fixtures/residual_stack.mlir` (block size 5 in the test, to keep it small):

```
h0 = relu(x)
block k = 1, 2, 3:   f_k = fill(0)          (free: copied in, counts as 1 op)
                     m_k = h_{k-1} @ W_k    (outs = f_k, so m_k costs 2: matmul + its fill)
                     r_k = relu(m_k)
                     h_k = r_k + h_{k-1}    (two producers: r_k and h_{k-1})
```

Positions: 5 h0 | 6 f1, 7 m1, 8 r1, 9 h1 | 10 f2, 11 m2, 12 r2, 13 h2 | 14 f3, 15 m3, 16 r3, 17 h3

Growing from seed **h2** (position 13), size 5:

| step | take | why | size |
|---|---|---|---|
| start | h2 | the seed | 1 |
| 1 | r2 (12) | first producer of h2 | 2 |
| 2 | h1 (9) | second producer of h2 | 3 |
| 3 | m2 (11) | producer of r2; costs 2 (matmul + fill f2) | 5 → stop |

Block = {h1, m2, r2, h2} (+ fill f2 copied in) = 5 ops. **h2 keeps both its producers**
(r2 and h1), which the old builder could never do.

All seeds: h1→[5,7,8,9], h2→[9,11,12,13], h3→[13,15,16,17], r2→[8,9,11,12],
r3→[12,13,15,16], m2→[5,8,9,11], m3→[9,12,13,15]; h0, m1, r1 have not enough producers.
h2 and h3 have the same structure (one file, weight 2), so do r2 and r3:
7 occurrences → 5 files with weights 1, 1, 1, 2, 2. (Checked by `fusion/tests/test_blocks.py`.)

---

## 5. Overlap, explained

- **No file is duplicated.** The 4,498 files are 4,498 different programs. Repeats of the same
  structure are written once (step 7).
- **Different files can share ops.** A block is grown from every op, so the block ending at op
  `g` and the block ending at op `h` are two different windows over almost the same region
  (on average 5 shared positions). Each op of a model appears in 5.4 blocks on average.
- **Effect on training.** All 4,199 training blocks are real, distinct programs and are sampled
  equally. Many are similar to each other (shifted windows of the same region), so the data is
  more repetitive than the old set (stride 3, 2 shared ops).
- **If less overlap is wanted:** a seed stride (keep every k-th seed) can be added to step 3.
  That needs a rebuild of the data and the baselines, so it would only apply to new runs.

---

## 6. Old blocks vs new blocks

| | old (`data/ops_and_blocks`) | new (`data/fusion_blocks7`) |
|---|---|---|
| Source models | the 18 evaluation models | 30 training models; eval models refused |
| Block shape | one consumer → producer path | everything reachable backwards that fits |
| Producers kept | one per op (the path) | all that fit; 34% of blocks have an op with ≥ 2 data producers |
| Size | 5 ops per window | exactly 7 Linalg ops (checked on every file) |
| Copied zero fills | – | counted in the 7 |
| Weight-only ops (BatchNorm chains…) | inside blocks | block inputs |
| Overlap | stride 3, 2 shared ops | one block per op, ~5 shared positions |
| Repeated structures | separate files | one file + weight |
| Files | 8,093 | 4,498 (4,199 train / 161 val after baselines) |

---

## 7. Code map

| Step | File | Function |
|---|---|---|
| Models, leakage guard, manifest, weights | `scripts/fusion_data/build_blocks.py` | `build` |
| Parse, candidates, seeds, growth, signatures | `fusion/blocks.py` | `plan_blocks`, `grow`, `_producers`, `_data_args`, `_weight_only` |
| Cut out, check, write | `fusion/blocks.py` | `build_blocks` |
| Free ops, extraction, timed `@main` | `fusion/unit_extract.py` | `free_positions`, `_free_closure`, `extract_unit` |
| Sequence, signature, stats | `fusion/units.py` | `_sequence`, `_signature`, `_unit_stats` |
| Split, train/val JSONs | `scripts/fusion_data/build_blocks.py` | `split`, `bench` |
| Jobs | `scripts/fusion_data/run_blocks7.sh`, `sbatch/blocks.sbatch`, `sbatch/baselines_blocks7.sbatch` | |
| Tests | `fusion/tests/test_blocks.py` | 13 tests (example above, weight-only rule, size check, leakage guard) |

History of the changes and decisions: `fusion/CHANGES.md` (entries of 2026-11-30).
