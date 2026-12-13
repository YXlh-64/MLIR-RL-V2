# Experiment 03 — V5 greedy schedules versus discovered alternatives

Policy sampling and masked uniform random search each produced a numerically correct, independently faster schedule than V5 greedy inference on **all five benchmarks**. The tables retain the best independently validated schedule from each strategy; “best” is limited to the validated shortlist, not a global optimum.

## Measurement and schedule notation

- Checkpoint: `v5_model_1200.pt`, unchanged V5 action space. Native evaluation: **AMD EPYC 9754 (Bergamo), 12 distinct physical cores/OpenMP threads per benchmark**, identical CPU affinity and inputs for baseline and candidates.
- Every latency is the **median of three fresh-process medians**, each with **5 excluded warmups and 15 timed synchronous host calls**. Input resets, output copies, disposal and compilation are outside latency. Three nonzero input fixtures, including randomized initial accumulators, passed comparison against a trusted PyTorch eager reference; `(rtol, atol)` were `(1e-8, 1e-9)` for f64 and `(1e-4, 1e-5)` for f32.
- Only independent validation measurements appear below. The shortlist comprised greedy and the per-seed search winners, independently re-ranked after validation; duplicate aliases were counted once. Baselines were independently remeasured too. Speedups are `baseline median / schedule median` and `greedy median / schedule median`; **x** means a latency ratio.
- All actions target the single tagged MatMul, `operation_0`. Original loop indices `(0,1,2)` denote `(M,N,K)`. `I(...)` is loop interchange; later tile vectors use that resulting operation loop order. `T(...)` is serial tiling; `0` leaves a dimension untiled. Repeated `T` actions are successive tiling stages on the remaining operation.
- `TP(...)` applies **parallel-only tiles P**, then **serial reduction tiles R**; the vectors P/R below expose both passes. A reduction-loop tile is therefore not parallel execution. `V(True)` is parameter-free vectorization with its recorded success flag `True`, not a sampled Boolean parameter. Every selected V used `requires_transpose=False`, `requires_decompose=False`, `decompose_tile_sizes=[]`.
- Tables show the complete requested sequence, annotated with the actual replay status: **[no-op]** means unchanged IR; every unannotated action was **applied**. `NT()` requests no further transformation. No selected schedule had a failed action or vectorization fallback. Greedy serially tiles M/K by 8, then K by 1, leaving N untiled; `T(0,0,1)` was recorded **applied**. Selected alternatives contain vector transfer/reduction operations in the resulting IR; greedy contains no vector operations.

## Benchmark identities and independent baselines

Dimensions describe `A[M,K] @ B[K,N]`, with the benchmark’s initial accumulator. Paper filenames encode **M_K_N**; B03’s output is 1536 × 128. Dataset plus filename is the original benchmark identifier.

| Experiment ID | Dataset / actual filename | M | N | K | Type | Unoptimized baseline (ms) |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| B01 | `mlir_rl_v1_paper/matmul_128_128_128.mlir` | 128 | 128 | 128 | f64 | 2.959561 |
| B02 | `mlir_rl_v1_paper/matmul_512_512_512.mlir` | 512 | 512 | 512 | f64 | 832.530541 |
| B03 | `mlir_rl_v1_paper/matmul_1536_256_128.mlir` | 1536 | 128 | 256 | f64 | 65.158176 |
| B04 | `ops_and_blocks/gin_matmul_2.mlir` | 128 | 128 | 128 | f32 | 2.280226 |
| B05 | `ops_and_blocks/gpt2_matmul_3.mlir` | 16 | 1024 | 4096 | f32 | 738.021970 |

## B01 — `matmul_128_128_128.mlir`

| Method | Complete transformation sequence; actual no-ops marked | Validated latency (ms) | Speedup vs baseline | Speedup vs V5 greedy |
| --- | --- | ---: | ---: | ---: |
| V5 greedy (B01-G) | `I(0,1,2) [no-op] → T(8,0,8) → T(0,0,1) → NT() [no-op]` | 0.406223 | 7.285557x | 1.000000x |
| Policy sampling (B01-P) | `I(1,2,0) → TP(16,8,2) → V(True)` | 0.092661 | 31.939662x | 4.383970x |
| Masked uniform random search (B01-R) | `I(2,0,1) → TP(4,4,8) → V(True)` | 0.083251 | 35.549855x | 4.879497x |

Greedy applies two serial stages in `(M,N,K)` order and no vectorization. Policy sampling switches to `(N,K,M)`, with P=`(16,0,2)` and R=`(0,8,0)`. Random search uses `(K,M,N)`, P=`(0,4,8)`, R=`(4,0,0)`. Both alternatives use one TP action followed by successful vectorization.

**Observed execution:** median busy cores were **0.992 / 2.267 / 2.297** for greedy / policy / random. Greedy lowered to **0** OpenMP parallel regions; each alternative lowered to **1**.

## B02 — `matmul_512_512_512.mlir`

| Method | Complete transformation sequence; actual no-ops marked | Validated latency (ms) | Speedup vs baseline | Speedup vs V5 greedy |
| --- | --- | ---: | ---: | ---: |
| V5 greedy (B02-G) | `I(0,1,2) [no-op] → T(8,0,8) → T(0,0,1) → NT() [no-op]` | 28.262254 | 29.457330x | 1.000000x |
| Policy sampling (B02-P) | `I(1,2,0) → TP(16,8,2) → V(True)` | 8.311817 | 100.162280x | 3.400250x |
| Masked uniform random search (B02-R) | `I(2,0,1) → TP(8,1,0) → T(0,0,32) → V(True)` | 2.606958 | 319.349426x | 10.841085x |

Greedy retains its two serial stages without vectorization. Policy sampling uses `(N,K,M)`, P=`(16,0,2)`, R=`(0,8,0)`, then vectorization. Random search uses `(K,M,N)`, P=`(0,1,0)`, R=`(8,0,0)`, adds a second explicit tiling action, serial `T(0,0,32)` (N tiles of 32), then vectorizes. Its TP parallelizes the M dimension; K remains serial.

**Observed execution:** median busy cores were **0.993 / 5.897 / 6.371** for greedy / policy / random. Greedy lowered to **0** OpenMP parallel regions; each alternative lowered to **1**.

## B03 — `matmul_1536_256_128.mlir`

| Method | Complete transformation sequence; actual no-ops marked | Validated latency (ms) | Speedup vs baseline | Speedup vs V5 greedy |
| --- | --- | ---: | ---: | ---: |
| V5 greedy (B03-G) | `I(0,1,2) [no-op] → T(8,0,8) → T(0,0,1) → NT() [no-op]` | 9.804198 | 6.645947x | 1.000000x |
| Policy sampling (B03-P) | `I(1,2,0) → TP(16,8,2) → V(True)` | 0.572254 | 113.862334x | 17.132598x |
| Masked uniform random search (B03-R) | `I(0,1,2) [no-op] → TP(2,64,4) → V(True)` | 0.548134 | 118.872714x | 17.886499x |

Greedy uses two serial stages without vectorization. Policy sampling uses `(N,K,M)`, P=`(16,0,2)`, R=`(0,8,0)`, then vectorizes. Random search retains `(M,N,K)` through an identity-interchange no-op, with P=`(2,64,0)` and R=`(0,0,4)`, then vectorizes. Thus the fastest validated median does not require a changed interchange.

**Observed execution:** median busy cores were **0.993 / 2.668 / 2.769** for greedy / policy / random. Greedy lowered to **0** OpenMP parallel regions; each alternative lowered to **1**.

## B04 — `gin_matmul_2.mlir`

| Method | Complete transformation sequence; actual no-ops marked | Validated latency (ms) | Speedup vs baseline | Speedup vs V5 greedy |
| --- | --- | ---: | ---: | ---: |
| V5 greedy (B04-G) | `I(0,1,2) [no-op] → T(8,0,8) → T(0,0,1) → NT() [no-op]` | 0.205672 | 11.086711x | 1.000000x |
| Policy sampling (B04-P) | `I(1,2,0) → TP(16,8,2) → V(True)` | 0.077890 | 29.274952x | 2.640544x |
| Masked uniform random search (B04-R) | `I(0,2,1) → TP(4,2,32) → V(True)` | 0.074091 | 30.776019x | 2.775938x |

Greedy uses two serial stages without vectorization. Policy sampling uses `(N,K,M)`, P=`(16,0,2)`, R=`(0,8,0)`. Random search uses `(M,K,N)`, P=`(4,0,32)`, R=`(0,2,0)`. Both alternatives use one TP action followed by vectorization; they differ in interchange and tile sizes.

**Observed execution:** median busy cores were **0.992 / 2.472 / 2.368** for greedy / policy / random. Greedy lowered to **0** OpenMP parallel regions; each alternative lowered to **1**.

## B05 — `gpt2_matmul_3.mlir`

| Method | Complete transformation sequence; actual no-ops marked | Validated latency (ms) | Speedup vs baseline | Speedup vs V5 greedy |
| --- | --- | ---: | ---: | ---: |
| V5 greedy (B05-G) | `I(0,1,2) [no-op] → T(8,0,8) → T(0,0,1) → NT() [no-op]` | 6.134782 | 120.301254x | 1.000000x |
| Policy sampling (B05-P) | `I(0,2,1) → TP(8,8,2) → V(True)` | 3.051401 | 241.863318x | 2.010480x |
| Masked uniform random search (B05-R) | `I(2,1,0) → TP(4,16,8) → V(True)` | 0.868036 | 850.220463x | 7.067428x |

Greedy uses two serial stages without vectorization. Policy sampling uses `(M,K,N)`, P=`(8,0,2)`, R=`(0,8,0)`. Random search uses `(K,N,M)`, P=`(0,16,8)`, R=`(4,0,0)`. Both use one TP action followed by vectorization. Random search is faster despite fewer observed busy cores than policy sampling; greater parallel occupancy alone cannot explain its advantage.

**Observed execution:** median busy cores were **0.992 / 3.674 / 1.938** for greedy / policy / random. Greedy lowered to **0** OpenMP parallel regions; each alternative lowered to **1**.

## Overall comparison

| Benchmark | Greedy (ms) | Best policy sampling (ms) | Best random search (ms) | Policy speedup vs greedy | Random speedup vs greedy | Best overall discovered schedule |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| B01 | 0.406223 | 0.092661 | 0.083251 | 4.383970x | 4.879497x | B01-R: `I(2,0,1) → TP(4,4,8) → V(True)` |
| B02 | 28.262254 | 8.311817 | 2.606958 | 3.400250x | 10.841085x | B02-R: `I(2,0,1) → TP(8,1,0) → T(0,0,32) → V(True)` |
| B03 | 9.804198 | 0.572254 | 0.548134 | 17.132598x | 17.886499x | B03-R: `I(0,1,2) [no-op] → TP(2,64,4) → V(True)` |
| B04 | 0.205672 | 0.077890 | 0.074091 | 2.640544x | 2.775938x | B04-R: `I(0,2,1) → TP(4,2,32) → V(True)` |
| B05 | 6.134782 | 3.051401 | 0.868036 | 2.010480x | 7.067428x | B05-R: `I(2,1,0) → TP(4,16,8) → V(True)` |

Busy cores are actual process CPU time divided by wall time in separate approximately one-second **independent-validation** profiles, median across the three processes. Greedy recorded CPU time on one thread; alternatives recorded it on 12 team threads, with one lowered `omp.parallel` region containing one `omp.wsloop`. Their aggregate occupancy was about **1.94–6.37 busy cores**. Native profiling used `OMP_WAIT_POLICY=PASSIVE` and `KMP_BLOCKTIME=0`.

Masked uniform random search has the lowest independently validated median on every benchmark. These results establish better schedules within the existing action space. Interchange, tiling, parallelization and vectorization changed together, so these measurements do **not** isolate any one transformation’s causal contribution. Small differences between alternatives are point estimates, not significance claims.
