#!/usr/bin/env python3
"""Compare every frozen RL schedule with a diagnostic trace of the saved BLIS binary."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(HERE)]
from plot_evaluation import load_schedule_results as load_results, geomean
from scripts.utils.benchmark_data import digest, write_json
from scripts.utils.benchmark_resources import cpu_model

BLIS_SOURCE = HERE / 'deps/blis-2.1'
POLICY = ROOT / 'rl_autoschedular/rl_autoschedular_v6'
ACTION_SYMBOLS = ('NT', 'T', 'TP', 'TPF', 'I', 'V')
SOURCE_PATHS = ('config/zen3/bli_cntx_init_zen3.c', 'frame/compat/bla_gemm.c',
                'frame/compat/cblas/src/cblas_sgemm.c', 'frame/3/bli_l3_sup_var1n2m.c',
                'frame/3/bli_l3_sup_int.c', 'frame/3/gemm/bli_gemm_cntl.c',
                'frame/3/gemm/bli_gemm_ker_var2.c', 'frame/2/gemv/bli_gemv_unf_var2.c',
                'kernels/zen/1f/bli_axpyf_zen_int_5.c',
                'kernels/haswell/3/bli_gemm_haswell_asm_d6x8.c',
                'kernels/haswell/3/sup/bli_gemmsup_rv_haswell_asm_s6x16m.c',
                'kernels/haswell/3/sup/bli_gemmsup_rv_haswell_asm_s6x16n.c',
                'kernels/haswell/3/sup/bli_gemmsup_rv_haswell_asm_d6x8m.c')


def decode_actions(actions, dimensions):
    """Interpret each tile in its then-current axis order, retaining all levels."""
    order, bounds = list('MNK'), dict(zip('MNK', dimensions))
    levels, loops, sequence = [], [], []
    vectorized = False
    for action in actions:
        if action['status'] != 'applied':
            raise ValueError('Cannot interpret an unapplied action as a measured schedule')
        text, parameters = action['actual'], action.get('parameters')
        symbol = text.split('(')[0]
        sequence.append(text)
        if symbol == 'I':
            order = [order[i] for i in parameters]
        elif symbol in ('T', 'TP', 'TPF'):
            tile = dict.fromkeys('MNK', 0)
            for axis, size in zip(order, parameters):
                tile[axis] = size
                if size:
                    loops.append(f'{axis}/{size}')
                    bounds[axis] = size
            levels.append(tile)
        elif symbol == 'V':
            vectorized = action.get('extras', {}).get('vectorized', text == 'V(True)')
            if not vectorized:
                raise ValueError('Vectorization fallback cannot be labeled vectorized')
            loops.append('V[' + ','.join(f'{a}={bounds[a]}' for a in 'MNK') + ']')
        elif symbol != 'NT':
            raise ValueError(f'Unknown action {symbol}')
    if not vectorized:
        loops.extend(a for a in order)
    return dict(sequence=sequence, order=order, tiles=levels, vector_shape=bounds,
                vectorized=vectorized, hierarchy=' > '.join(loops))


def assembly_summary(assembly):
    widths = set()
    for line in assembly.splitlines():
        if re.search(r'\bvfm(?:add|sub)\w*p[sd]\b', line):
            widths.update(bits for reg, bits in [('xmm', 128), ('ymm', 256), ('zmm', 512)] if reg in line)
    return dict(packed_fma_widths=sorted(widths),
                packed_fma_sites=len(re.findall(r'\bvfm(?:add|sub)\w*p[sd]\b', assembly)),
                scalar_fma_sites=len(re.findall(r'\bvfm(?:add|sub)\w*s[sd]\b', assembly)))


def collect(folder, trace_path):
    folder, trace_path = folder.resolve(), trace_path.resolve()
    rows, campaign, raw_hash = load_results(folder)
    trace = json.loads(trace_path.read_text())
    if trace['library_sha256'] != campaign['libraries']['blis']['sha256']:
        raise ValueError('Trace and timing library hashes differ')
    if (trace['driver_sha256'] != digest(HERE/'trace_blis.c') or
            trace['gdb_script_sha256'] != hashlib.sha256(GDB_SCRIPT.encode()).hexdigest() or
            trace['header_sha256'] != digest(HERE/'deps/blis/include/blis/blis.h')):
        raise ValueError('Tracing driver/logic/headers changed; recapture with --trace-blis')
    commit = subprocess.check_output(['git','-C',str(BLIS_SOURCE),'rev-parse','HEAD'],text=True).strip()
    if commit != trace['source_commit'] or commit != 'caf0db6be1202d9c83c79b51e75eceb96aa8b556':
        raise ValueError('Unexpected BLIS source revision')
    subprocess.run(['git','-C',str(BLIS_SOURCE),'diff','--exit-code','HEAD','--','frame','config','kernels'],check=True,capture_output=True)
    evaluation = Path(campaign['evaluation'])
    saved_campaign = json.loads((evaluation / 'campaign.json').read_text())
    if digest(evaluation / 'campaign.json') != campaign['evaluation_campaign_sha256']:
        raise ValueError('Original evaluation metadata changed')
    policy = saved_campaign['checkpoints'][0]
    config = json.loads(Path(policy['config']).read_text())
    if digest(policy['config']) != policy['config_sha256']:
        raise ValueError('Frozen policy configuration changed')
    expected = {f"{Path(r['benchmark']).stem}__{r['dataset']}" for r in rows}
    if set(trace['cases']) != expected:
        raise ValueError('Trace must cover every evaluated benchmark exactly once')
    library = Path(campaign['libraries']['blis']['path'])
    if digest(library) != trace['library_sha256']:
        raise ValueError('Installed BLIS no longer matches the trace')
    symbols = {}
    for line in subprocess.check_output(['nm', '-S', str(library)], text=True).splitlines():
        fields = line.split()
        if len(fields) == 4: symbols[fields[3]] = (int(fields[0],16), int(fields[1],16))
    kernel_code = {}
    fingerprints = dict(oracle_csv_sha256=digest(folder/'oracle_speedups.csv'), raw_results_sha256=raw_hash,
                        evaluation_campaign_sha256=digest(evaluation/'campaign.json'),
                        trace_sha256=digest(trace_path), policy_config_sha256=digest(policy['config']),
                        policy_sources={str(p.relative_to(ROOT)):digest(p) for p in [*POLICY.joinpath('actions').glob('*.py'), POLICY/'transforms.py']},
                        blis_sources={p:digest(BLIS_SOURCE/p) for p in SOURCE_PATHS}, schedules={})
    for row in rows:
        identity = f"{Path(row['benchmark']).stem}__{row['dataset']}"
        stage = evaluation / 'checkpoints' / policy['label'] / identity / 'schedule'
        fixture = evaluation / 'fixtures' / identity
        fixture_config = json.loads((fixture/'manifest.json').read_text())
        if digest(fixture_config['source']) != row['source_sha256'] or digest(stage/'scheduled.mlir') != row['scheduled_sha256']:
            raise ValueError(f'Source/schedule changed: {identity}')
        actions = json.loads((stage/'applied_actions.json').read_text())
        choices = json.loads((stage/'schedule.json').read_text())
        if [a['action'] for a in choices if a.get('ready', True)] != [a['planned'] for a in actions]:
            raise ValueError(f'Chosen/applied action order differs: {identity}')
        decoded = decode_actions(actions, tuple(row[k] for k in 'MNK'))
        artifacts = folder / 'benchmarks' / identity / 'trial_1/mlir_rl'
        analysis = json.loads((artifacts/'ir_analysis.json').read_text())
        ir, buffered = (stage/'scheduled.mlir').read_text(), (artifacts/'bufferized.mlir').read_text()
        asm = assembly_summary((artifacts/'jit.asm').read_text())
        counter = analysis['bufferized']['operation_counts']
        constants, ir_loops = {}, []
        for line in ir.splitlines():
            match = re.search(r'(%\w+) = arith.constant (\d+) : index', line)
            if match: constants[match[1]] = int(match[2])
            match = re.search(r'scf.for %\w+ = (%\w+) to (%\w+) step (%\w+)', line)
            if match: ir_loops.append(dict(lower=constants[match[1]],upper=constants[match[2]],step=constants[match[3]]))
        if len(ir_loops) != sum(size > 0 for level in decoded['tiles'] for size in level.values()):
            raise ValueError(f'IR loop count does not match action reconstruction: {identity}')
        blis = blis_schedule(row, trace['cases'][identity])
        if trace['cases'][identity]['fixture_sha256'] != row['fixture_sha256']:
            raise ValueError(f'Trace used a different fixture: {identity}')
        if row['included'] and not trace['cases'][identity]['correctness']['passed']:
            raise ValueError(f'Valid case fails diagnostic replay: {identity}')
        raw = json.loads((folder/'benchmarks'/identity/'evaluation.json').read_text())
        paired_ratios = [t['latencies_ns']['blis']/t['latencies_ns']['mlir_rl'] for t in raw['trials']] if row['included'] else []
        for name in blis['kernels']:
            if name not in kernel_code:
                start, size = symbols[name]
                disassembly = subprocess.check_output(['objdump','-d',f'--start-address={start}',f'--stop-address={start+size}',str(library)],text=True)
                kernel_code[name] = dict(assembly_summary(disassembly), elf_address=start, elf_size=size,
                                         disassembly_sha256=hashlib.sha256(disassembly.encode()).hexdigest())
        if analysis['bufferized']['intermediate_written_buffer_identities'] != 0:
            raise ValueError(f'Unexpected intermediate buffers; packing absence needs reinspection: {identity}')
        row.update(id=identity, rl_sequence=' → '.join(decoded['sequence']),
                   rl_actions=[{k:a.get(k) for k in ('operation','actual','parameters','extras','status')} for a in actions],
                   rl_decisions=[{k:a.get(k) for k in ('action','ready','parameters')} for a in choices],
                   rl_loop_order=','.join(decoded['order']), rl_tiles=decoded['tiles'],
                   rl_tile_M=decoded['tiles'][-1]['M'], rl_tile_N=decoded['tiles'][-1]['N'], rl_tile_K=decoded['tiles'][-1]['K'],
                   rl_vector_shape=decoded['vector_shape'], rl_hierarchy=decoded['hierarchy'],
                   rl_ir_loops=ir_loops, rl_vectorized=decoded['vectorized'], rl_packed_fma_widths=asm['packed_fma_widths'],
                   rl_outerproduct_sites=counter.get('vector.outerproduct',0),
                   rl_parallel=bool(counter.get('omp.parallel',0) or counter.get('scf.parallel',0)),
                   rl_packing=False, rl_register_tile=dict(M=decoded['vector_shape']['M'],N=decoded['vector_shape']['N']),
                   rl_unrolling='No explicit action; bufferized straight-line outer products expand tile M×K; LLVM may further unroll/reorder',
                   blis_path=blis['path'], blis_variant=blis['variant'], blis_cache_caps=blis['cache_caps'],
                   blis_observed_panels=blis['panels'], blis_register_tile=blis['register_tile'],
                   blis_packing=blis['packing'], blis_hierarchy=blis['hierarchy'],
                   blis_pack_layout=blis['pack_layout'],
                   blis_equivalent=blis['equivalent'], blis_unrolling=blis['unrolling'],
                   blis_kernels=blis['kernels'], blis_kernel_arguments=blis['kernel_arguments'],
                   blis_edge_notes=blis['edge_notes'],
                   blis_packed_fma_widths=sorted({w for name in blis['kernels'] for w in kernel_code[name]['packed_fma_widths']}),
                   blis_trace_correctness=trace['cases'][identity]['correctness'], threads=campaign['threads'],
                   evidence_scope=blis['evidence'], schedule_path=str(stage), artifacts_path=str(artifacts),
                   rl_to_blis_speedup_ratio=row['rl_speedup']/row['blis_speedup'] if row['included'] else None,
                   paired_blis_to_rl_time_ratios=paired_ratios,
                   outcome=('RL faster' if row['rl_speedup'] > row['blis_speedup'] else 'BLIS faster') if row['included'] else 'Excluded')
        fingerprints['schedules'][identity] = {str(p.relative_to(ROOT)):digest(p) for p in
            [stage/'schedule.json',stage/'applied_actions.json',stage/'scheduled.mlir',artifacts/'bufferized.mlir',artifacts/'lowered.mlir',artifacts/'jit.asm']}
    fingerprints['blis_kernel_code'] = kernel_code
    return rows, dict(campaign=campaign, trace=trace, config=config, fingerprints=fingerprints), raw_hash


def link(path, output, label=None):
    return f'[{label or Path(path).name}]({os.path.relpath(path, output)})'


def compact(value):
    return json.dumps(value, separators=(',',':'), ensure_ascii=False)


def write_action_space(output, metadata):
    cfg = metadata['config']
    sources = lambda name: link(POLICY / name, output, name)
    text = f'''# Action space and BLIS mapping

This describes the evaluated **V6 policy**, using its frozen configuration,
and the current V6 action definitions. Saved schedules were applied by the V5
executor recorded in the evaluation campaign. No policy is re-inferred here.

## Complete implemented action set

| Action | Learned parameters / outcomes | Limits and meaning |
| --- | --- | --- |
| `NT` | None | End this operation's schedule without another transformation. Terminal. |
| `I(p0,p1,...)` | A permutation of the operation's current loop indices | Current mode **{cfg['interchange_mode']}** selects distinct indices one at a time; a rank-3 permutation becomes ready after three choices. Reorders the remaining Linalg operation, not already-created outer tile loops. |
| `T(t0,t1,...)` | One categorical size per current loop; index 0 → no tile; index p>0 → 2^(p−1) | Frozen candidates: **0,1,2,4,8,16,32,64** (`num_tile_sizes={cfg['num_tile_sizes']}`). Masks stop at the first non-divisor or full-extent tile, so each positive size must be a proper power-of-two divisor of the current bound. Parameters follow the **current** order after interchange. Repetition permits nested levels. |
| `TP(t0,t1,...)` | Same tile candidates; iterator types determine parallel vs reduction roles | Parallel iterators use `tile_using_forall`; reduction iterators use serial tiling. Cannot follow an earlier T/TP/TPF. No learned thread count, affinity, or thread-factorization parameter. |
| `TPF(producer;t0,t1,...)` | Same sizes; producer tag and operand index come from the state | Tile/parallelize consumer and fuse its producer. Requires a producer; degenerates to TP if all parallel sizes are zero. These standalone MatMuls have no producer to fuse. **The actual code symbol is TPF.** |
| `V` (logged as `V(True/False)`) | No learned vector length or Boolean parameter | Terminal. The Boolean records transformation success/fallback. Allowed only if product of current loop extents ≤ **{cfg['vect_size_limit']} elements**, independent of dtype. Preprocessing extras (transpose/decompose) are derived automatically; all saved MatMul logs have both false. |

All actions target an operation tag; `max_num_loops={cfg['max_num_loops']}` is the
fixed parameter-head capacity. Fields such as `num_unroll_factors` and
`num_pad_multiples` do **not** establish unroll/padding actions: neither is
registered in `ActionSpace.supported_actions`.

The implementation also provides alternative I encodings: `continuous` decodes
an index in `[0,n!−1]` via factorial/Lehmer encoding; `enumerate` selects from a
restricted set of identity/swap candidates at loop distances 1–3. The evaluated
checkpoint uses `pointers`; those alternatives were not selected or evaluated.

Sources: {sources('actions/__init__.py')}, {sources('actions/tiling.py')},
{sources('actions/interchange.py')}, {sources('actions/tiled_parallelization.py')},
{sources('actions/tiled_fusion.py')}, {sources('actions/vectorization.py')},
{sources('actions/no_transformation.py')}.

## Restrictions of this experiment

The frozen stage order is `{compact(cfg['order'])}`:

1. I only; its pointer choices complete one interchange.
2. Any legal action except I/NT.
3. Any legal action except I.
4. V or NT if the schedule reaches this stage.

An earlier terminal action ends the sequence. All 20 saved schedules end at stage
3 with V. TP was possible before the chosen first T, but cannot follow it.
TPF is unavailable for these single operations. Two serial T levels **are already
expressible** in stages 2–3 followed by V in stage 4; none was selected.
For M=1, only size 0 is legal along M. For M=197, the only positive M tile is 1.
For N=1000, N tile 8 is the largest legal divisor; tile 16 needs edge handling.

## BLIS optimization → action-space correspondence

Each classification refers to the specific technique, not all capabilities of
the larger category. **Fully supported** means the listed transformation can be
expressed, not that BLIS's complete algorithm can be reproduced by it.

| BLIS technique | Closest action / lowering | Classification | Exact restriction or evidence |
| --- | --- | --- | --- |
| Permute a simple MatMul's logical loops | I | Fully supported | Pointer mode can select any rank-3 permutation. Ordering multiple tile levels independently needs a suitable sequence; BLIS drivers have distinct outer and inner orders. |
| Serial cache blocking at multiple levels | Repeated T | Partially supported / parameter-restricted | Two levels available in this run, but cap 64, powers of two, proper divisors; observed BLIS 72/144/256/512 and GEMV grouping 5 cannot all be selected. BLIS NC=4080/8160 is a cap, often clipped to the whole dimension in this cohort. |
| Explicit register tile (native/SUP 6×8 or 6×16) | T then V | Partially supported / parameter-restricted | A 2D vector tile exists; M=6 is outside the choices and often requires edge kernels. Compiler chooses register lifetimes and spills. |
| GEMV's 5-way fused AXPY and output-vector sweep | T then V, after a GEMV algorithm rewrite | Partially supported / parameter-restricted | N-vectorization exists; K=5 is unavailable. No GEMM→GEMV/AXPY algorithm-selection action. |
| Vectorize floating-point arithmetic | V | Fully supported | Saved assembly contains packed FMA for every RL case. This does not give V the same microkernel dataflow. |
| Choose SIMD width / lane grouping / instruction schedule | LLVM target lowering after V | Automatically performed during compiler lowering | No direct ISA-width action. RL f32 arithmetic uses YMM256, f64 uses ZMM512; replay-selected BLIS kernels use YMM256. Wider instructions do not establish greater performance. |
| Scalarize/unroll fixed vector-tile dimensions | Vector-to-outerproduct lowering, LLVM optimization | Automatically performed during compiler lowering | Saved bufferized IR expands M×K outer products. No explicit U action or direct control over BLIS's K-unroll factor 4 / GEMV N-vector unroll 2. |
| FMA contraction and register allocation | LLVM lowering/code generation | Automatically performed during compiler lowering | Packed FMA verified in saved JIT and replay-selected BLIS leaf disassembly. Register retention across the entire BLIS KC block is not guaranteed by V. |
| Pack A/B into kernel-specific contiguous panels | None | Not supported | Native GEMM has real packed objects and a packing leaf; SUP flags are zero in all captured calls. Generic bufferization is not BLIS-style packing. |
| Dedicated GEMV/SUP/native dispatch | None | Not supported | All three paths are observed, with two different SUP drivers; no learned algorithm/library-call selection. |
| Handle non-divisible tile tails / dedicated edge kernels | No corresponding tile action | Not supported | BLIS handles M=197 with 6-row blocks and a 5-row edge; the policy instead chooses M=1. Current T masks avoid tails. |
| Parallelize independent output dimensions | TP | Partially supported / parameter-restricted | TP provides forall tiling, but BLIS's thread factors and topology are not learned parameters. Both measured methods use **one thread**, and no TP was selected. |
| Producer fusion (RL capability; absent from these BLIS calls) | TPF | Fully supported when a producer exists | This cohort has no producer. BLIS GEMM packing is not equivalent to producer fusion. |
| Software pipelining, prefetch distance, hand-written microkernels | None (some instruction scheduling is automatic) | Not supported as an explicit action | No direct prefetch/pipeline/assembly-kernel action. Presence or absence of such knobs is not evidence that they cause a timing difference. |

BLIS's row-major CBLAS adapter swaps M/N and A/B before its column-major BLAS
entry; SUP/native drivers can transpose the operation back for their storage
preference. This is a **view/dispatch adaptation**, not a physical tensor
transpose or a selected RL I action. All comparison dimensions and tiles below
refer to the original `A[M,K] @ B[K,N] + C[M,N]` axes.

## Common notation

`I(M,K,N)` is logical order. `T(M=...,N=...,K=...)` always names original axes,
unlike raw RL positional arguments. `X/b` in a hierarchy means an outer loop
over axis X with step b. `V[...]` is the inner vector computation. Zero means
no tile, never a zero-size matrix. Cache caps and **observed panel lengths**
are separate; clipped whole-dimension panels do not create another effective
partition. A BLIS register output tile is distinct from its KC reduction span.

The BLIS equivalent sequence is a **conceptual reconstruction** using I,
cache/register blocking, V, packing and unrolling notation. It is not a logged
compiler-transform sequence or a legal, directly replayable RL action string.
The adjacent hierarchy describes its actual source loop structure on the
runtime-observed path. No per-matrix cache-block autotuning is inferred.

Pinned BLIS sources: {link(BLIS_SOURCE/'frame/3/bli_l3_sup_var1n2m.c', output)},
{link(BLIS_SOURCE/'frame/3/gemm/bli_gemm_cntl.c', output)},
{link(BLIS_SOURCE/'frame/2/gemv/bli_gemv_unf_var2.c', output)},
{link(BLIS_SOURCE/'kernels/zen/1f/bli_axpyf_zen_int_5.c', output)}.
'''
    (output/'ACTION_SPACE.md').write_text(text)


def write_comparisons(output, rows, metadata):
    lines = ['# Side-by-side schedules for every evaluated benchmark', '',
             'Use [ACTION_SPACE.md](ACTION_SPACE.md) for action meanings, restrictions and common notation. '
             'All dimensions refer to original MLIR axes. Speedup = original MLIR / method, '
             'aggregated as median of three paired per-trial ratios. Higher is better.', '',
             '**Observed:** RL choices/application logs and saved code; BLIS function entries and arguments '
             'during an untimed diagnostic replay. **Reconstructed:** BLIS equivalent transformations and '
             'source loop hierarchy. Replay dispatch is not a retrospective trace of the original timed calls.', '',
             '| Benchmark | M × N × K | RL speedup | BLIS speedup | BLIS replay path |',
             '| --- | --- | ---: | ---: | --- |']
    for row in rows:
        anchor = row['id'].replace('_','-')
        speed = lambda method: f"{row[method+'_speedup']:.3f}×" if row['included'] else 'Excluded'
        lines.append(f"| [{row['benchmark']}](#{anchor}) | {row['M']} × {row['N']} × {row['K']} | {speed('rl')} | {speed('blis')} | {row['blis_path']} / {row['blis_variant']} |")
    for row in rows:
        anchor = row['id'].replace('_','-')
        stage, artifacts = Path(row['schedule_path']), Path(row['artifacts_path'])
        primary = row['blis_kernel_arguments'][0]
        kspan = primary.get('k', primary.get('fused_k'))
        sequence = ' → '.join(row['rl_sequence'].split(' → '))
        vector = ', '.join(map(str,row['rl_packed_fma_widths'])) + ' bit packed FMA'
        bvector = ', '.join(map(str,row['blis_packed_fma_widths'])) + ' bit packed FMA sites in selected kernels'
        params = '; '.join(f"{a['actual']}: params={compact(a['parameters'])}" for a in row['rl_actions'])
        decisions = ' → '.join(a['action']+(' (incomplete)' if not a['ready'] else '') for a in row['rl_decisions'])
        edges = ', '.join(row['blis_kernels'][1:]) or 'No additional computational leaf captured'
        packing = ('A and B packed; observed first macro-panel layouts: `'+compact(row['blis_pack_layout'])+'`') if row['blis_packing'] else 'No A/B packing; SUP flags and wrapper arguments are zero' if row['blis_path']=='SUP' else 'No packing on the observed GEMV path'
        lines += ['', f'<a id="{anchor}"></a>', '', f"## {row['benchmark']} ({row['dataset']})", '',
                  f"`M={row['M']}, N={row['N']}, K={row['K']}`, {row['dtype']}, row-major, `C_out=A@B+C_in`.", '',
                  '| Feature | MLIR-RL | BLIS |', '| --- | --- | --- |']
        pairs = [
            ('Speedup vs original MLIR', f"{row['rl_speedup']:.6f}×" if row['included'] else 'Excluded: original campaign failed', f"{row['blis_speedup']:.6f}×" if row['included'] else 'Excluded: original campaign failed'),
            ('Complete transformation sequence', f'`{sequence}`', f"Conceptual: `{row['blis_equivalent']}`"),
            ('Exact RL action parameters', f'`{params}`; V has no learned parameter; extras vectorized=true, requires_transpose=false, requires_decompose=false, decompose_tile_sizes=[]', 'No RL actions are selected by BLIS'),
            ('Policy decision order', f'`{decisions}`', f"Observed driver: `{row['blis_variant']}`"),
            ('Loop hierarchy (outer → inner)', f"`{row['rl_hierarchy']}` (scheduled/bufferized MLIR; LLVM may reorder)", f"`{row['blis_hierarchy']}` (source reconstruction on observed path)"),
            ('Tile levels / cache caps in original M,N,K', f"One T level: `{compact(row['rl_tiles'])}`; no separate cache level", f"`{compact(row['blis_cache_caps'])}`; empty means GEMV has no GEMM cache hierarchy"),
            ('Actual panel lengths / loop bounds', f"Saved IR outer loops: `{compact(row['rl_ir_loops'])}`", f"Observed `{compact(row['blis_observed_panels'])}`; these are actual clipped lengths, not context defaults"),
            ('Output register/vector block (M,N)', f"`{compact(row['rl_register_tile'])}` vector output tile; physical register allocation is compiler chosen", f"`{compact(row['blis_register_tile'])}`; GEMV denotes two output vectors, GEMM denotes kernel register tile"),
            ('Reduction span', f"K tile {row['rl_tile_K']}; output vector loads/stores in the tiled bufferized body", f"First observed leaf spans K={kspan}; GEMM kernel accumulates its KC span; GEMV fuses 5 columns"),
            ('Vectorization / machine arithmetic', vector, bvector),
            ('Parallelization', f"One thread; TP not selected; parallel IR present={row['rl_parallel']}", 'One requested/reported BLIS thread'),
            ('Memory packing', 'No packing action or intermediate written buffer in saved bufferized IR', packing),
            ('Loop unrolling', f"{row['rl_unrolling']}; {row['rl_outerproduct_sites']} static outerproduct sites", row['blis_unrolling']),
            ('Edge handling', 'T uses proper divisors; no tile remainders', f"{row['blis_edge_notes']}; additional leaves: `{edges}`; macro-panel remainders listed above"),
            ('Actual computational leaf entries', 'Vectorized compiled MatMul (saved JIT)', '`'+'`, `'.join(row['blis_kernels'])+'`'),
            ('Exact observed BLIS kernel arguments', 'See RL parameters and saved IR', f"`{compact(row['blis_kernel_arguments'])}`"),
        ]
        lines += [f'| {feature} | {rl} | {blis} |' for feature,rl,blis in pairs]
        if row['included']:
            values = row['paired_blis_to_rl_time_ratios']
            lines += ['', f"Saved RL/BLIS speedup ratio: **{row['rl_to_blis_speedup_ratio']:.4f}** ({row['outcome']}). "
                      f'Within-trial BLIS-time/RL-time ratios: `{compact([round(v,6) for v in values])}`. '
                      'This is a descriptive comparison, not a significance test.']
        else:
            lines += ['', '**No valid speedup is imputed.** The original three-trial oracle campaign failed; '
                      'the single diagnostic fixture passing does not revalidate that campaign. Actions and runtime path remain inspectable.']
        check = row['blis_trace_correctness']
        lines += ['', f"Diagnostic fixture case 0 vs saved original MLIR: passed={check['passed']}, max_abs_error={check['max_abs_error']:.6g}. "
                  'Timing eligibility comes from the original campaign, not this one-case check.', '',
                  'Evidence: ' + ' · '.join(link(stage/name,output) for name in ('schedule.json','applied_actions.json','scheduled.mlir')) +
                  ' · ' + ' · '.join(link(artifacts/name,output) for name in ('bufferized.mlir','lowered.mlir','jit.asm')) +
                  f" · [BLIS trace](blis_trace.json) (case `{row['id']}`).", '']
    (output/'COMPARISONS.md').write_text('\n'.join(lines)+'\n')


def write_figures(output, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import MaxNLocator, NullFormatter
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.axisbelow':True})
    directory = output/'figures'
    directory.mkdir(exist_ok=True)
    def save(fig, name):
        fig.savefig(directory/name, dpi=300, facecolor='white')
        plt.close(fig)
    fig, axes = plt.subplots(1,3,figsize=(13,4),layout='constrained')
    actions = Counter(a['actual'].split('(')[0] for r in rows for a in r['rl_actions'])
    bars = axes[0].bar(ACTION_SYMBOLS,[actions[s] for s in ACTION_SYMBOLS],color='#009E73')
    axes[0].bar_label(bars,padding=3)
    axes[0].set(title='(a) Applied actions',ylabel='Action count',ylim=(0,24))
    patterns = Counter(' → '.join(r['rl_sequence'].split(' → ')) for r in rows)
    keys = sorted(patterns, key=patterns.get, reverse=True)
    labels = [s.replace('I(0,2,1) → ','').replace(' → V(True)','') for s in keys]
    bars = axes[1].bar(labels,[patterns[s] for s in keys],color='#0072B2')
    axes[1].bar_label(bars,padding=3)
    axes[1].set(title='(b) I → T → V sequences\n(raw T parameters in M,K,N order)',ylim=(0,24))
    orders = Counter(r['rl_loop_order'] for r in rows)
    bars = axes[2].bar(list(orders),list(orders.values()),color='#CC79A7',width=.4)
    axes[2].bar_label(bars,padding=3)
    axes[2].set(title='(c) Interchange orders',ylim=(0,24))
    for ax in axes:
        ax.yaxis.set_major_locator(MaxNLocator(integer=True)); ax.grid(axis='y',alpha=.18)
    fig.suptitle('All 20 evaluated schedules; incomplete pointer decisions are not extra transformations',fontsize=12)
    save(fig,'action_selection.png')

    fig, axes = plt.subplots(1,3,figsize=(13,4.5),layout='constrained')
    for axis, ax in zip('MNK',axes):
        rl = Counter(r[f'rl_tile_{axis}'] for r in rows)
        if axis == 'K':
            blis = Counter(r['blis_kernel_arguments'][0].get('k',r['blis_kernel_arguments'][0].get('fused_k')) for r in rows)
            title = '(c) K: RL tile vs BLIS leaf span'
        else:
            blis = Counter(r['blis_register_tile'][axis] for r in rows)
            title = f'({"a" if axis=="M" else "b"}) {axis}: RL tile vs BLIS output block'
        sizes = sorted(rl.keys()|blis.keys())
        positions = np.arange(len(sizes))
        a = ax.bar(positions-.18,[rl[s] for s in sizes],.36,label='RL',color='#009E73')
        b = ax.bar(positions+.18,[blis[s] for s in sizes],.36,label='BLIS',color='#D55E00')
        ax.bar_label(a,padding=2,labels=[str(rl[s]) if rl[s] else '' for s in sizes])
        ax.bar_label(b,padding=2,labels=[str(blis[s]) if blis[s] else '' for s in sizes])
        ax.set(title=title,xticks=positions,xticklabels=['0\nuntiled' if s==0 else str(s) for s in sizes],ylim=(0,24),ylabel='Benchmark count')
        ax.grid(axis='y',alpha=.18); ax.yaxis.set_major_locator(MaxNLocator(integer=True)); ax.legend(frameon=False)
    fig.suptitle('Original M,N,K axes — BLIS GEMV output block = 2×8 f32; GEMM = register tile\nK spans are not equivalent cache parameters; all 20 schedule records included',fontsize=11)
    save(fig,'parameter_distributions.png')

    valid = sorted((r for r in rows if r['included']),key=lambda r:r['rl_to_blis_speedup_ratio'])
    fig = plt.figure(figsize=(14,9.5),layout='constrained')
    grid = fig.add_gridspec(2,2,width_ratios=[1.3,1])
    ax = fig.add_subplot(grid[:,0])
    ys = np.arange(len(valid))
    ax.barh(ys+.17,[r['rl_speedup'] for r in valid],height=.32,color='#009E73',label='RL')
    ax.barh(ys-.17,[r['blis_speedup'] for r in valid],height=.32,color='#D55E00',label='BLIS')
    ax.set(yticks=ys,yticklabels=[r['benchmark'].removesuffix('.mlir') for r in valid],
           xlabel='Speedup vs original MLIR (higher is better)',title='(a) All valid speedups, sorted by RL/BLIS ratio')
    ax.legend(frameon=False); ax.grid(axis='x',alpha=.18); ax.tick_params(axis='y',labelsize=8)
    ax = fig.add_subplot(grid[0,1])
    styles = {'gemv_unf_var2':('o','#0072B2'),'var2m':('s','#E69F00'),'var1n':('^','#CC79A7'),'gemm_ker_var2':('D','#D55E00')}
    for name,(marker,color) in styles.items():
        group = [r for r in valid if r['blis_variant']==name]
        ax.scatter([r['K'] for r in group],[r['rl_to_blis_speedup_ratio'] for r in group],marker=marker,color=color,label=name,s=48,alpha=.8)
    for r in valid:
        if r['outcome']=='RL faster':
            ax.annotate(r['benchmark'].replace('_matmul_','_').removesuffix('.mlir'),(r['K'],r['rl_to_blis_speedup_ratio']),xytext=(6,7),textcoords='offset points',fontsize=8)
    ax.set(xscale='log',xlabel='K (reduction extent)',ylabel='RL speedup / BLIS speedup',title='(b) Relative speedup by observed BLIS path')
    ax.set_xticks([128,256,512,1024,2048,4096],labels=['128','256','512','1024','2048','4096'])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis='x',labelsize=8)
    ax.axhline(1,color='.35',ls='--'); ax.legend(frameon=False,fontsize=8); ax.grid(alpha=.15)
    ax = fig.add_subplot(grid[1,1])
    for index,(tile,label) in enumerate([(0,'M untiled\nN8,K4'),(1,'M1\nN8,K4'),(4,'M4\nN8,K4')]):
        group = [r for r in valid if r['rl_tile_M']==tile]
        jitter = np.linspace(-.12,.12,len(group)) if len(group)>1 else np.array([0.])
        ax.scatter(index+jitter,[r['rl_to_blis_speedup_ratio'] for r in group],color='#009E73',s=40,alpha=.8)
        ax.text(index,.31,f'n={len(group)}',ha='center',fontsize=9)
    ax.set(xticks=range(3),xticklabels=['M untiled\nN8,K4','M1\nN8,K4','M4\nN8,K4'],ylabel='RL speedup / BLIS speedup',
           title='(c) Same N/K parameters, different outcomes',ylim=(.28,1.7),xlim=(-.45,2.45))
    ax.axhline(1,color='.35',ls='--'); ax.grid(axis='y',alpha=.15)
    fig.suptitle('19 valid benchmarks; failed VGG excluded. Ratios >1 favor RL. Descriptive observations only.',fontsize=12)
    save(fig,'schedules_vs_speedup.png')


def write_report(output, rows, metadata):
    valid = [r for r in rows if r['included']]
    trace = metadata['trace']
    action_counts = Counter(a['actual'].split('(')[0] for r in rows for a in r['rl_actions'])
    sequences = Counter(r['rl_sequence'] for r in rows)
    paths = Counter(r['blis_variant'] for r in rows)
    wins = [r for r in valid if r['outcome']=='RL faster']
    low = min(valid,key=lambda r:r['rl_to_blis_speedup_ratio'])
    gm = {m:geomean(r[m+'_speedup'] for r in valid) for m in ('rl','blis')}
    lines = ['# MLIR-RL and BLIS: action and schedule comparison', '',
             'Start with [ACTION_SPACE.md](ACTION_SPACE.md) for the complete action set and mapping table; '
             'then [COMPARISONS.md](COMPARISONS.md) for all 20 side-by-side benchmark schedules. '
             '[schedules.csv](schedules.csv) contains the unified machine-readable records.', '',
             '## Scope and evidence', '',
             '**20 benchmark schedules, 19 valid speedup comparisons, 14 distinct valid '
             'dimension/dtype/layout workloads.** Duplicate kernels from different model families '
             'retain their identities; they are not independent workload samples. '
             '`vgg16_matmul_0.mlir` retains its schedule and BLIS path, with blank speedups '
             'because the original oracle campaign failed correctness checks.', '',
             'The V6 policy actions, frozen experiment config, schedule application records and saved '
             'scheduled/bufferized/lowered MLIR plus JIT assembly are read directly. '
             'The evaluation campaign identifies V5 as the replay/compiler executor. '
             'All saved source/scheduled-MLIR hashes and measurement identities are checked.', '',
             f"BLIS binary SHA-256: `{trace['library_sha256']}`. An untimed diagnostic call for **each benchmark** "
             f"ran on `{trace['hostname']}`, `{trace['cpu_model']}`, affinity `{trace['cpu_affinity']}`, threads=1, "
             'using case 0 from that benchmark’s exact saved fixture. All 20 replay outputs passed '
             'the one-case original-MLIR check. This does not override the failed three-case VGG campaign.', '',
             '**Verified runtime evidence:** debugger breakpoints at original BLIS function entries '
             'capture actual driver/kernel identities and arguments, packed operand dimensions/strides, '
             'and SUP packing flags/panel dimensions. The optimized shared library is not rebuilt or patched '
             'on disk. GDB temporarily inserts normal in-memory breakpoints. Macro/panel entries '
             'are captured up to 256 per function (all cases remain below the cap); computational leaves '
             'capture their first entry, plus the GEMV K-tail call. Entry counts are not complete kernel-call frequencies.', '',
             '**Source reconstruction:** loop hierarchy, driver meaning, register tile, K-unroll factor '
             'and conceptual compiler-equivalent sequence are reconstructed from the pinned implementation '
             'of the observed path. Queried context caps are accompanied by runtime-observed clipped panel lengths. '
             'These are not separately observed compiler transformations or per-benchmark autotuning.', '',
             '**Historical limitation:** original timed calls had no dispatch trace. The diagnostic replay '
             'uses the same binary, CPU model, precision, strides, dimensions, alpha/beta, inputs and thread count, '
             'with BLIS environment overrides cleared. It directly establishes the effective replay path, '
             'not a retrospective proof of every historical call. The original host-latency speedups '
             'are unchanged; debugger execution times are never used as performance measurements.', '',
             '## Selected actions and parameters', '',
             '| Action | Applied count (all 20) | Schedules containing it | Interpretation |',
             '| --- | ---: | ---: | --- |']
    for symbol in ACTION_SYMBOLS:
        count = action_counts[symbol]
        note = {'NT':'Available terminal alternative; never selected', 'T':'One tiling level in every schedule',
                'TP':'Available before T; never selected; measured execution is single-thread',
                'TPF':'Unavailable here: no producer', 'I':'Required first stage; same permutation everywhere',
                'V':'Terminal vectorization, successfully applied everywhere'}[symbol]
        lines.append(f'| {symbol} | {count} | {count}/20 | {note} |')
    lines += ['', f"There are **{sum(action_counts.values())} applied transformations**, versus "
              f"**{sum(len(r['rl_decisions']) for r in rows)} policy decisions**: three pointer choices complete each I. "
              'The abstract sequence **I → T → V occurs 20/20 times**; consecutive pairs I→T and T→V '
              'each occur 20 times. I+T, T+V and I+V combinations each appear in all schedules.', '',
              '| Exact ordered sequence | Count | Original-axis tile (M,N,K) |', '| --- | ---: | --- |']
    for sequence,count in sequences.most_common():
        sample = next(r for r in rows if r['rl_sequence']==sequence)
        lines.append(f"| `{sequence}` | {count} | `{compact(sample['rl_tiles'][0])}` |")
    lines += ['', '**Interchange:** `(0,2,1)` → `(M,K,N)` in every case. '
              '**N tile:** 8 in 20/20. **K tile:** 4 in 20/20. '
              'M=0 means untiled for all eleven M=1 cases; eight choose M=4; '
              'the M=197 case chooses M=1. Size1 is its only legal positive M tile; '
              'with the selected N8/K4, leaving M untiled would exceed the vector-element limit. No schedule selects a '
              'second legal T level. V sees 32 elements for M=1 and 128 for M=4, '
              'both below its 512-element limit.', '',
              'These observations show little variation in the selected schedules. The fixed order '
              'requires I first and restricts later actions; action counts do not measure unrestricted '
              'policy preferences. TPF’s zero count is structural. TP’s zero count and the missing '
              'second T level do not establish that using either would improve performance.', '',
              '![Action selection](figures/action_selection.png)', '',
              '## Effective BLIS schedules', '',
              '| Observed driver | All / valid cases | Actual blocking in original axes | Packing |',
              '| --- | ---: | --- | --- |',
              f"| GEMV / fused AXPY | {paths['gemv_unf_var2']} / {sum(r['included'] and r['blis_variant']=='gemv_unf_var2' for r in rows)} | K groups of 5, N streamed in 2×8-f32 vectors; K-tail routes to AXPYV | None |",
              f"| SUP var2m | {paths['var2m']} / {paths['var2m']} | N→K→M→N-register→M-register; f32 actual K=128, M=128; f64 K=256×3, M=72+56 | Flags and pack-wrapper arguments zero |",
              f"| SUP var1n | {paths['var1n']} / {paths['var1n']} | M→K→N→M-register→N-register; N panels 144 plus edge; GPT-2 K=512+512, ViT K=512+256 | Flags and pack-wrapper arguments zero |",
              f"| Native GEMM | {paths['gemm_ker_var2']} / {paths['gemm_ker_var2']} | N→K→M→N-register→M-register; K=256, M=72 (21 panels) +24; N=1024 (one outer panel); register 6×8 | A and B packed |", '',
              'SUP var1n uses **NC along M and MC along N**, whereas var2m uses MC along M '
              'and NC along N. Reporting MC/NC names as M/N tiles without following the driver '
              'would reverse their meaning in the GPT-2 and ViT comparisons.', '',
              'Native/SUP output register tiles are **6×8 (f64)** or **6×16 (f32)**. '
              'The policy uses 4×8, 1×8, or a single-row 1×8 vector output tile. '
              'BLIS’s M=6, cache blocks 72/144, KC256/512 and GEMV grouping5 expose '
              'parameter restrictions. N=16 is already legal on power-of-two-shaped workloads '
              'when the vector-element budget permits; N=1000 requires an edge strategy. '
              'A mismatch alone is not proof of an inferior policy decision.', '',
              'BLIS’s GEMM kernels retain their output microtile while reducing across the '
              'KC span and unroll K by4. The saved RL bufferized IR instead reads/writes '
              'output vectors inside K/4 tiling, with straight-line M×K outer-product expansion. '
              'LLVM can retain values and reorder instructions, so this IR observation does not '
              'alone quantify output traffic or final register spills.', '',
              'Every RL JIT contains packed FMA. f32 uses 256-bit packed FMA; f64 uses '
              '512-bit. Observed BLIS kernels contain 256-bit packed FMA and some also contain '
              '128-bit arithmetic paths. Static disassembly proves instruction presence, '
              'not that every instruction site or edge path executes in every call. '
              'No extra parallelism explains this single-thread comparison.', '',
              '![Parameter distributions](figures/parameter_distributions.png)', '',
              'The parameter figure deliberately distinguishes RL tile sizes, BLIS output register/vector '
              'blocks, and first-leaf K spans. GEMV’s 16-output vector group is not a GEMM cache block.', '',
              '## Schedules and observed performance', '',
              '| Benchmark where RL is faster | RL speedup | BLIS speedup | RL/BLIS speedup ratio | Paired BLIS-time/RL-time range |',
              '| --- | ---: | ---: | ---: | ---: |']
    for r in wins:
        ratios = r['paired_blis_to_rl_time_ratios']
        lines.append(f"| {r['benchmark']} | {r['rl_speedup']:.3f}× | {r['blis_speedup']:.3f}× | {r['rl_to_blis_speedup_ratio']:.4f} | {min(ratios):.4f}–{max(ratios):.4f} |")
    lines += ['', f"RL has higher saved speedup in **{len(wins)}/{len(valid)}** valid cases; BLIS in "
              f"**{len(valid)-len(wins)}/{len(valid)}**. Both GPT-2 wins use exactly the same RL "
              'I/T/V parameters as the GAT/GIN and large f64 losses. Both use unpacked '
              'BLIS var1n, but ViT uses that driver too and favors BLIS. Therefore neither '
              'one action sequence nor one driver identifies which approach wins.', '',
              f"The lowest RL/BLIS speedup ratio is **{low['rl_to_blis_speedup_ratio']:.4f}** for "
              f"`{low['benchmark']}` (RL {low['rl_speedup']:.3f}×, BLIS {low['blis_speedup']:.3f}×). "
              'With N8/K4 and terminal V, its M=197 requires the legal M=1 tile, while BLIS handles M-register '
              'blocks of6 and an observed5-row edge. This is a concrete limitation worth isolating; '
              'different blocking, reduction ordering and call overhead remain confounders.', '',
              'K/N selected tile sizes and interchange order are constant, so their correlations '
              'with performance are **undefined**, not zero. M tile groups are tied to geometry '
              '(M=1, prime197, or divisible-by4), making their performance association confounded. '
              'This small, duplicated cohort cannot establish whether training data, PPO, '
              'action masking or the checkpoint caused the uniform decisions.', '',
              '![Schedules and speedups](figures/schedules_vs_speedup.png)', '',
              '## Geometric means', '',
              'All geometric means are recorded here in Markdown, following the project preference. '
              'The same 19 valid entries and original unoptimized MLIR baselines are used for both methods.', '',
              '| Method | Geometric mean speedup |', '| --- | ---: |',
              f"| MLIR-RL | {gm['rl']:.6f}× |",f"| BLIS | {gm['blis']:.6f}× |", '',
              f"Geometric mean of RL/BLIS speedup ratios: **{gm['rl']/gm['blis']:.6f}**. "
              'This file-weighted summary is descriptive and does not change the original '
              '[oracle geometric-mean report](../../oracles/model_1000/GEOMETRIC_MEAN.md).', '',
              '## Hypotheses and controlled checks', '',
              '| Verified difference | Hypothesis, not a causal conclusion | Controlled check before changing the action space |',
              '| --- | --- | --- |',
              '| One T level and K4/N8 everywhere; two T levels and other legal sizes exist | The selected tiling underuses existing choices | Replay existing legal K4/8/16 and selected N8/16 tiles within the 512-element budget; compare one T vs two T levels, with fixed I and V. Keep fixtures, hardware and correctness protocol fixed. |',
              '| BLIS reduces across K128/256/512 per GEMM leaf, versus RL K4 bufferized blocks | More C traffic or limited accumulator lifetime may matter | Inspect final assembly for retained accumulators and stores, then compare legal K spans while holding M/N fixed; measure traffic/counters with reset-only controls. Do not infer DRAM traffic from IR store counts. |',
              '| ViT M197 uses RL M1 vs BLIS M6 with a5-row edge | Divisor-only parameterization may hurt irregular dimensions | First compare legal M1 variants. Then run a separate diagnostic M6 implementation with explicit tail handling, same mathematical outputs; isolate tail cost before proposing an action change. |',
              '| Only the large case packs; eight unpacked SUP cases include both wins and losses | Packing may help the large workload, but cannot explain the whole cohort | For the same kernel, blocking and inputs, compare packed vs unpacked paths and include per-call packing cost. Report amortized packing separately. |',
              '| GPT-2 favors RL under SUP var1n, while ViT favors BLIS under the same driver | Geometry-specific data access, edges and host overhead may interact | Repeat interleaved measurements, compare SUP variants in a separate diagnostic and retain actual kernel/stride traces. gpt2_matmul_2’s ~3.7% aggregate advantage particularly needs repetitions. |',
              '| RL host invocation returns an allocated/copied output; CBLAS updates C in place | Part of a difference may be outside the compute loops | Equalize native call boundaries and output ownership/copy requirements, retaining original host speedups as the primary historical results. Do not mix MLIR internal nanoseconds with BLIS host nanoseconds. |', '',
              'The saved lowered MLIR places output allocation/copy after the second internal '
              'nanoTime call and before returning. Original host latency includes that work; '
              'CBLAS has an in-place output ABI. This is a measurement-boundary observation, '
              'not a quantified explanation of any benchmark’s difference.', '',
              'No policy, action space, reward, training pipeline, schedules or original oracle '
              'measurements were modified. This task adds comparison artifacts and one small '
              'untimed BLIS tracing driver only.', '',
              '## Reproducibility and evidence', '',
              '[blis_trace.json](blis_trace.json) stores actual observed function-entry arguments '
              'and replay correctness. [evidence.json](evidence.json) stores source/artifact fingerprints '
              'and per-selected-kernel static instruction summaries. '
              'All large input fixtures, MLIR and binaries are linked in COMPARISONS.md rather than copied. '
              'The experiment README documents generation and tracing commands.', '']
    grouped = ['## Parameter groups and performance', '',
               'Each row uses only valid original comparisons. All values are geometric means, '
               'recorded in Markdown. Groups differ in shape; these are descriptive associations.', '',
               '| RL tile (M,N,K) | Valid cases | RL speedup | BLIS speedup | RL/BLIS ratio | RL wins |',
               '| --- | ---: | ---: | ---: | ---: | ---: |']
    for tile in (0,1,4):
        group = [r for r in valid if r['rl_tile_M']==tile]
        a,b = (geomean(r[m+'_speedup'] for r in group) for m in ('rl','blis'))
        grouped.append(f'| ({tile},8,4) | {len(group)} | {a:.4f}× | {b:.4f}× | {a/b:.4f} | {sum(r["outcome"]=="RL faster" for r in group)} |')
    grouped += ['', '| Observed BLIS driver | Valid cases | RL speedup | BLIS speedup | RL/BLIS ratio |',
                '| --- | ---: | ---: | ---: | ---: |']
    for driver in paths:
        group = [r for r in valid if r['blis_variant']==driver]
        a,b = (geomean(r[m+'_speedup'] for r in group) for m in ('rl','blis'))
        grouped.append(f'| {driver} | {len(group)} | {a:.4f}× | {b:.4f}× | {a/b:.4f} |')
    position = lines.index('## Geometric means')
    lines[position:position] = grouped + ['']
    (output/'REPORT.md').write_text('\n'.join(lines))


def generate(output, rows, metadata):
    output.mkdir(parents=True,exist_ok=True)
    fields = ['benchmark','dataset','M','N','K','dtype','layout','status','included','baseline_ns',
              'rl_ns','blis_ns','rl_speedup','blis_speedup','rl_to_blis_speedup_ratio','paired_blis_to_rl_time_ratios','outcome',
              'rl_sequence','rl_actions','rl_decisions','rl_loop_order','rl_hierarchy','rl_tiles',
              'rl_tile_M','rl_tile_N','rl_tile_K','rl_ir_loops','rl_vector_shape','rl_register_tile',
              'rl_packed_fma_widths','rl_outerproduct_sites','rl_parallel','rl_packing','rl_unrolling',
              'blis_path','blis_variant','blis_equivalent','blis_hierarchy','blis_cache_caps','blis_observed_panels',
              'blis_register_tile','blis_kernels','blis_kernel_arguments','blis_edge_notes','blis_packed_fma_widths','blis_packing','blis_pack_layout',
              'blis_unrolling','blis_trace_correctness','threads','evidence_scope','schedule_path','artifacts_path']
    with (output/'schedules.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key:compact(row[key]) if isinstance(row[key],(dict,list)) else row[key] for key in fields})
    write_json(output/'evidence.json',metadata['fingerprints'])
    write_action_space(output,metadata)
    write_comparisons(output,rows,metadata)
    write_report(output,rows,metadata)
    write_figures(output,rows)


def blis_schedule(row, trace):
    events = trace['events']
    names = {e['symbol'] for e in events}
    kernels = [e for e in events if e['kind'] in ('sup_kernel', 'native_kernel', 'axpyf', 'axpyv')]
    panels = dict(M=[], N=[], K=[])
    def panel(axis, size):
        if size not in panels[axis]: panels[axis].append(size)
    if any('gemv_unf_var' in name for name in names):
        path = 'GEMV/AXPYF'
        if not kernels:
            raise ValueError('GEMV has no observed computational kernel')
        for e in kernels:
            panel('N', e['m'])
            if e['kind'] == 'axpyf': panel('K', e['fused_k'])
        panel('M', 1)
        register, caps, packing = dict(M=1,N=16), {}, False
        hierarchy = 'K/5 > N/16 > V[N=8] x2; K remainder -> AXPYV'
        equivalent = 'dispatch(GEMV); I(M,K,N); T(M=0,N=16,K=5); V; unroll(N,2 vectors); K-tail handler'
        unrolling = 'N: 2 vectors of 8 f32 = 16 elements; K: fuse 5, tail via AXPYV'
        variant = 'gemv_unf_var2'
    elif any('gemmsup_ref_var' in name for name in names):
        path = 'SUP'
        driver = next(e for e in events if e['kind'] == 'sup_driver')
        variant = driver['symbol'].removeprefix('bli_gemmsup_ref_')
        context = trace['context']['sup']
        var1 = variant == 'var1n'
        caps = dict(M=context['NC' if var1 else 'MC'], N=context['MC' if var1 else 'NC'], K=context['KC'])
        register = dict(M=context['MR'],N=context['NR'])
        wrappers = [e for e in events if e['kind'] == 'pack_sup']
        if not wrappers or not kernels:
            raise ValueError('SUP path lacks panel/kernel arguments')
        packing = bool(driver['pack_a'] or driver['pack_b'] or any(e['pack'] for e in wrappers))
        for e in wrappers:
            # var1n uses NC along M and MC along N. Buffer-role names swap too.
            axis = ('M' if var1 else 'N') if e['buffer_type'] == 262144 else ('N' if var1 else 'M')
            panel(axis, e['m']); panel('K', e['k'])
        macro_order = ['M','K','N'] if var1 else ['N','K','M']
        micro_order = ['M','N'] if var1 else ['N','M']
        hierarchy = ' > '.join([f'{a}/{caps[a]}' for a in macro_order] + [f'{a}/{register[a]}' for a in micro_order] + ['K (unroll 4)', 'V[N]'])
        equivalent = ('I(' + ','.join(macro_order) + '); cache-block(' + ','.join(f'{a}={caps[a]}' for a in 'MNK') +
                      '); register-block(M=' + str(register['M']) + ',N=' + str(register['N']) + '); V; unroll(K,4); edge kernels')
        unrolling = 'K: 4 iterations per assembly loop; remainder loop'
    elif 'bli_gemm_ker_var2' in names:
        path = 'native GEMM'
        variant = 'gemm_ker_var2'
        macros = [e for e in events if e['kind'] == 'macro']
        context = trace['context']['native']
        caps = dict(M=context['MC'],N=context['NC'],K=context['KC'])
        register = dict(M=macros[0]['MR'], N=macros[0]['NR'])
        for e in macros:
            panel('M', e['c']['dims'][0]); panel('N', e['c']['dims'][1]); panel('K', e['a']['dims'][1])
        packing = all(e['a']['pd'] > 0 and e['b']['pd'] > 0 for e in macros) and any('packm_haswell' in n for n in names)
        if not packing or not kernels:
            raise ValueError('Native GEMM lacks packed operands and leaf-kernel evidence')
        hierarchy = ' > '.join([f'N/{caps["N"]}',f'K/{caps["K"]}','pack B',f'M/{caps["M"]}','pack A',
                                f'N/{register["N"]}',f'M/{register["M"]}','K (unroll 4)','V[N]'])
        equivalent = ('I(N,K,M); cache-block(' + ','.join(f'{a}={caps[a]}' for a in 'MNK') +
                      '); pack(B outside M,A inside M); register-block(M=' + str(register['M']) + ',N=' + str(register['N']) + '); V; unroll(K,4)')
        unrolling = 'K: 4 iterations per assembly loop; remainder loop'
    else:
        raise ValueError('BLIS execution path has no positive runtime evidence')
    edges = (f"K remainder {row['K']%5} via AXPYV; N remainder {row['N']%16} after 16-output groups"
             if path == 'GEMV/AXPYF' else
             f"M remainder {row['M']%register['M']} modulo MR={register['M']}; "
             f"N remainder {row['N']%register['N']} modulo NR={register['N']}; K remainder modulo unroll4={row['K']%4}")
    pack_layout = {axis:next(e for e in events if e['kind']=='macro')[operand]
                   for axis,operand in [('A','a'),('B','b')]} if path=='native GEMM' else {}
    return dict(path=path, variant=variant, cache_caps=caps, panels=panels, pack_layout=pack_layout,
                register_tile=register, packing=packing, hierarchy=hierarchy,
                equivalent=equivalent, unrolling=unrolling,
                kernels=list(dict.fromkeys(e['symbol'] for e in kernels)), kernel_arguments=kernels,
                edge_notes=edges,
                evidence='Function entries/arguments observed in diagnostic replay; hierarchy reconstructed from that path in pinned source')


# GDB runs this embedded Python only after the CBLAS driver has loaded libblis.
# The saved optimized library has ELF symbols but no debug types. The tiny driver
# supplies matching installed-header types. Arguments are read at function ENTRY
# under the x86-64 SysV ABI, before optimized prologues change the registers.
GDB_SCRIPT = r'''
import gdb, json
events = []
def val(s): return int(gdb.parse_and_eval(s))
def reg(s): return val('$'+s)
def arg(i):
    return reg(['rdi','rsi','rdx','rcx','r8','r9'][i]) if i < 6 else val('*(unsigned long*)($rsp+%d)' % (8*(i-5)))
def obj(p):
    x = gdb.parse_and_eval('(obj_t*)%d' % p).dereference()
    d = {k: int(x[k]) for k in ['info','rs','cs','pd','ps']}
    d['dims'] = [int(x['dim'][i]) for i in range(2)]
    return d
class Capture(gdb.Breakpoint):
    def __init__(self, name, kind, limit=1, condition=None):
        super(Capture,self).__init__('*'+name, internal=True)
        self.name, self.kind, self.limit, self.filter = name, kind, limit, condition
        if condition: self.condition = condition
    def stop(self):
        try:
            if self.filter and not val(self.filter): return False
            e = dict(symbol=self.name, capture='entry', kind=self.kind)
            if self.kind == 'macro':
                e.update(a=obj(arg(0)), b=obj(arg(1)), c=obj(arg(2)))
                c = gdb.parse_and_eval('(gemm_var_cntl_t*)%d' % arg(4)).dereference()
                e['MR'], e['NR'] = int(c['mr']), int(c['nr'])
            elif self.kind == 'sup_driver':
                e.update(trans=arg(0), a=obj(arg(2)), b=obj(arg(3)), c=obj(arg(5)))
                r = gdb.parse_and_eval('(rntm_t*)%d' % arg(8)).dereference()
                e.update(pack_a=int(r['pack_a']), pack_b=int(r['pack_b']))
            elif self.kind == 'pack_sup':
                e.update(pack=arg(0), buffer_type=arg(1), m=arg(4), k=arg(5), panel=arg(6))
            elif self.kind == 'native_kernel':
                e.update(m=arg(0), n=arg(1), k=arg(2))
            elif self.kind == 'sup_kernel':
                e.update(m=arg(2), n=arg(3), k=arg(4), rs_c=arg(14), cs_c=arg(15))
            elif self.kind == 'gemv':
                e.update(trans=arg(0), m=arg(2), n=arg(3))
            elif self.kind == 'axpyf':
                e.update(m=arg(2), fused_k=arg(3), inca=arg(6), lda=arg(7))
            elif self.kind == 'axpyv':
                e.update(m=arg(1), incx=arg(4), incy=arg(6))
            events.append(e)
            self.limit -= 1
            if self.limit == 0: self.enabled = False
        except Exception as exc:
            events.append(dict(symbol=self.name,error=str(exc)))
            self.enabled = False
        return False
gdb.execute('set pagination off')
gdb.execute('set confirm off')
gdb.execute('set print thread-events off')
gdb.execute('break trace_begin')
gdb.execute('run')
symbols = json.loads(SYMBOLS)
for name in symbols:
    if name == 'bli_gemm_ker_var2': Capture(name, 'macro', 256)
    elif name in ('bli_gemmsup_ref_var1n','bli_gemmsup_ref_var2m'): Capture(name,'sup_driver')
    elif name == 'bli_packm_sup': Capture(name,'pack_sup',256)
    elif re.match(r'bli_[sd]gemm_haswell_asm_',name): Capture(name,'native_kernel')
    elif re.match(r'bli_[sd]gemmsup_',name): Capture(name,'sup_kernel')
    elif re.match(r'bli_[sd]gemv_unf_var',name): Capture(name,'gemv')
    elif name == 'bli_saxpyf_zen_int_5':
        Capture(name,'axpyf')
        Capture(name,'axpyf',condition='$rcx != 5')
    elif re.match(r'bli_[sd]axpyv_zen',name): Capture(name,'axpyv')
    elif re.match(r'bli_[sd]packm_haswell',name): Capture(name,'leaf')
gdb.execute('continue')
with open(OUTPUT,'w') as stream: json.dump(events,stream,indent=2)
'''


def run_traces(rows, campaign, output, gdb):
    """One untimed CBLAS call per benchmark; existing speedups are read only."""
    import numpy as np
    library = Path(campaign['libraries']['blis']['path'])
    if digest(library) != campaign['libraries']['blis']['sha256']:
        raise ValueError('BLIS binary differs from measured oracle')
    if cpu_model() != campaign['cpu_model']:
        raise ValueError('Trace requires the measured CPU model')
    nm = subprocess.check_output(['nm', '-S', str(library)], text=True)
    symbols = [line.split()[-1] for line in nm.splitlines() if re.search(
        r'\bbli_(gemm_ker_var2|gemmsup_ref_var[12][nm]|packm_sup|[sd]gemm_haswell_asm_\w+|'
        r'[sd]gemmsup_\w+|[sd]gemv_unf_var[12]|saxpyf_zen_int_5|[sd]axpyv_zen\w+|[sd]packm_haswell_\w+)$', line)]
    compiler = Path('/home/ab13817/.conda/envs/mlir/bin/x86_64-conda-linux-gnu-gcc')
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', BLIS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    for key in list(env):
        if key.startswith('BLIS_') and key != 'BLIS_NUM_THREADS': env.pop(key)
    evidence = dict(library_sha256=digest(library), driver_sha256=digest(HERE / 'trace_blis.c'),
                    cpu_model=cpu_model(), hostname=socket.gethostname(),
                    cpu_affinity=[min(os.sched_getaffinity(0))], threads=1,
                    gdb_script_sha256=hashlib.sha256(GDB_SCRIPT.encode()).hexdigest(),
                    header_sha256=digest(HERE/'deps/blis/include/blis/blis.h'),
                    source_commit=subprocess.check_output(['git','-C',str(BLIS_SOURCE),'rev-parse','HEAD'],text=True).strip(),
                    scope='Untimed one-call replay of saved fixture case 0; historical dispatch was not traced.', cases={})
    with tempfile.TemporaryDirectory(prefix='matmul_schedule_') as temporary:
        temp = Path(temporary)
        executable = temp / 'trace_blis'
        subprocess.run([str(compiler), '-g', '-gdwarf-4', '-O0', '-fno-eliminate-unused-debug-types',
                        str(HERE / 'trace_blis.c'), '-I', str(HERE / 'deps/blis/include/blis'),
                        str(library), '-lm', '-Wl,-rpath,'+str(library.parent), '-o', str(executable)], check=True)
        for row in rows:
            identity = f"{Path(row['benchmark']).stem}__{row['dataset']}"
            fixture = Path(campaign['evaluation']) / 'fixtures' / identity
            if digest(fixture / 'inputs.npz') != row['fixture_sha256']:
                raise ValueError(f'Fixture changed: {identity}')
            with np.load(fixture / 'inputs.npz') as inputs, (temp / 'input.bin').open('wb') as stream:
                for i in range(3): inputs[f'case_0_a{i}'].tofile(stream)
            raw = temp / f'{identity}.json'
            script = ('import re\nSYMBOLS = '+repr(json.dumps(symbols))+'\nOUTPUT = '+repr(str(raw))+'\n'+GDB_SCRIPT)
            (temp / 'capture.py').write_text(script)
            args = [str(gdb), '-nx', '-q', '-batch', '-x', str(temp/'capture.py'), '--args', str(executable),
                    str(8 if row['dtype'] == 'float64' else 4), *[str(row[k]) for k in 'MNK'],
                    str(temp/'input.bin'), str(temp/'output.bin')]
            def pin(): os.sched_setaffinity(0, evidence['cpu_affinity'])
            process = subprocess.run(args, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     timeout=180, preexec_fn=pin)
            if process.returncode or not raw.is_file() or 'exited normally' not in process.stdout:
                raise RuntimeError(process.stdout[-5000:])
            events = json.loads(raw.read_text())
            if not events or any('error' in e for e in events) or any(
                    sum(e['kind']==kind for e in events)>=256 for kind in ('macro','pack_sup')):
                raise RuntimeError(f'{identity}: {events}\n{process.stdout[-3000:]}')
            context = json.loads(next(line for line in process.stdout.splitlines() if line.startswith('{"native":')))
            if context['threads'] != 1:
                raise ValueError('BLIS trace thread count differs from evaluation')
            c = np.fromfile(temp/'output.bin', dtype=row['dtype']).reshape(row['M'], row['N'])
            baseline = Path(row['baseline_outputs'])
            with np.load(baseline) as reference:
                ref = reference['case_0_out_0']
                passed = bool(np.isfinite(c).all() and np.allclose(c, ref, rtol=campaign['rtol'], atol=campaign['atol']))
                max_error = float(np.max(np.abs(c-ref)))
            evidence['cases'][identity] = dict(context=context, events=events, correctness=dict(passed=passed,max_abs_error=max_error),
                                                fixture_sha256=row['fixture_sha256'])
            write_json(output, evidence)
            print(f'Traced {identity}: {len(events)} observations; original-MLIR check={passed}', flush=True)
    return evidence


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--oracles', type=Path, default=HERE / 'results/oracles/model_1000')
    parser.add_argument('--output', type=Path, default=HERE / 'results/schedule_comparison/model_1000')
    parser.add_argument('--trace-blis', action='store_true', help='Capture one untimed call per benchmark before generating reports')
    parser.add_argument('--gdb', type=Path, default=Path(shutil.which('gdb') or '/usr/libexec/gdb'))
    args = parser.parse_args()
    args.oracles, args.output = args.oracles.resolve(), args.output.resolve()
    if not args.output.is_relative_to(HERE) or args.output.is_relative_to(args.oracles):
        parser.error('Comparison output must be inside this experiment, outside original oracle results')
    rows, campaign, raw_hash = load_results(args.oracles)
    for row in rows:
        identity = f"{Path(row['benchmark']).stem}__{row['dataset']}"
        row['baseline_outputs'] = str(args.oracles / 'benchmarks' / identity / 'trial_1/mlir_baseline/outputs.npz')
    if args.trace_blis:
        run_traces(rows, campaign, args.output / 'blis_trace.json', args.gdb)
    trace_path = args.output/'blis_trace.json'
    if not trace_path.is_file():
        parser.error('BLIS trace missing; run once with --trace-blis on the matching compute CPU')
    rows, metadata, _ = collect(args.oracles, trace_path)
    generate(args.output, rows, metadata)
    print(f'Wrote {len(rows)} schedules and {sum(r["included"] for r in rows)} valid speedup comparisons to {args.output}')
