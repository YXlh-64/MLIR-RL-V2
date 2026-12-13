#!/usr/bin/env python3
"""Profile execution of one sampled CPU benchmark category at a time.

One worker handles one benchmark/backend/trial at one CPU budget (default 8).
The RL schedule is generated and applied once before execution trials. Each
trial uses five warmups, five timed calls, and a separate CPU/counter window
lasting at least one second AND three complete calls. See README.md for scope.

Results default to this directory; --output selects another root. Dataset files
and the project's training/evaluation scripts are never changed. See README.md for measurement
definitions, supported MLIR forms, backend setup and the artifact contract.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CATEGORIES = ('single_operations', 'multi_operation_blocks', 'full_models')
METHODS = ('mlir_baseline', 'mlir_rl', 'torch_eager', 'torch_inductor', 'tensorflow_xla')
sys.path.insert(0, str(ROOT))
from scripts.utils.benchmark_runtime import (agent_module, write_json, digest,
    load_environment, Progress, prepare, schedule, apply_actions, thread_ticks,
    thread_affinities, PerfCounters, stats, measure, openmp_control, compare,
    OPENMP_CONTROL_SOURCE, compile_openmp_control)
from scripts.utils import benchmark_runtime as runtime


def launch(task, python, timeout, threads):
    task = dict(task, config=dict(task['config']))
    task['config'].setdefault('worker_script', str(Path(__file__).resolve()))
    return runtime.launch(task, python, timeout, threads)


def worker(task):
    callback = None
    if task['mode'] == 'compile':
        from compilation_profiling import compile_benchmark
        callback = compile_benchmark
    return runtime.worker(task, compile_benchmark=callback)

INVENTORY = HERE / 'benchmark_inventory.csv'
SAMPLES = HERE / 'sampled_benchmarks.csv'


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as source:
        reader = csv.DictReader(source)
        return reader.fieldnames, list(reader)


def source_path(row):
    """The inventory uses filenames; never interpret a CSV value as executable code."""
    if Path(row['benchmark']).name != row['benchmark']:
        raise ValueError('benchmark must be a filename, not a path')
    if row['dataset'] not in ('ops_and_blocks', 'mlir_rl_v1_paper', 'full_models'):
        raise ValueError(f"Unknown dataset: {row['dataset']}")
    return ROOT / 'data' / row['dataset'] / row['benchmark']


def affordable(row, max_input_mib):
    """Keep small-kernel samples runnable; full models retain their real limitations.

    This is only a sampling filter, not a claim about peak compilation memory.
    Inspect static tensor types without importing MLIR or loading model weights.
    The runner performs a second, exact ABI/input-memory check before execution.
    """
    if row['category'] == 'full_models':
        return True
    text = source_path(row).read_text()
    match = re.search(r'func\.func @main\((.*?)\)\s*->', text, re.S)
    if not match:
        return False
    inputs = re.findall(r'tensor<([0-9x]+)x(f32|f64|i32|i64)>', match[1])
    sizes = [math.prod(map(int, shape.split('x'))) * (8 if dtype.endswith('64') else 4)
             for shape, dtype in inputs]
    # Very large intermediate tensors occur in the QCD kernels even when their
    # arguments are small. They also need domain-specific index fixtures.
    if row['benchmark'].startswith(('baryon_', 'dibaryon_', 'hexaquark_')):
        return False
    return bool(inputs) and sum(sizes) <= max_input_mib * 1024**2


def choose_samples(rows, per_type=4, seed=2026, max_input_mib=32):
    """Deterministic coverage sampling: one benchmark may cover several op types.

    Cover rare types first, then fill each type's remaining quota. This avoids
    making four separate copies of a mixed-operation block in the sample CSV.
    Exact inventory rows are retained, including their category and JSON fields.
    """
    selected, coverage = [], []
    for category in CATEGORIES:
        candidates = [r for r in rows if r['category'] == category and affordable(r, max_input_mib)]
        types = {t for r in candidates for t in json.loads(r['operation_types'])}
        groups = {t: [r for r in candidates if t in json.loads(r['operation_types'])] for t in types}
        chosen = {}
        # These two small, weight-complete models provide useful full-program
        # controls alongside models whose missing resources must be reported.
        if category == 'full_models':
            chosen.update({(r['dataset'], r['benchmark']): r for r in candidates
                           if r['benchmark'] in ('gin_linalg.mlir', 'gat_linalg.mlir')})
        for op_type in sorted(groups, key=lambda t: (len(groups[t]), t)):
            group = groups[op_type]
            have = sum(op_type in json.loads(r['operation_types']) for r in chosen.values())
            pool = sorted((r for r in group if (r['dataset'], r['benchmark']) not in chosen),
                          key=lambda r: (r['dataset'], r['benchmark']))
            rng = random.Random(f'{seed}:{category}:{op_type}')
            for row in rng.sample(pool, min(max(0, per_type - have), len(pool))):
                chosen[row['dataset'], row['benchmark']] = row
        selected.extend(sorted(chosen.values(), key=lambda r: (r['dataset'], r['benchmark'])))
        for op_type in sorted(groups):
            have = sum(op_type in json.loads(r['operation_types']) for r in chosen.values())
            coverage.append((category, op_type, len(groups[op_type]), have))
    return selected, coverage


def sample_command(args):
    fields, rows = read_csv(args.inventory)
    if args.output.exists():
        raise FileExistsError(f'{args.output} already exists; run commands reuse it without resampling')
    selected, coverage = choose_samples(rows, args.per_type, args.seed, args.max_input_mib)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)
    for category, op_type, available, count in coverage:
        print(f'{category}: {op_type}: {count} selected / {available} eligible'
              + (' (all available; fewer than requested)' if available < args.per_type else ''))
    print('Unique file entries:', dict(Counter(r['category'] for r in selected)))
    print(args.output)


def physical_cpus():
    """Choose one allocated logical CPU per physical core, ordered by NUMA node."""
    from scripts.utils.benchmark_resources import allocated_cpus
    return allocated_cpus()


def check_openmp_command(args):
    """Compile/run a small eight-core control without loading dataset files."""
    cpus = physical_cpus()[:8]
    if len(cpus) != 8:
        raise ValueError('check-openmp requires eight allocated physical cores')
    load_environment()
    output = args.output.resolve()
    if output.is_relative_to((ROOT / 'data').resolve()): raise ValueError('Output must be outside data/')
    output.mkdir(parents=True, exist_ok=True)
    settings = dict(config=str(Path(__file__).resolve()), profiling='openmp_control',
        seed=2026, threads=[8], trials=1, run=str(output))
    register('openmp_control', output, settings, 'running')
    try:
        compile_openmp_control(output, threads=8)
        python = args.python or str(Path(os.environ.get('CONDA_ENV', sys.prefix)) / 'bin/python')
        result = launch(dict(mode='openmp_control', cpus=cpus, config=settings, out=str(output)),
                        python, timeout=120, threads=8)
        passed = result['status'] == 'verified'
        register('openmp_control', output, settings, 'done' if passed else 'failed')
        if passed:
            print(f"OpenMP verified: 8 threads on {cpus}; {result['parallel']['average_busy_cores']:.2f} busy cores; "
                  f"{result['speedup']:.2f}x serial speedup")
        else: print(result.get('reason', 'OpenMP control failed'))
        print(output / 'result.json')
        return 0 if passed else 1
    except Exception:
        register('openmp_control', output, settings, 'failed')
        raise


def collect(output, config):
    """Rebuild compact category summaries and the familiar SCHEDULES.md index."""
    rows, schedules = [], []
    for manifest in sorted((output / 'artifacts').glob('*/*/manifest.json')):
        run = manifest.parent
        spec = json.loads(manifest.read_text())
        schedule_file = run / 'methods/mlir_rl/schedule.json'
        if schedule_file.exists():
            decisions = json.loads(schedule_file.read_text())
            applied_path = schedule_file.with_name('applied_actions.json')
            applied = json.loads(applied_path.read_text()) if applied_path.exists() else []
            links = [f'[Raw decisions]({schedule_file.relative_to(output)})']
            if applied_path.exists(): links.append(f'[Applied actions]({applied_path.relative_to(output)})')
            scheduled = schedule_file.with_name('scheduled.mlir')
            for name in ('dependency_graph.json', 'fusion_report.json', 'schedule_ir_analysis.json'):
                if schedule_file.with_name(name).exists():
                    links.append(f'[{name}]({schedule_file.with_name(name).relative_to(output)})')
            links.append(f'[Applied MLIR]({scheduled.relative_to(output)})' if scheduled.exists()
                         else f'[Schedule did not complete]({schedule_file.with_name("result.json").relative_to(output)})')
            schedules.append(f"<details>\n<summary>{spec['row']['dataset']}/{spec['row']['benchmark']}</summary>\n\n"
                + '\n'.join(f"- {d['operation']}: {d['action']}" for d in decisions if d['ready'])
                + '\n\n' + '\n'.join(f"- Applied: {a['operation']}: {a.get('actual', a['planned'])} — {a['status']}" for a in applied)
                + '\n\n' + ' · '.join(links) + '\n\n</details>\n')
        for threads in config['threads']:
            by_method = {method: [] for method in config['methods']}
            for trial in range(1, config['trials'] + 1):
                paths = {method: run / 'methods' / method / f'threads_{threads}' / f'trial_{trial}' for method in config['methods']}
                results = {method: json.loads((path / 'result.json').read_text())
                           for method, path in paths.items() if (path / 'result.json').exists()}
                baseline, eager = results.get('mlir_baseline', {}), results.get('torch_eager', {})
                reference_ok = (baseline.get('status') == eager.get('status') == 'measured' and
                    compare(paths['mlir_baseline'] / 'outputs.npz', paths['torch_eager'] / 'outputs.npz', spec)['passed'])
                for method, result in results.items():
                    correctness = 'unavailable'
                    if result.get('status') == 'measured':
                        checks = {reference: compare(paths[method] / 'outputs.npz', paths[reference] / 'outputs.npz', spec)
                                  for reference in ('mlir_baseline', 'torch_eager')
                                  if results.get(reference, {}).get('status') == 'measured'}
                        correctness = 'failed' if any(not c['passed'] for c in checks.values()) else (
                            'passed' if reference_ok else 'unverified')
                        result['output_checks'] = checks
                    result['correctness'] = correctness
                    result['validated_speedup'] = (baseline['latency']['median_ns'] / result['latency']['median_ns']
                                                  if correctness == 'passed' else None)
                    write_json(paths[method] / 'result.json', result)
                    by_method[method].append(result)
            for method, results in by_method.items():
                valid = [r for r in results if r.get('status') == 'measured' and r.get('correctness') == 'passed']
                measured = [r for r in results if r.get('status') == 'measured']
                med = lambda values: statistics.median(values) if values else None
                def event(result, name):
                    return next((c['per_call'] for key, c in result['hardware']['counters'].items()
                                 if key.split(':')[0] == name), None)
                events = {name: [event(r, name) for r in measured] for name in (
                    'cycles', 'instructions', 'cache-references', 'cache-misses')}
                schedule_result = run / 'methods/mlir_rl/result.json'
                costs = (json.loads(schedule_result.read_text()).get('compilation', {})
                         if method == 'mlir_rl' and schedule_result.exists() else {})
                def ir_count(stage, key):
                    values = [r.get('code_artifacts', {}).get('static_ir_counts', {}).get(stage, {}).get(key)
                              for r in measured]
                    return med([v for v in values if v is not None])
                rows.append(dict(dataset=spec['row']['dataset'], benchmark=spec['row']['benchmark'],
                    threads=threads, method=method, attempted_trials=len(results), valid_trials=len(valid),
                    median_host_ns=med([r['latency']['median_ns'] for r in measured]),
                    median_valid_host_ns=med([r['latency']['median_ns'] for r in valid]),
                    median_validated_speedup=med([r['validated_speedup'] for r in valid]),
                    trial_min_ns=min([r['latency']['median_ns'] for r in measured], default=None),
                    trial_max_ns=max([r['latency']['median_ns'] for r in measured], default=None),
                    average_busy_cores=med([r['parallel_execution']['average_busy_cores'] for r in measured]),
                    allocated_utilization_percent=med([r['parallel_execution']['allocated_utilization_percent'] for r in measured]),
                    median_profile_calls=med([r['parallel_execution']['profile_calls'] for r in measured]),
                    median_profile_wall_ns=med([r['parallel_execution']['profile_wall_ns'] for r in measured]),
                    cycles_per_profile_call=med([v for v in events['cycles'] if v is not None]),
                    instructions_per_profile_call=med([v for v in events['instructions'] if v is not None]),
                    cache_misses_per_profile_call=med([v for v in events['cache-misses'] if v is not None]),
                    instructions_per_cycle=med([i / c for i, c in zip(events['instructions'], events['cycles'])
                                                if i is not None and c]),
                    cache_miss_rate=med([m / r for m, r in zip(events['cache-misses'], events['cache-references'])
                                         if m is not None and r]),
                    feature_extraction_ns=costs.get('feature_extraction_ns'),
                    policy_inference_ns=costs.get('policy_inference_ns'),
                    schedule_application_ns=costs.get('schedule_application_ns'),
                    median_lowering_ns=med([r['compilation']['mlir_lowering_ns'] for r in measured
                                            if 'mlir_lowering_ns' in r['compilation']]),
                    median_jit_engine_creation_ns=med([r['compilation']['jit_engine_creation_ns'] for r in measured
                                                       if 'jit_engine_creation_ns' in r['compilation']]),
                    median_first_invoke_ns=med([r['compilation']['first_invoke_ns'] for r in measured]),
                    intermediate_tensor_values=ir_count('input', 'intermediate_tensor_result_values'),
                    bufferized_allocation_sites=ir_count('bufferized', 'allocation_sites'),
                    bufferized_intermediate_written_buffers=ir_count('bufferized', 'intermediate_written_buffer_identities'),
                    bufferized_non_returned_allocation_sites=ir_count('bufferized', 'non_returned_allocation_sites'),
                    lowered_heap_allocation_call_sites=ir_count('lowered', 'llvm_heap_allocation_call_sites'),
                    lowered_stack_allocation_sites=ir_count('lowered', 'llvm_stack_allocation_sites'),
                    status=';'.join(sorted({r['status'] for r in results})) or 'not_run',
                    correctness=';'.join(sorted({r['correctness'] for r in results})) or 'unavailable',
                    reason='; '.join(sorted({r['reason'] for r in results if r.get('reason')})),
                    artifacts=str(run.relative_to(output))))
    # Derive relative backend performance at the same thread budget only when
    # both groups passed validation. These are ratios of trial-median aggregates.
    for row in rows:
        peers = {r['method']: r for r in rows if (r['dataset'], r['benchmark'], r['threads']) ==
                 (row['dataset'], row['benchmark'], row['threads'])}
        for reference in ('torch_eager', 'torch_inductor', 'tensorflow_xla'):
            other = peers.get(reference, {})
            row['speedup_vs_' + reference] = (other['median_valid_host_ns'] / row['median_valid_host_ns']
                if row['valid_trials'] and other.get('valid_trials') else None)
    if rows:
        with (output / 'comparison.csv').open('w', newline='') as target:
            writer = csv.DictWriter(target, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_json(output / 'summary.json', dict(rows=rows, settings=config))
    (output / 'SCHEDULES.md').write_text('# Generated V5 schedules\n\n'
        'Planned choices are followed by actual application outcomes. Pointer decisions '
        'remain in schedule.json. Inspect result.json for failures/timeouts.\n\n' + '\n'.join(schedules))
    return rows


def register(category, output, settings, state):
    """Register before launching, as required by the repository's AGENTS.md."""
    path = ROOT / 'experiments.json'
    registry = json.loads(path.read_text())
    profiling = settings.get('profiling', 'execution')
    name = ('openmp_placement_control' if profiling == 'openmp_control' else
        ('compilation_diagnosis_' if profiling == 'compilation' else 'performance_diagnosis_') + category)
    entry = next((r for r in registry['experiments'] if r['name'] == name), None)
    if entry is None:
        entry = dict(name=name)
        registry['experiments'].append(entry)
    entry.update(config=str(Path(settings['config']).relative_to(ROOT)) if Path(settings['config']).is_relative_to(ROOT) else settings['config'],
        results_dir=str(output), mode=profiling + '_profiling', seed=settings['seed'], state=state,
        description=('Eight-thread LLVM OpenMP placement and useful-work control after Torch initialization'
            if profiling == 'openmp_control' else
            f"Five-backend {profiling} profiling; fixed inventory samples; threads={settings['threads']}; "
            f"{settings['trials']} independent trials"))
    write_json(path, registry)


def selected_rows(args):
    """Apply the same CSV-only filters to both profiling entry points.

    A stem, filename or dataset/filename is accepted. Category can be inferred
    for a single workload, but a run always belongs to one logical category.
    """
    _, samples = read_csv(args.samples)
    rows = [r for r in samples if not args.category or r['category'] == args.category]
    if args.op_type:
        kinds = {s if s.startswith('linalg.') else 'linalg.' + s for s in args.op_type}
        rows = [r for r in rows if kinds.intersection(json.loads(r['operation_types']))]
    if args.only:
        def names(row):
            stem = Path(row['benchmark']).stem
            return {row['benchmark'], stem, row['dataset'] + '/' + row['benchmark'], row['dataset'] + '/' + stem}
        rows = [r for r in rows if names(r).intersection(args.only)]
        matched = set().union(*(names(r) for r in rows))
        if set(args.only) - matched:
            raise ValueError('--benchmark contains names outside the selected category/type/sample CSV: ' + ', '.join(sorted(set(args.only) - matched)))
    if not rows: raise ValueError('No sampled benchmarks match this selection')
    categories = {r['category'] for r in rows}
    if len(categories) != 1: raise ValueError('Selection spans categories; specify --category')
    args.category = next(iter(categories))
    return rows


def run_command(args):
    """Shared isolation/resume orchestration; each profiler measures its own work."""
    rows = selected_rows(args)
    compilation = args.profiling == 'compilation'
    if compilation:
        from compilation_profiling import collect_compilation
    collector = collect_compilation if compilation else collect
    cpus = physical_cpus()
    if args.threads > len(cpus):
        raise ValueError(f'Requested {args.threads} threads but only {len(cpus)} allocated physical cores are available')
    for row in rows: print(row['category'], row['dataset'], row['benchmark'], flush=True)
    print('CPU budget:', args.threads, 'threads on', cpus[:args.threads], flush=True)
    if args.dry_run: return 0
    load_environment()
    # Do not resolve executable symlinks: a venv's bin/python may point at the
    # base interpreter, but its *invocation path* selects the venv packages.
    python = Path(os.path.abspath(args.python or (Path(os.environ.get('CONDA_ENV', sys.prefix)) / 'bin/python')))
    tensorflow_python = Path(os.path.abspath(args.tensorflow_python or python))
    output = (args.output / args.category).resolve()
    if output.is_relative_to((ROOT / 'data').resolve()): raise ValueError('Output must be outside data/')
    settings = dict(profiling=args.profiling, python_profile=args.python_profile,
        # Keep the existing campaign/artifact schema, with exactly one budget.
        threads=[args.threads], trials=args.trials, repeats=args.repeats,
        warmup=args.warmup, correctness_cases=args.correctness_cases, seed=args.seed,
        timeout=args.timeout, methods=args.methods, perf=not args.no_perf, profile_seconds=args.profile_seconds,
        profile_repeats=args.profile_repeats, max_input_mib=args.max_input_mib, max_source_mib=args.max_source_mib,
        max_steps=args.max_steps, rtol=args.rtol, atol=args.atol, preprocess=args.preprocess,
        config=str(args.config.resolve()), config_sha256=digest(args.config), checkpoint=str(args.checkpoint.resolve()),
        sample_sha256=digest(args.samples), checkpoint_sha256=digest(args.checkpoint),
        hostname=platform.node(), cpu_budgets={str(args.threads): cpus[:args.threads]},
        python=str(python), tensorflow_python=str(tensorflow_python),
        runner_sha256=digest(__file__), runtime_sha256=digest(runtime.__file__), backend_sha256=digest(ROOT / 'scripts/utils/benchmark_backends.py'),
        compilation_runner_sha256=digest(HERE / 'compilation_profiling.py') if compilation else None)
    output.mkdir(parents=True, exist_ok=True)
    campaign = output / 'campaign.json'
    if campaign.exists() and json.loads(campaign.read_text()) != settings:
        raise ValueError('Campaign settings/source/host/CPU/checkpoint differ; choose a new --output directory')
    write_json(campaign, settings)
    register(args.category, output, settings, 'running')
    try:
        for row in rows:
            run = output / 'artifacts' / row['dataset'] / Path(row['benchmark']).stem
            run.mkdir(parents=True, exist_ok=True)
            spec = dict(settings, row=row, name=Path(row['benchmark']).stem,
                        source=str(source_path(row)), run=str(run))
            cfg = json.loads(Path(settings['config']).read_text())
            spec['implementation'] = cfg.get('implementation', 'rl_autoschedular_v5')
            cfg.update(results_dir=str(run / 'policy_logs'), dask_node_count=0)
            write_json(run / 'policy_config.json', cfg)
            prep_out = run / 'preparation'
            prep_path = prep_out / 'result.json'
            prep = json.loads(prep_path.read_text()) if prep_path.exists() else {}
            if not prep or args.retry_failed and prep.get('status') != 'prepared':
                prep = launch(dict(mode='prepare', config=spec, out=str(prep_out), cpus=cpus[:1]), python, args.timeout, 1)
            if prep.get('status') != 'prepared':
                write_json(run / 'manifest.json', spec)
                print(f"  {row['benchmark']}: preparation {prep.get('status')}: {prep.get('reason')}", flush=True)
                for n in settings['threads']:
                    for trial in range(1, args.trials + 1):
                        for method in args.methods:
                            dest = run / 'methods' / method / f'threads_{n}' / f'trial_{trial}'
                            dest.mkdir(parents=True, exist_ok=True)
                            write_json(dest / 'result.json', dict(status='blocked', correctness='unavailable',
                                reason=prep.get('reason'), last_stage=prep.get('last_stage')))
                collector(output, settings)
                continue
            spec = json.loads((run / 'manifest.json').read_text())
            if spec['source_sha256'] != digest(spec['source']) or spec['inputs_sha256'] != digest(run / 'inputs.npz'):
                raise ValueError('Source or saved inputs changed; choose a new --output directory')
            schedule_out = run / 'methods/mlir_rl'
            schedule_result = {}
            if 'mlir_rl' in args.methods and not compilation:
                path = schedule_out / 'result.json'
                schedule_result = json.loads(path.read_text()) if path.exists() else {}
                if not schedule_result or args.retry_failed and schedule_result.get('status') != 'scheduled':
                    schedule_result = launch(dict(mode='schedule', config=spec, out=str(schedule_out), cpus=cpus[:1]),
                                             python, args.timeout, 1)
            for n in settings['threads']:
                for trial in range(1, args.trials + 1):
                    methods = list(args.methods)
                    random.Random(f"{args.seed}:{row['dataset']}:{row['benchmark']}:{n}:{trial}").shuffle(methods)
                    for method in methods:
                        dest = run / 'methods' / method / f'threads_{n}' / f'trial_{trial}'
                        path = dest / 'result.json'
                        previous = json.loads(path.read_text()) if path.exists() else None
                        if previous and (not args.retry_failed or previous.get('status') == ('compiled' if compilation else 'measured')): continue
                        if not compilation and method == 'mlir_rl' and schedule_result.get('status') != 'scheduled':
                            dest.mkdir(parents=True, exist_ok=True)
                            write_json(path, dict(status='blocked', reason='RL scheduling: ' + schedule_result.get('reason', ''),
                                                 last_stage=schedule_result.get('last_stage')))
                            continue
                        worker_config = dict(spec, threads=n)
                        print(f"  {row['benchmark']} / {n} threads / trial {trial} / {method}", flush=True)
                        result = launch(dict(mode='compile' if compilation else 'measure', config=worker_config,
                            method=method, out=str(dest), cpus=cpus[:n]),
                            tensorflow_python if method == 'tensorflow_xla' else python, args.timeout, n)
                        print('   ', result['status'], result.get('reason', ''), flush=True)
                    collector(output, settings)
        summaries = collector(output, settings)
        requested = {(r['dataset'], r['benchmark']) for r in rows}
        passed = all(r['compiled_trials' if compilation else 'valid_trials'] == args.trials for r in summaries
                     if (r['dataset'], r['benchmark']) in requested)
        register(args.category, output, settings, 'done' if passed else 'failed')
        print(output / ('compilation.csv' if compilation else 'comparison.csv'), flush=True)
        return 0 if passed else 1
    except KeyboardInterrupt:
        register(args.category, output, settings, 'stopped')
        print('Interrupted; completed workers retained. Reuse the same command to resume.', flush=True)
        return 130
    except Exception:
        register(args.category, output, settings, 'failed')
        raise


def doctor_command(args):
    """Check imports and real CPU XLA compilation in separate child processes."""
    load_environment()
    python = args.python or str(Path(os.environ.get('CONDA_ENV', sys.prefix)) / 'bin/python')
    checks = [('MLIR/PyTorch', python, ('numpy', 'torch', 'mlir.ir')),
              ('TensorFlow XLA', args.tensorflow_python or python, ('tensorflow',))]
    budget = min(8, len(physical_cpus()))
    env = dict(os.environ, OMP_NUM_THREADS=str(budget), OPENBLAS_NUM_THREADS=str(budget),
        TF_NUM_INTRAOP_THREADS=str(budget), TF_NUM_INTEROP_THREADS='1', CUDA_VISIBLE_DEVICES='')
    failed = False
    for label, executable, modules in checks:
        code = ('import importlib\n' + '\n'.join(f"m=importlib.import_module({name!r}); print({name!r}, getattr(m,'__version__','available'))" for name in modules))
        if label == 'TensorFlow XLA':
            code += '''
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')
fn = tf.function(lambda x, y: tf.nn.relu(tf.matmul(x, y) + 1), jit_compile=True, autograph=False)
x = tf.constant([[1., 2.], [3., 4.]])
y = tf.eye(2)
assert fn(x, y).numpy().tolist() == [[2., 3.], [4., 5.]]
assert 'HloModule' in fn.experimental_get_compiler_ir(x, y)(stage='optimized_hlo')
print('XLA CPU compilation, execution and correctness: passed')
'''
        result = subprocess.run([executable, '-c', code], env=env, capture_output=True, text=True, timeout=120)
        failed |= result.returncode != 0
        print(label + ':', result.stdout.strip() if result.returncode == 0 else result.stderr[-1500:])
    print('Allocated physical cores:', physical_cpus())
    print('perf:', shutil.which('perf'))
    print('Checkpoint:', args.checkpoint, args.checkpoint.is_file())
    print('AST dumper:', os.environ.get('AST_DUMPER_BIN_PATH'))
    print('No benchmark workers launched.')
    return 1 if failed else 0


def main(profiling='execution'):
    parser = argparse.ArgumentParser(description=f'{profiling.capitalize()} profiling of fixed sampled CPU benchmarks')
    commands = parser.add_subparsers(dest='command', required=True)
    sample = commands.add_parser('sample', help='Create a fixed subset of the inventory; no benchmarks run')
    sample.add_argument('--inventory', type=Path, default=INVENTORY)
    sample.add_argument('--output', type=Path, default=SAMPLES)
    sample.add_argument('--per-type', type=int, choices=(3, 4), default=4)
    sample.add_argument('--seed', type=int, default=2026)
    sample.add_argument('--max-input-mib', type=float, default=32)
    sample.set_defaults(handler=sample_command)
    doctor = commands.add_parser('doctor', help='Check backend imports, allocated CPUs and tools')
    doctor.add_argument('--python')
    doctor.add_argument('--tensorflow-python')
    doctor.add_argument('--checkpoint', type=Path, default=ROOT / 'checkpoints/v5_model_1200.pt')
    doctor.set_defaults(handler=doctor_command)
    control = commands.add_parser('check-openmp', help='Verify useful parallel work on eight allocated physical cores')
    control.add_argument('--python', help='MLIR/PyTorch Python; defaults to .env CONDA_ENV/bin/python')
    control.add_argument('--output', type=Path, default=HERE / 'results/openmp_control')
    control.set_defaults(handler=check_openmp_command)
    run = commands.add_parser('run', help='Run one logical operation category from the fixed sample CSV',
                              formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    run.add_argument('--category', '--operation-category', choices=CATEGORIES,
                     help='Category from sampled CSV; inferred when the selection belongs to one category')
    run.add_argument('--samples', type=Path, default=SAMPLES)
    run.add_argument('--output', type=Path, default=HERE / 'results' / profiling)
    run.add_argument('--benchmark', '--only', dest='only', nargs='+',
                     help='Sampled stem or filename, optionally dataset/name; e.g. resnext50_linalg')
    run.add_argument('--op-type', '--operation-type', nargs='+', help='Contained CSV operation type, e.g. add matmul')
    run.add_argument('--threads', type=int, default=8,
                     help='One CPU budget per campaign; the standard protocol uses eight physical cores')
    run.add_argument('--trials', type=int, default=3)
    if profiling == 'execution':
        run.add_argument('--warmup', type=int, help='Untimed warmup calls after first invocation and correctness')
        run.add_argument('--repeats', type=int, help='Timed calls per worker; their median is the trial latency')
        run.add_argument('--profile-seconds', type=float, help='Minimum wall seconds in the separate CPU/counter window')
        run.add_argument('--profile-repeats', type=int, help='Minimum complete calls in that window; BOTH minima must be met')
        run.add_argument('--no-perf', action='store_true')
    else:
        run.add_argument('--python-profile', action='store_true',
                         help='Also save cProfile Python hotspots; perturbs timing, native compiler internals stay opaque')
    run.add_argument('--correctness-cases', type=int, default=3)
    run.add_argument('--timeout', type=int, default=600, help='Whole worker wall-time cap, including compilation')
    run.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    run.add_argument('--config', type=Path, default=ROOT / 'config/v5/v5_mlir_rl_v1_paper.json')
    run.add_argument('--checkpoint', type=Path, default=ROOT / 'checkpoints/v5_model_1200.pt')
    run.add_argument('--preprocess', choices=('standard', 'none'), default='standard')
    run.add_argument('--max-input-mib', type=float, default=32)
    run.add_argument('--max-source-mib', type=float, default=128)
    run.add_argument('--max-steps', type=int, default=100000)
    run.add_argument('--rtol', type=float, default=1e-4)
    run.add_argument('--atol', type=float, default=1e-5)
    run.add_argument('--seed', type=int, default=2026)
    run.add_argument('--python', help='MLIR/PyTorch Python; defaults to .env CONDA_ENV/bin/python')
    run.add_argument('--tensorflow-python', help='Optional separate TensorFlow environment executable')
    run.add_argument('--dry-run', action='store_true')
    run.add_argument('--retry-failed', action='store_true')
    run.set_defaults(handler=run_command, profiling=profiling, python_profile=False,
        warmup=5, repeats=5, profile_seconds=1, profile_repeats=3, no_perf=False)
    args = parser.parse_args()
    if args.command == 'run':
        if min([args.threads, args.trials, args.repeats, args.correctness_cases, args.timeout, args.profile_repeats]) < 1:
            parser.error('Thread/trial/repeat/case/timeout/profile counts must be positive')
        if args.warmup < 0 or min(args.profile_seconds, args.rtol, args.atol) < 0:
            parser.error('Warmup, profile seconds and tolerances must be nonnegative')
    return args.handler(args)


if __name__ == '__main__':
    if sys.argv[1:] == ['_worker']:
        worker(json.load(sys.stdin))
    else:
        sys.exit(main())
