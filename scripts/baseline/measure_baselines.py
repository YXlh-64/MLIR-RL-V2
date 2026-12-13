#!/usr/bin/env python3
"""Measure every prepared row using the unchanged agent's training protocol."""
import argparse
import json
import os
from pathlib import Path
import resource
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.utils.benchmark_data import (TRAINING_PROTOCOL, RESOURCE_PROTOCOL,
    digest, write_json, source_fingerprint, execution_runtime_fingerprint, execution_limits,
    training_measurement_protocol,
    compiler_fingerprint, positive_execution_threads)
from scripts.utils.benchmark_resources import (allocated_cpus, cpu_model, memory_budget,
    parallel_map)
from scripts.utils import benchmark_runtime as runtime


def worker(task):
    """One isolated process; native child failures cannot terminate the driver."""
    out = Path(task['out'])
    progress = runtime.Progress(out, resources=task['config'].get('profiling') == 'compilation')
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    cfg = task['config']
    try:
        threads = positive_execution_threads(cfg.get('execution_threads', 1))
        progress.result.update(resource_protocol=RESOURCE_PROTOCOL, cpus=task['cpus'], threads=threads)
        if len(task['cpus']) != threads or not set(task['cpus']).issubset(os.sched_getaffinity(0)):
            raise ValueError('Benchmark CPU slot must contain the requested allocated physical cores')
        os.sched_setaffinity(0, task['cpus'])
        from utils.implementation import import_autoschedular_module
        import torch
        # Policy/feature extraction remains serial; the JIT has its own budget.
        torch.set_num_threads(1)
        implementation = cfg['implementation']
        Benchmarks = import_autoschedular_module('benchmarks', implementation).Benchmarks
        Execution = import_autoschedular_module('execution', implementation).Execution
        from mlir.ir import Context, Module
        if digest(cfg['source']) != cfg['source_sha256']:
            raise ValueError('Source content changed after inventory preparation')
        with progress.stage('feature_extraction_ns'):
            bench = Benchmarks()[0]
        cache = out / 'exec_cache.json'
        write_json(cache, {})
        from scripts.utils.benchmark_inputs import analyze_inputs
        input_protocol = cfg.get('benchmark_input_protocol')
        input_specs = analyze_inputs(Path(cfg['source']).read_text(), bench.bench_name) if input_protocol else None
        execution_options = dict(execution_cpus=task['cpus'], execution_threads=threads,
            execution_artifact_dir=out / 'jit',
            execution_timeout_seconds=cfg.get('execution_timeout_seconds'),
            input_protocol=input_protocol, input_specs=input_specs, input_seed=cfg.get('seed', 42)) \
            if implementation == 'rl_autoschedular_v6' else {}
        if threads > 1 and not execution_options:
            raise ValueError('Explicit multithreaded training execution requires the V6 executor')
        executor = Execution(str(cache), None, **execution_options)
        with Context():
            module = Module.parse(bench.code)
            with progress.stage('training_protocol_execution_ns'):
                elapsed, success, _, error = executor.execute_code(module, bench.bench_name, [])
        progress.result.update(status='measured' if success and elapsed > 0 else 'error',
            internal_ns=elapsed if success else None, reason=error,
            measurement_protocol=training_measurement_protocol(cfg), input_protocol=input_protocol,
            input_seed=cfg.get('seed', 42), input_specs=input_specs, source_sha256=cfg['source_sha256'],
            cpu_model=cpu_model(), jit_execution=getattr(executor, 'last_execution_metadata', None))
    except Exception as error:
        progress.result.update(status='error', reason=f'{type(error).__name__}: {error}')
    finally:
        progress.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--threads', type=positive_execution_threads,
                        help='Physical cores/OpenMP threads per benchmark (default: prepared config, else 1)')
    parser.add_argument('--memory-gib', type=float)
    parser.add_argument('--timeout', type=int, help='Whole-worker timeout (default: prepared configuration)')
    parser.add_argument('--retry-failed', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    config_path = (args.config or args.manifest.parent / 'config.json').resolve()
    policy = json.loads(config_path.read_text())
    if args.timeout is not None:
        policy['benchmark_timeout_seconds'] = args.timeout
    inner_timeout, worker_timeout = execution_limits(policy)
    measurement_protocol = training_measurement_protocol(policy)
    threads = positive_execution_threads(args.threads if args.threads is not None
                                         else policy.get('execution_threads', 1))
    policy['execution_threads'] = threads
    cpus = allocated_cpus()
    budget = memory_budget(args.memory_gib if args.memory_gib is not None
                           else policy.get('allocation_memory_gib'), reserve_gib=8)
    overhead_mib = policy.get('execution_worker_memory_mib', 512)
    if isinstance(overhead_mib, bool) or not isinstance(overhead_mib, int) or overhead_mib < 0:
        raise ValueError('execution_worker_memory_mib must be a nonnegative integer')
    overhead = overhead_mib * 1024**2
    if args.workers is not None and args.workers < 1:
        parser.error('Timeout and worker count must be positive')
    if threads > len(cpus):
        parser.error(f'{threads} execution threads require at least {threads} allocated physical cores; '
                     f'found {len(cpus)}')
    if threads > 1 and policy['implementation'] != 'rl_autoschedular_v6':
        parser.error('Explicit multithreaded training execution requires the V6 executor')
    if args.dry_run:
        count = min(len(cpus) // threads, args.workers or len(cpus))
        print(f"{len(manifest['entries'])} rows; {len(cpus)} allocated physical cores; "
              f'up to {count} workers with {threads} cores each; '
              f'{budget / 1024**3:.1f} GiB admitted memory; no native execution')
        return 0
    runtime.load_environment()
    os.environ['DISABLE_IMG2COL'] = '0'
    python = str(Path(os.environ['CONDA_ENV']) / 'bin/python')
    output = Path(policy['json_file']).resolve()
    artifacts = output.parent / 'artifacts'
    metadata = dict(measurement_protocol=measurement_protocol, cpu_model=cpu_model(),
        input_protocol=policy.get('benchmark_input_protocol'), input_seed=policy['seed'],
        profiling=policy.get('profiling'),
        execution_timeout_seconds=inner_timeout, benchmark_timeout_seconds=worker_timeout,
        resource_protocol=RESOURCE_PROTOCOL,
        inventory_sha256=manifest['inventory_sha256'], manifest_sha256=digest(args.manifest),
        implementation=policy['implementation'], execution_threads=threads,
        agent_sources=source_fingerprint(policy['implementation']), compiler=compiler_fingerprint(),
        execution_runtime_sources=execution_runtime_fingerprint(),
        worker_memory_overhead_bytes=overhead,
        preprocess='standard', correctness='timing_only_not_numerically_verified',
        statistic='median of two internal timer samples; no excluded warmup',
        input_description=('reproducible constrained inputs; zero output/reduction initializers'
                           if policy.get('benchmark_input_protocol') else 'legacy zero inputs'))
    meta_path = Path(str(output) + '.metadata.json')
    if not meta_path.exists() and (output.exists() or artifacts.exists()):
        raise ValueError('Existing baseline results lack resource metadata; prepare a new output directory')
    if meta_path.exists() and json.loads(meta_path.read_text()) != metadata:
        raise ValueError('Baseline protocol/source/hardware changed; prepare a new output directory')
    write_json(meta_path, metadata)

    def measure(entry, slot):
        dest = artifacts / entry['id']
        previous = dest / 'result.json'
        if previous.exists():
            old = json.loads(previous.read_text())
            if old.get('status') == 'measured' or not args.retry_failed:
                if old.get('resource_protocol') != RESOURCE_PROTOCOL or old.get('threads') != threads:
                    raise ValueError('Existing benchmark result has incompatible resource metadata')
                return old
        dest.mkdir(parents=True, exist_ok=True)
        write_json(dest / 'input.json', {entry['id']: 1})
        cfg = dict(policy, results_dir=str(dest / 'policy_logs'),
                   json_file=str(dest / 'input.json'), eval_json_file=str(dest / 'input.json'),
                   dask_node_count=0)
        write_json(dest / 'policy_config.json', cfg)
        spec = dict(implementation=policy['implementation'], source=entry['source'],
            source_sha256=entry['sha256'], run=str(dest), policy_config_path=str(dest / 'policy_config.json'),
            seed=policy['seed'], worker_script=str(Path(__file__).resolve()), execution_threads=threads,
            profiling=policy.get('profiling'),
            benchmark_input_protocol=policy.get('benchmark_input_protocol'),
            execution_timeout_seconds=inner_timeout, benchmark_timeout_seconds=worker_timeout)
        print('Training baseline:', entry['id'], flush=True)
        return runtime.launch(dict(config=spec, out=str(dest), cpus=slot), python, worker_timeout, threads)

    results = parallel_map(manifest['entries'], measure, cpus, threads=threads, memory_bytes=budget,
                           workers=args.workers,
                           estimate=lambda e: e['estimated_memory_bytes'] + overhead)
    values, coverage = {}, []
    for entry, result in zip(manifest['entries'], results):
        success = result.get('status') == 'measured' and result.get('internal_ns', 0) > 0
        values[entry['id']] = result['internal_ns'] if success else -1
        coverage.append(dict(id=entry['id'], dataset=entry['dataset'], benchmark=entry['benchmark'],
                             **result))
    write_json(output, values)
    write_json(output.parent / 'coverage.json', coverage)
    passed = sum(v > 0 for v in values.values())
    print(f'{passed}/{len(values)} successful; every row accounted for. {output}')
    return 0 if passed == len(values) else 1


if __name__ == '__main__':
    if sys.argv[1:] == ['_worker']:
        worker(json.load(sys.stdin))
    else:
        sys.exit(main())
