#!/usr/bin/env python3
"""Manually verify the global V6 workflow's OpenMP budget and final-JIT paths.

The arithmetic control measures an actual OpenMP team. The tiny MLIR probe
checks execution and final-process placement; its timing is not a scaling test.
No dataset payload, policy forward pass or training iteration is executed.
"""
import argparse
import json
import math
import os
from pathlib import Path
import resource
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.utils import benchmark_runtime as runtime
from scripts.utils.benchmark_data import (RESOURCE_PROTOCOL, compiler_fingerprint,
    digest, execution_runtime_fingerprint, positive_execution_threads, source_fingerprint, write_json)
from scripts.utils.benchmark_resources import allocated_cpus, cpu_model, memory_budget

SANITY_PROTOCOL = 'v6_explicit_jit_and_openmp_arithmetic_v1'
DEFAULT_RUN_ROOT = ROOT / 'results/v6_training'


def jit_probe_ir(threads):
    """Allocate an owned return buffer and store one value per parallel lane."""
    threads = positive_execution_threads(threads)
    return f'''module {{
  func.func private @nanoTime() -> i64 attributes {{llvm.emit_c_interface}}
  func.func @main() -> (memref<{threads}xi64>, i64) attributes {{llvm.emit_c_interface}} {{
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %count = arith.constant {threads} : index
    %out = memref.alloc() : memref<{threads}xi64>
    %start = call @nanoTime() : () -> i64
    scf.parallel (%lane) = (%zero) to (%count) step (%one) {{
      %value = arith.index_cast %lane : index to i64
      memref.store %value, %out[%lane] : memref<{threads}xi64>
      scf.reduce
    }}
    %end = call @nanoTime() : () -> i64
    %elapsed = arith.subi %end, %start : i64
    return %out, %elapsed : memref<{threads}xi64>, i64
  }}
}}
'''


def placement_checks(metadata, cpus, threads):
    """Check evidence emitted by the process that actually invoked LLVM JIT."""
    metadata = metadata if isinstance(metadata, dict) else {}
    placement = metadata.get('openmp_placement') or {}
    environment = metadata.get('environment') or {}
    after = metadata.get('affinity_after_llvm_initialization') or []
    masks = metadata.get('thread_cpu_affinity') or {}
    return dict(
        resource_protocol=metadata.get('resource_protocol') == RESOURCE_PROTOCOL,
        execution_budget=metadata.get('execution_threads') == threads,
        assigned_cpu_slot=metadata.get('assigned_cpus') == cpus,
        llvm_assigned_cpu_slot=placement.get('assigned_cpus') == cpus,
        llvm_places=placement.get('places') == [[cpu] for cpu in cpus],
        llvm_team_budget=placement.get('max_threads') == threads,
        openmp_environment=all(environment.get(key) == str(threads)
            for key in ('OMP_NUM_THREADS', 'OMP_THREAD_LIMIT')),
        explicit_places=environment.get('OMP_PLACES') == ','.join('{' + str(cpu) + '}' for cpu in cpus),
        fixed_team=environment.get('OMP_DYNAMIC', '').upper() == 'FALSE'
            and environment.get('OMP_PROC_BIND') == 'close',
        separate_vendor_budget=all(environment.get(key) == '1'
            for key in ('MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')),
        initial_thread_in_slot=bool(after) and set(after).issubset(cpus),
        thread_masks_in_slot=bool(masks) and all(mask and set(mask).issubset(cpus)
                                                for mask in masks.values()))


def jit_worker(task):
    """Private isolated process; check either in-process or fresh-child JIT."""
    out = Path(task['out'])
    progress = runtime.Progress(out)
    config, cpus = task['config'], task['cpus']
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        threads = positive_execution_threads(config['execution_threads'])
        if len(cpus) != threads or len(set(cpus)) != threads \
                or not set(cpus).issubset(os.sched_getaffinity(0)):
            raise ValueError('JIT sanity requires an allocation-limited physical-core slot')
        os.sched_setaffinity(0, cpus)
        from scripts.utils.benchmark_cache import CONTEXT_ENV, THREADS_ENV
        os.environ.pop(CONTEXT_ENV, None)
        os.environ[THREADS_ENV] = str(threads)
        import torch
        torch.set_num_threads(1)
        from mlir.ir import Context, Module
        from rl_autoschedular_v6.execution import Execution
        cache = out / 'empty_execution_cache.json'
        write_json(cache, {})
        code = jit_probe_ir(threads)
        (out / 'probe.mlir').write_text(code)
        executor = Execution(str(cache), None, in_process=config['in_process'],
                             execution_cpus=cpus, execution_threads=threads)
        with Context():
            module = Module.parse(code)
            with progress.stage('jit_probe_ns'):
                elapsed, success, cache_miss, error = executor.execute_code(module, 'openmp_sanity', [])
        metadata = executor.last_execution_metadata
        checks = placement_checks(metadata, cpus, threads)
        checks.update(executor_success=success is True,
            actual_execution=cache_miss is True,
            positive_timing=isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool)
                and math.isfinite(elapsed) and elapsed > 0)
        passed = all(checks.values())
        progress.result.update(status='verified' if passed else 'error', checks=checks,
            execution_threads=threads, resource_protocol=RESOURCE_PROTOCOL,
            in_process=config['in_process'], internal_ns=elapsed, jit_execution=metadata,
            reason=error or (None if passed else 'Final JIT placement or execution check failed'),
            scope='Tiny scf.parallel execution/placement check; no MLIR scaling or numerical-equivalence claim')
    except Exception as error:
        progress.result.update(status='error', reason=f'{type(error).__name__}: {error}')
    finally:
        progress.result['thread_cpu_affinity'] = runtime.thread_affinities()
        progress.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    run_root = Path(os.environ.get('RUN_ROOT', DEFAULT_RUN_ROOT))
    parser.add_argument('--config', type=Path, default=run_root / 'train/config.json',
                        help='Prepared training config.json (default: RUN_ROOT/train/config.json)')
    parser.add_argument('--output', type=Path,
                        default=Path(os.environ.get('SANITY_OUTPUT', run_root / 'sanity')),
                        help='Dedicated evidence directory (default: SANITY_OUTPUT or RUN_ROOT/sanity)')
    parser.add_argument('--memory-gib', type=float)
    parser.add_argument('--timeout', type=int, default=180, help='Wall-time cap for each isolated check')
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error('--timeout must be positive')
    config_path, output = args.config.resolve(), args.output.resolve()
    if output.is_relative_to((ROOT / 'data').resolve()):
        raise ValueError('Sanity output must be outside data/')
    config = json.loads(config_path.read_text())
    if config.get('implementation') != 'rl_autoschedular_v6':
        raise ValueError('This final-JIT sanity check requires the V6 implementation')
    threads = positive_execution_threads(config.get('execution_threads', 1))
    manifest_path = Path(config['benchmark_manifest']).resolve()
    manifest = json.loads(manifest_path.read_text())
    runtime.load_environment()
    cpus = allocated_cpus()
    budget = memory_budget(args.memory_gib if args.memory_gib is not None
                           else config.get('allocation_memory_gib'), reserve_gib=8)
    slots = [cpus[start:start + threads] for start in range(0, len(cpus) - threads + 1, threads)]
    overhead_mib = config.get('execution_worker_memory_mib', 512)
    if isinstance(overhead_mib, bool) or not isinstance(overhead_mib, int) or overhead_mib < 0:
        raise ValueError('execution_worker_memory_mib must be a nonnegative integer')
    overhead = overhead_mib * 1024**2
    largest = max((int(entry['estimated_memory_bytes']) + overhead
                   for entry in manifest['entries']), default=0)
    checks = dict(physical_core_capacity=bool(slots),
        slot_plan_disjoint=len({cpu for slot in slots for cpu in slot}) == len(slots) * threads,
        nonempty_training_inventory=bool(manifest['entries']),
        training_estimates_fit_memory=0 < largest <= budget)
    settings = dict(sanity_protocol=SANITY_PROTOCOL, resource_protocol=RESOURCE_PROTOCOL,
        execution_threads=threads, cpu_model=cpu_model(),
        configuration=str(config_path), configuration_sha256=digest(config_path),
        manifest_sha256=digest(manifest_path), execution_runtime_sources=execution_runtime_fingerprint(),
        agent_sources=source_fingerprint('rl_autoschedular_v6'), compiler=compiler_fingerprint(),
        sanity_sources={str(path.relative_to(ROOT)): digest(path)
                        for path in (Path(__file__).resolve(), Path(runtime.__file__).resolve())},
        physical_core_slots=slots, allocated_physical_cpus=cpus, memory_budget_bytes=budget,
        worker_memory_overhead_bytes=overhead,
        maximum_workers_by_cpu=len(slots), largest_benchmark_estimate_bytes=largest,
        workers_for_largest_estimate=min(len(slots), budget // largest) if largest > 0 else 0,
        timeout_seconds=args.timeout)
    settings_path, result_path = output / 'settings.json', output / 'result.json'
    if output.exists() and any(output.iterdir()):
        if not settings_path.is_file():
            raise ValueError('Existing sanity output lacks provenance; choose a new --output')
        if json.loads(settings_path.read_text()) != settings:
            raise ValueError('Sanity settings/source/hardware changed; choose a new --output')
        old = json.loads(result_path.read_text()) if result_path.is_file() else {}
        cases = old.get('cases', {})
        if old.get('status') == 'verified' and all(old.get(key) == value for key, value in settings.items()) \
                and all(cases.get(name, {}).get('status') == 'verified'
                        and bool(cases[name].get('checks')) and all(cases[name]['checks'].values())
                        for name in ('openmp_control', 'jit_in_process', 'jit_fresh_child')):
            print(f'Existing matching sanity verification: {result_path}')
            return 0
        raise ValueError('Existing sanity run is incomplete or failed; preserve it and choose a new --output')
    write_json(settings_path, settings)
    result = dict(settings, status='running', checks=checks, cases={})
    write_json(result_path, result)
    try:
        if not all(checks.values()):
            raise ValueError('Physical-core capacity or training memory admission check failed')
        slot = slots[0]
        python = str(Path(os.environ['CONDA_ENV']) / 'bin/python')
        control = output / 'control'
        result['control_compilation'] = runtime.compile_openmp_control(control, threads=threads)
        spec = dict(implementation='rl_autoschedular_v6', seed=config.get('seed') or 2026,
            run=str(output), policy_config_path=str(config_path), execution_threads=threads,
            threads=threads, worker_script=str(Path(__file__).resolve()))
        result['cases']['openmp_control'] = runtime.launch(dict(mode='openmp_control', cpus=slot,
            config=spec, out=str(control)), python, args.timeout, threads)
        for in_process, name in ((True, 'jit_in_process'), (False, 'jit_fresh_child')):
            result['cases'][name] = runtime.launch(dict(mode='jit', cpus=slot,
                config=dict(spec, in_process=in_process), out=str(output / name)),
                python, args.timeout, threads)
        checks.update({name: case.get('status') == 'verified' and bool(case.get('checks'))
                      and all(case['checks'].values())
                       for name, case in result['cases'].items()})
        result.update(status='verified' if all(checks.values()) else 'error',
            reason=None if all(checks.values()) else 'OpenMP control or final-JIT check failed')
    except Exception as error:
        result.update(status='error', reason=f'{type(error).__name__}: {error}')
    write_json(result_path, result)
    print(f"{result['status']}: {threads} threads per benchmark; {len(slots)} disjoint CPU slots; {result_path}")
    return 0 if result['status'] == 'verified' else 1


if __name__ == '__main__':
    if sys.argv[1:] == ['_worker']:
        task = json.load(sys.stdin)
        if task['mode'] == 'openmp_control':
            runtime.worker(task)
        else:
            jit_worker(task)
    else:
        sys.exit(main())
