"""Memory-admitted, fresh-process execution of benchmark rollouts."""
import copy
import json
import math
import os
from pathlib import Path
import resource
import sys
import traceback
import time
from types import MethodType
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.utils.benchmark_data import (write_json, positive_execution_threads, RESOURCE_PROTOCOL,
                                         execution_limits, digest)
from scripts.utils.benchmark_cache import (CONTEXT_ENV, THREADS_ENV, build_cache_context,
    guard_cache_file, validate_cache_data)
from scripts.utils.benchmark_resources import (allocated_cpus, memory_budget, parallel_map,
                                               validate_training_baseline)
from scripts.utils import benchmark_runtime as runtime
from scripts.utils.benchmark_schedules import update_training_schedules


def action_to_spec(action, *, include_subactions=True):
    """Serialize constructor inputs, avoiding vectorization's lambda closures.

    Only the outer action's sub-action count affects execution rewards. Flatten
    pointer prefixes rather than recursively duplicating all preceding prefixes.
    """
    return dict(symbol=action.symbol, parameters=action.parameters,
                extras=dict(action.extras), ready=action.ready,
                sub_actions=[action_to_spec(a, include_subactions=False)
                             for a in action.sub_actions] if include_subactions else [])


def action_from_spec(spec, implementation):
    from utils.implementation import import_autoschedular_module
    space = import_autoschedular_module('actions', implementation).ActionSpace
    action_type = space.action_type_by_symbol(spec['symbol'])
    extras = dict(spec['extras'])
    if spec['symbol'] == 'V':
        extras.pop('vectorized', None)  # The constructor supplies this keyword.
    extras.pop('process_params', None)
    if action_type.params_size():
        action = action_type(spec['parameters'], process_params=False, **extras)
    else:
        action = action_type(**extras)
    action.extras.update(spec['extras'])
    action.ready = bool(spec['ready'])
    action.sub_actions = [action_from_spec(a, implementation) for a in spec['sub_actions']]
    return action


def build_execution_task(state, benchmark, config, output, cached_timings, *, input_specs=None):
    """Serialize one benchmark without policy tensors or native state objects."""
    timeout = float(config.get('benchmark_timeout_seconds', 300))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('benchmark_timeout_seconds must be finite and positive')
    threads = positive_execution_threads(config.get('execution_threads', 1))
    output = Path(output)
    context = json.loads(os.environ[CONTEXT_ENV]) if os.getenv(CONTEXT_ENV) else None
    if threads > 1 and context is None:
        raise ValueError('Multithread training requires a validated baseline/cache resource context')
    if context:
        validate_cache_data({benchmark.bench_name: cached_timings}, context, 'worker timing request')
    task = dict(out=str(output), cpus=[], execution_threads=threads, cache_context=context,
                benchmark=dict(name=benchmark.bench_name, code=benchmark.code,
                               root_exec_time=benchmark.root_exec_time, input_specs=input_specs),
                sequence=[[action_to_spec(a) for a in seq]
                          for seq in state.transformation_history],
                cached_timings=cached_timings,
                config=dict(seed=config.get('seed', 42), implementation=config['implementation'],
                            execution_threads=threads,
                            run=str(output), policy_config_path=os.environ['CONFIG_FILE_PATH'],
                            worker_script=str(Path(__file__).resolve())))
    # Require the same transport contract for local and distributed execution.
    return json.loads(json.dumps(task, allow_nan=False))


def consume_execution_result(state, config, cpus, output, saved):
    """Apply the existing reward/history contract only on the policy driver."""
    threads = positive_execution_threads(config.get('execution_threads', len(cpus) or 1))
    state.execution_diagnostics = dict(status=saved.get('status', 'error'),
        reason=saved.get('reason'), artifacts=str(output), assigned_cpus=list(cpus),
        execution_threads=threads, transformations=saved.get('transformation_diagnostics'),
        jit_execution=saved.get('jit_execution', {}),
        execution_worker=saved.get('execution_worker'))
    if saved.get('status') not in ('measured', 'execution_error'):
        print(f"Benchmark {state.bench_name}: {saved.get('status', 'error')}: "
              f"{saved.get('reason', 'no worker result')}; artifacts: {output}", flush=True)
        return None
    expected = sum(1 + len(a.sub_actions) for seq in state.transformation_history for a in seq)
    result = saved['execution_result']
    if len(result) != 5 or len(result[0]) != expected:
        raise RuntimeError(f'Worker transition count differs for {state.bench_name}')
    # Vectorization may fall back and change V(True) to V(False). Preserve the
    # actual executed history before the collector constructs its cache key.
    state.transformation_history = [[action_from_spec(a, config['implementation']) for a in seq]
                                    for seq in saved['sequence']]
    return tuple(result)


def execute_benchmark(state, benchmark, config, cpus, output, cached_timings, *, input_specs=None):
    """Run the shared request locally with disjoint CPU slots and a deadline."""
    threads = positive_execution_threads(config.get('execution_threads', 1))
    if len(cpus) != threads or len(set(cpus)) != threads:
        raise ValueError('Benchmark CPU slot differs from execution_threads')
    task = build_execution_task(state, benchmark, config, output, cached_timings, input_specs=input_specs)
    task['cpus'] = list(cpus)
    write_json(Path(output) / 'request.json', task)
    saved = runtime.launch(task, sys.executable, float(config.get('benchmark_timeout_seconds', 300)), threads)
    return consume_execution_result(state, config, cpus, output, saved)


def execution_case_paths(batch_output, states):
    """Keep repeated small-rollout cases from writing the same shared artifacts."""
    seen, paths = {}, []
    for state in states:
        path = Path(batch_output) / state.bench_name
        occurrence = seen.get(state.bench_name, 0)
        if occurrence:
            path = path / f'replica_{occurrence:06d}'
        seen[state.bench_name] = occurrence + 1
        paths.append(path)
    return paths


def install_dispatch(config, implementation):
    """Keep policy sampling on the driver and all native work in fresh workers."""
    if implementation != 'rl_autoschedular_v6':
        raise ValueError('Fresh-process training currently requires V6')
    backend = config.get('execution_backend', 'local')
    if backend not in ('local', 'dask'):
        raise ValueError('execution_backend must be local or dask')
    timeout = float(config.get('benchmark_timeout_seconds', 300))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('benchmark_timeout_seconds must be finite and positive')
    from utils.implementation import import_autoschedular_module
    manifest_path = config.get('benchmark_manifest') or config['single_operations_manifest']
    manifest = json.loads(Path(manifest_path).read_text())
    threads = positive_execution_threads(config.get('execution_threads', 1))
    execution_limits(config)
    metadata = validate_training_baseline(config['json_file'], manifest, expected_threads=threads,
        expected_input_protocol=config.get('benchmark_input_protocol'), expected_input_seed=config.get('seed'),
        expected_manifest_sha256=digest(manifest_path), check_cpu_model=backend == 'local')
    if metadata['implementation'] != implementation:
        raise ValueError('Training baseline implementation differs from the selected policy')
    if threads != metadata['execution_threads']:
        raise ValueError('Execution thread count differs from the training baseline')
    if int(config.get('dask_node_count', 0)) or int(os.getenv('DASK_NODES', '0')):
        raise ValueError('Legacy policy Dask must be disabled; select execution_backend instead')
    manager = import_autoschedular_module('utils.dask_manager', implementation).DaskManager()
    # Disabled Dask skips this attribute's initialization, but the collector and
    # evaluator still need it when a local worker returns no result.
    manager.batch_timeout = timeout
    logger = import_autoschedular_module('utils.file_logger', implementation).FileLogger()
    context = build_cache_context(metadata, threads)
    guard_cache_file(logger.exec_data_file, context)
    if config.get('main_exec_data_file'):
        path = Path(config['main_exec_data_file'])
        validate_cache_data(json.loads(path.read_text()), context, f'external cache {path}')
    os.environ[CONTEXT_ENV] = json.dumps(context, sort_keys=True, allow_nan=False)
    os.environ[THREADS_ENV] = str(threads)
    entries = {e['id']: e for e in manifest['entries']}
    # Fresh interpreters do not share the driver's Python/Torch heap. Account
    # for their startup footprint in addition to the existing native estimate.
    overhead_mib = config.get('execution_worker_memory_mib', 512)
    if isinstance(overhead_mib, bool) or not isinstance(overhead_mib, int) or overhead_mib < 0:
        raise ValueError('execution_worker_memory_mib must be a nonnegative integer')
    overhead = overhead_mib * 1024**2
    session = Path(logger.logs_dir) / 'executions' / uuid4().hex[:12]
    pool, cpus, budget = None, [], None
    if backend == 'local':
        cpus = allocated_cpus()
        if len(cpus) < threads:
            raise ValueError(f'{threads} physical cores per benchmark requested; only {len(cpus)} available')
        budget = memory_budget(config.get('allocation_memory_gib'), reserve_gib=8)
        if any(e['estimated_memory_bytes'] + overhead > budget for e in manifest['entries']):
            raise ValueError('An inventory workload exceeds the RAM estimate budget; allocate more RAM before training')
        manager.benchmark_worker_count = 1
        resource_context = dict(available_physical_cpus=cpus, cpu_worker_limit=len(cpus) // threads,
                                memory_budget_bytes=budget)
    else:
        from scripts.train.dask_benchmarks import DaskBenchmarkPool
        pool = DaskBenchmarkPool(config, manifest_path, context, session / 'dask')
        reports = pool.start()
        manager.benchmark_worker_count = len(reports)
        resource_context = dict(workers=copy.deepcopy(reports))
    resource_record = dict(cache_context=context,
        resource_protocol=RESOURCE_PROTOCOL, execution_backend=backend,
        execution_threads=threads, worker_memory_overhead_bytes=overhead, **resource_context)
    write_json(session / 'resource_context.json', resource_record)
    dispatch_count = 0
    input_plans = {}
    heartbeat = float(config.get('execution_heartbeat_seconds', 10))
    if not math.isfinite(heartbeat) or heartbeat <= 0:
        raise ValueError('execution_heartbeat_seconds must be finite and positive')

    def map_objs(self, function, objs, benchs, main_exec_data, training, obj_str=lambda s: s.bench_name):
        nonlocal dispatch_count
        if function.__name__ != '__execute_states':
            raise ValueError('Benchmark isolation expects the agent execution callback')
        dispatch_count += 1
        objects = list(objs)
        batch_output = session / f'batch_{dispatch_count:06d}'
        case_paths = execution_case_paths(batch_output, objects)
        started = time.monotonic()
        with open(logger.exec_data_file) as cache_file:
            cache = json.load(cache_file)
        validate_cache_data(cache, context, logger.exec_data_file)
        validate_cache_data(main_exec_data or {}, context, 'external execution cache')
        tasks = []
        for index, (obj, case_path) in enumerate(zip(objects, case_paths)):
            timings = dict(cache.get(obj.bench_name, {}))
            timings.update((main_exec_data or {}).get(obj.bench_name, {}))
            input_specs = None
            if config.get('benchmark_input_protocol'):
                from scripts.utils.benchmark_inputs import analyze_inputs
                if obj.bench_name not in input_plans:
                    input_plans[obj.bench_name] = analyze_inputs(
                        Path(entries[obj.bench_name]['source']).read_text(), obj.bench_name)
                input_specs = input_plans[obj.bench_name]
            print(f'Handling benchmark: {obj.bench_name}', flush=True)
            task = build_execution_task(obj, benchs[obj.bench_idx], config, case_path,
                                        timings, input_specs=input_specs)
            tasks.append(dict(index=index, task=task,
                              estimated_bytes=entries[obj.bench_name]['estimated_memory_bytes'] + overhead))
        def progress(completed, total, running, pending, used):
            activity = f'{running} active node batches' if backend == 'dask' else f'{running} active benchmarks'
            admitted = 'per-node RAM admission' if used is None else f'{used / 1024**3:.1f} GiB admitted'
            print(f'Execution progress: {completed}/{total} finished; {activity}, '
                  f'{pending} waiting for resources; {time.monotonic() - started:.1f}s elapsed; '
                  f'{admitted}', flush=True)
        if pool is not None:
            saved_results = pool.map(tasks, progress=progress)
            self.benchmark_worker_count = len(pool.reports)
            if pool.reports != resource_record['workers']:
                resource_record['workers'] = copy.deepcopy(pool.reports)
                write_json(session / 'resource_context.json', resource_record)
        else:
            def execute(row, slot):
                task = dict(row['task'], cpus=list(slot))
                write_json(Path(task['out']) / 'request.json', task)
                saved = runtime.launch(task, sys.executable, timeout, threads)
                saved.setdefault('assigned_cpus', list(slot))
                return saved
            saved_results = parallel_map(tasks, execute, cpus, threads=threads, memory_bytes=budget,
                estimate=lambda row: row['estimated_bytes'], progress=progress, heartbeat_seconds=heartbeat)
        try:
            if len(saved_results) != len(objects):
                raise ValueError('Benchmark result count differs from dispatched states')
            if any(saved.get('status') == 'resource_limit' for saved in saved_results):
                raise ValueError('A training workload exceeds the worker allocation RAM budget')
            results = [consume_execution_result(obj, config,
                saved.get('assigned_cpus') or saved.get('cpus') or [], case_path, saved)
                for obj, case_path, saved in zip(objects, case_paths, saved_results)]
        except Exception as error:
            if pool is not None:
                from scripts.train.dask_benchmarks import BenchmarkInfrastructureError
                pool.close()
                raise BenchmarkInfrastructureError('Distributed benchmark result contract failed') from error
            raise
        update_training_schedules(Path(logger.logs_dir).parent, batch_output, manifest['entries'])
        return results
    manager.map_objs = MethodType(map_objs, manager)
    def close_dispatch(self):
        if pool is not None:
            pool.close()
        self.benchmark_worker_count = 0
    manager.close_benchmark_dispatch = MethodType(close_dispatch, manager)
    if pool is not None:
        print(f'Dask benchmark dispatch: {manager.benchmark_worker_count} CPU worker jobs; '
              f'{threads} core(s)/benchmark; per-node RAM admission; policy remains on the driver', flush=True)
    else:
        print(f'Single-node dispatch: {len(cpus)} allocated physical cores, {threads} core(s)/benchmark, '
              f'{budget / 1024**3:.1f} GiB execution budget; fresh-process isolation; '
              f'all inventory rows retained', flush=True)
    return manager


def worker(task):
    output = Path(task['out'])
    progress = runtime.Progress(output)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.sched_setaffinity(0, task['cpus'])
    os.environ['ENABLE_BINDINGS_PROCESS'] = '0'
    started = time.monotonic()
    executor = None
    env = None
    try:
        threads = positive_execution_threads(task['execution_threads'])
        if len(task['cpus']) != threads or len(set(task['cpus'])) != threads:
            raise ValueError('Worker CPU slot differs from execution_threads')
        context = task.get('cache_context')
        if context:
            validate_cache_data({task['benchmark']['name']: task['cached_timings']},
                                context, 'worker timing request')
            os.environ[CONTEXT_ENV] = json.dumps(context, sort_keys=True, allow_nan=False)
            os.environ[THREADS_ENV] = str(threads)
        else:
            os.environ.pop(CONTEXT_ENV, None)
            os.environ.pop(THREADS_ENV, None)
            if threads > 1:
                raise ValueError('Multithread worker requires a validated execution cache context')
        progress.result.update(resource_protocol=RESOURCE_PROTOCOL,
            assigned_cpus=task['cpus'], execution_threads=threads, cache_context=context)
        progress.flush()
        from utils.implementation import import_autoschedular_module
        import torch
        torch.set_num_threads(1)
        progress.result['policy_torch_threads'] = torch.get_num_threads()
        progress.result['affinity_after_torch_import'] = sorted(os.sched_getaffinity(0))
        implementation = task['config']['implementation']
        Env = import_autoschedular_module('env', implementation).Env
        Execution = import_autoschedular_module('execution', implementation).Execution
        BenchmarkFeatures = import_autoschedular_module('state', implementation).BenchmarkFeatures
        benchmark = task['benchmark']
        progress.result['benchmark'] = benchmark['name']
        cache = output / 'execution_cache.json'
        write_json(cache, {benchmark['name']: task['cached_timings']})
        # This complete process group is already disposable and deadline-bound.
        # Nested fork/manager isolation would reintroduce pipe inheritance.
        configured = json.loads(Path(os.environ['CONFIG_FILE_PATH']).read_text())
        input_protocol = configured.get('benchmark_input_protocol')
        input_specs = benchmark.get('input_specs')
        if input_protocol and input_specs is None:
            raise ValueError('Constrained execution requires the input plan from the original source')
        inner_timeout, _ = execution_limits(configured)
        executor = Execution(str(cache), None, in_process=True,
            execution_cpus=task['cpus'], execution_threads=threads,
            execution_artifact_dir=output / 'jit',
            execution_timeout_seconds=inner_timeout, input_protocol=input_protocol,
            input_seed=task['config']['seed'], input_specs=input_specs)
        env = Env()
        env.benchmark_data = BenchmarkFeatures(benchmark['name'], benchmark['code'],
                                             [], {}, benchmark['root_exec_time'])
        sequence = [[action_from_spec(a, implementation) for a in seq]
                    for seq in task['sequence']]
        with progress.stage('apply_and_execute_ns'):
            result = env.apply_and_run_sequence(sequence)
        rewards, speedup, elapsed, cache_miss = result
        progress.result.update(status='measured' if elapsed is not None else 'execution_error',
            execution_result=[rewards, speedup, elapsed, cache_miss, time.monotonic() - started],
            jit_execution=executor.last_execution_metadata,
            transformation_diagnostics=getattr(env, 'transformation_diagnostics', None),
            sequence=[[action_to_spec(a) for a in seq] for seq in sequence])
        if elapsed is None:
            progress.result['reason'] = 'Execution failed; inspect worker.log'
    except Exception as error:
        progress.result.update(status='error', reason=f'{type(error).__name__}: {error}')
        traceback.print_exc()
    finally:
        if executor is not None:
            progress.result['jit_execution'] = executor.last_execution_metadata
        if env is not None:
            progress.result['transformation_diagnostics'] = getattr(env, 'transformation_diagnostics', None)
        progress.result['thread_cpu_affinity'] = runtime.thread_affinities()
        progress.flush()


if __name__ == '__main__':
    if sys.argv[1:] != ['_worker']:
        raise SystemExit('Private worker: launch through the training dispatcher')
    worker(json.load(sys.stdin))
