"""Transport isolated CPU benchmark requests; the policy stays on the driver.

Each owned Slurm job runs one Dask control thread. One batch resource and a
process lock prevent overlapping node batches; shared CPU/RAM admission owns
the native subprocess slots inside that batch. Importing this module launches
nothing and imports neither Dask nor a policy/native compiler stack.
"""
import atexit
import json
import math
import os
from pathlib import Path
import re
import shlex
import socket
import sys
import threading
import time

from scripts.utils import benchmark_runtime as runtime
from scripts.utils.benchmark_cache import build_cache_context, validate_cache_data
from scripts.utils.benchmark_data import (digest, execution_limits, positive_execution_threads,
                                         write_json)
from scripts.utils.benchmark_resources import (allocated_cpus, cpu_model, memory_budget,
    parallel_map, validate_training_baseline)

ROOT = Path(__file__).resolve().parents[2]
_BATCH_LOCK = threading.Lock()
_WORKER_STATE = {}


class BenchmarkInfrastructureError(Exception):
    """Fatal transport/resource failure, separate from a policy's native failure."""


def _integer(config, name, default):
    try:
        return positive_execution_threads(config.get(name, default))
    except ValueError as error:
        raise ValueError(f'{name} must be a positive integer') from error


def cluster_options(config, output_root):
    """Keep Dask thread count separate from Slurm's physical CPU reservation."""
    cpus = _integer(config, 'dask_benchmark_cpus_per_worker', 96)
    memory = _integer(config, 'dask_benchmark_memory_gib', 256)
    partition = config.get('dask_benchmark_partition', 'compute')
    qos = config.get('dask_benchmark_qos', 'medium')
    constraint = config.get('dask_benchmark_constraint', 'jubail')
    walltime = config.get('dask_benchmark_walltime', '4-00:00:00')
    for name, value in [('partition', partition), ('qos', qos), ('constraint', constraint)]:
        if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_.&|!-]+', value):
            raise ValueError(f'Invalid benchmark worker {name}')
    if not isinstance(walltime, str) or not re.fullmatch(r'[0-9:-]+', walltime):
        raise ValueError('Invalid benchmark worker walltime')
    account = os.getenv('SLURM_JOB_ACCOUNT') or None
    if account is not None and not re.fullmatch(r'[A-Za-z0-9_.-]+', account):
        raise ValueError('Invalid Slurm account')
    return dict(cores=1, processes=1, nanny=False, job_cpu=cpus,
        memory=f'{memory}GiB', job_mem=f'{memory}G', queue=partition, account=account,
        walltime=walltime, python=sys.executable, death_timeout=60,
        job_name='v6-benchmark-worker', shebang='#!/usr/bin/env bash',
        log_directory=str(Path(output_root).resolve() / 'dask_logs'),
        scheduler_options={'dashboard_address': None},
        worker_extra_args=['--resources', 'benchmark_batch=1'],
        job_extra_directives=['--nodes=1', f'--qos={qos}', f'--constraint={constraint}',
                              '--hint=nomultithread'],
        job_script_prologue=[f'cd {shlex.quote(str(ROOT))}',
            f'PROJECT_ROOT={shlex.quote(str(ROOT))}', 'source scripts/utils/environment.sh',
            "export CUDA_VISIBLE_DEVICES='' DASK_NODES=0 DASK_TRAINING_ONLY=1 MLIR_RL_POLICY_DEVICE=cpu",
            'export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1',
            'export OMP_PROC_BIND=false OMP_DYNAMIC=false MKL_DYNAMIC=false PYTHONUNBUFFERED=1',
            'unset OMP_PLACES KMP_AFFINITY KMP_HW_SUBSET GOMP_CPU_AFFINITY'])


def bound_job_class(base):
    """dask-jobqueue 0.9.0 exposes the final worker command on SLURMJob."""
    class BoundJob(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if not hasattr(self, '_command_template'):
                raise RuntimeError('Unsupported dask-jobqueue worker command API')
            self._command_template = 'srun --cpu-bind=cores ' + self._command_template
    return BoundJob


def create_cluster(config, output_root):
    from dask_jobqueue import SLURMCluster
    from dask_jobqueue.slurm import SLURMJob
    return SLURMCluster(job_cls=bound_job_class(SLURMJob), **cluster_options(config, output_root))


def create_client(cluster):
    from distributed import Client
    return Client(cluster, set_as_default=False)


def scheduler_workers(client):
    """Query worker details directly, bypassing Dask's periodically replaced cache."""
    return client.sync(client.scheduler.identity, n_workers=-1)['workers']


def _contract_key(config, manifest_path, context):
    return json.dumps(dict(config=config, manifest_path=str(manifest_path), context=context),
                      sort_keys=True, allow_nan=False)


def validate_node(config, manifest_path, context, dask_worker=None):
    """Validate actual bound CPU-worker hardware, never the GPU driver's CPUs."""
    if not os.getenv('SLURM_JOB_ID'):
        raise ValueError('CPU benchmark workers must run in an owned bound Slurm allocation')
    if config.get('implementation') != 'rl_autoschedular_v6':
        raise ValueError('Distributed isolated benchmarks require V6')
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    threads = positive_execution_threads(config.get('execution_threads', 1))
    metadata = validate_training_baseline(config['json_file'], manifest, expected_threads=threads,
        expected_input_protocol=config.get('benchmark_input_protocol'), expected_input_seed=config.get('seed'),
        expected_manifest_sha256=digest(manifest_path))
    actual_context = build_cache_context(metadata, threads)
    if actual_context != context or metadata['cpu_model'] != cpu_model():
        raise ValueError('CPU worker hardware/input/cache context differs from the driver contract')
    cpus = allocated_cpus()
    expected_cpus = _integer(config, 'dask_benchmark_cpus_per_worker', 96)
    if len(cpus) != expected_cpus or threads > len(cpus):
        raise ValueError(f'Bound worker exposes {len(cpus)} physical cores; expected {expected_cpus}')
    budget = memory_budget(reserve_gib=8)
    required_budget = (_integer(config, 'dask_benchmark_memory_gib', 256) - 8) * 1024**3
    if budget < required_budget:
        raise ValueError('Actual CPU worker RAM allocation is smaller than the configured memory reservation')
    overhead_mib = config.get('execution_worker_memory_mib', 512)
    if isinstance(overhead_mib, bool) or not isinstance(overhead_mib, int) or overhead_mib < 0:
        raise ValueError('execution_worker_memory_mib must be a nonnegative integer')
    overhead = overhead_mib * 1024**2
    if any(entry['estimated_memory_bytes'] + overhead > budget for entry in manifest['entries']):
        raise ValueError('An inventory workload exceeds the CPU worker memory budget')
    report = dict(address=getattr(dask_worker, 'address', None), hostname=socket.gethostname(),
        slurm_job_id=os.environ['SLURM_JOB_ID'], cpus=cpus, cpu_slots=len(cpus) // threads,
        execution_threads=threads, memory_budget_bytes=budget, worker_memory_overhead_bytes=overhead,
        cpu_model=metadata['cpu_model'], cache_context=actual_context,
        transport_source_sha256=digest(__file__))
    _WORKER_STATE.clear()
    _WORKER_STATE.update(key=_contract_key(config, manifest_path, context), report=report,
                         entries={entry['id']: entry for entry in manifest['entries']})
    return report


def run_node_batch(tasks, config, manifest_path, context):
    """One JSON-only batch; all native execution remains in disposable children."""
    with _BATCH_LOCK:
        indices = [row['index'] for row in tasks]
        if any(isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in indices) \
                or len(set(indices)) != len(indices):
            raise ValueError('CPU batch requires unique nonnegative integer indices')
        key = _contract_key(config, manifest_path, context)
        if _WORKER_STATE.get('key') != key:
            validate_node(config, manifest_path, context)
        report = _WORKER_STATE['report']
        threads = positive_execution_threads(config.get('execution_threads', 1))
        _, timeout = execution_limits(config)
        for row in tasks:
            task = row['task']
            if Path(task['out']).resolve().is_relative_to((ROOT / 'data').resolve()):
                raise ValueError('Benchmark output cannot be written inside the protected data/ dataset')
            name = task['benchmark']['name']
            if name not in _WORKER_STATE['entries'] or task.get('cpus'):
                raise ValueError('Benchmark request must reference this manifest and leave CPU placement to the worker')
            if task.get('cache_context') != context or task.get('execution_threads') != threads:
                raise ValueError('Benchmark request differs from the validated resource context')
            if task['config'].get('implementation') != config['implementation'] \
                    or task['config'].get('execution_threads') != threads \
                    or task['config'].get('seed') != config.get('seed', 42):
                raise ValueError('Benchmark request implementation, thread budget or input seed differs')
            if config.get('benchmark_input_protocol') and task['benchmark'].get('input_specs') is None:
                raise ValueError('Benchmark request lacks its original input plan')
            validate_cache_data({name: task['cached_timings']}, context, 'remote benchmark cache')
            if isinstance(row.get('estimated_bytes'), bool) or not isinstance(row.get('estimated_bytes'), int) \
                    or row['estimated_bytes'] < 1:
                raise ValueError('Benchmark memory estimate must be a positive integer')
            minimum = (_WORKER_STATE['entries'][name]['estimated_memory_bytes']
                       + report['worker_memory_overhead_bytes'])
            if not minimum <= row['estimated_bytes'] <= report['memory_budget_bytes']:
                raise ValueError('Benchmark memory estimate differs from validated inventory/admission capacity')
        def execute(row, slot):
            task = dict(row['task'], cpus=list(slot))
            task['config'] = dict(task['config'])
            placement = dict(host=report['hostname'], slurm_job_id=report['slurm_job_id'],
                             address=report['address'])
            task['execution_worker'] = placement
            write_json(Path(task['out']) / 'request.json', task)
            saved = runtime.launch(task, sys.executable, timeout, threads)
            saved = dict(saved, assigned_cpus=list(slot), execution_worker=placement)
            write_json(Path(task['out']) / 'result.json', saved)
            return dict(index=row['index'], result=saved)
        return parallel_map(tasks, execute, report['cpus'], threads=threads,
            memory_bytes=report['memory_budget_bytes'], workers=report['cpu_slots'],
            estimate=lambda row: row['estimated_bytes'])


class DaskBenchmarkPool:
    def __init__(self, config, manifest_path, cache_context, output_root):
        self.config = dict(config)
        self.manifest_path = str(Path(manifest_path).resolve())
        self.context = cache_context
        self.output_root = Path(output_root)
        self.count = _integer(config, 'dask_benchmark_workers', 2)
        self.minimum = _integer(config, 'dask_benchmark_min_workers', 1)
        if self.minimum > self.count:
            raise ValueError('dask_benchmark_min_workers must not exceed dask_benchmark_workers')
        self.startup_timeout = _integer(config, 'dask_benchmark_startup_timeout_seconds', 1800)
        self.heartbeat = float(config.get('execution_heartbeat_seconds', 10))
        if not math.isfinite(self.heartbeat) or self.heartbeat <= 0:
            raise ValueError('execution_heartbeat_seconds must be finite and positive')
        self.cluster = self.client = None
        self.workers, self.reports, self.futures = [], [], []
        self.closed = False
        atexit.register(self.close)

    def start(self):
        if self.closed:
            raise RuntimeError('CPU benchmark pool is closed')
        if self.workers:
            return self.reports
        try:
            print(f'Requesting {self.count} CPU benchmark worker jobs: '
                  f'{self.config.get("dask_benchmark_cpus_per_worker", 96)} cores and '
                  f'{self.config.get("dask_benchmark_memory_gib", 256)} GiB each; '
                  f'starting with at least {self.minimum} validated worker(s); '
                  f'waiting up to {self.startup_timeout}s for that minimum. '
                  f'Worker logs: {self.output_root / "dask_logs"}', flush=True)
            self.cluster = create_cluster(self.config, self.output_root)
            self.client = create_client(self.cluster)
            self.cluster.scale(jobs=self.count)
            self.client.wait_for_workers(self.minimum, timeout=self.startup_timeout)
            return self.refresh_workers()
        except BaseException:
            self.close()
            raise

    def refresh_workers(self):
        """Validate new arrivals between batches; never wait for the target count."""
        connected = scheduler_workers(self.client)
        missing = set(self.workers) - set(connected)
        if missing:
            raise RuntimeError(f'Validated CPU worker disappeared: {sorted(missing)}; '
                               f'scheduler workers: {sorted(connected)}')
        if not self.minimum <= len(connected) <= self.count:
            raise ValueError('Connected CPU benchmark worker count is outside minimum/target bounds')
        arrivals = sorted(set(connected) - set(self.workers))
        if arrivals:
            reports = self.client.run(validate_node, self.config, self.manifest_path, self.context,
                                      workers=arrivals)
            if set(reports) != set(arrivals):
                raise ValueError('Every arriving CPU benchmark worker must validate before execution')
            if any(report.get('transport_source_sha256') != digest(__file__) for report in reports.values()):
                raise ValueError('CPU benchmark transport sources differ across driver and workers')
            self.workers.extend(arrivals)
            self.reports.extend(reports[worker] for worker in arrivals)
            write_json(self.output_root / 'worker_reports.json', self.reports)
            for worker in arrivals:
                report = reports[worker]
                print(f'Validated CPU worker {report["slurm_job_id"]} on {report["hostname"]}: '
                      f'{report["cpu_slots"]} benchmark slots; '
                      f'{report["memory_budget_bytes"] / 1024**3:.1f} GiB admission budget', flush=True)
            print(f'CPU benchmark pool: {len(self.workers)}/{self.count} workers ready; '
                  f'up to {sum(report["cpu_slots"] for report in self.reports)} native benchmark slots',
                  flush=True)
        return self.reports

    def map(self, tasks, progress=None):
        tasks = list(tasks)
        if not tasks:
            return []
        indices = [row['index'] for row in tasks]
        if any(isinstance(index, bool) or not isinstance(index, int) for index in indices) \
                or sorted(indices) != list(range(len(tasks))):
            raise ValueError('Benchmark task indices must cover 0..N-1 exactly once')
        try:
            self.start()
            self.refresh_workers()
        except Exception as error:
            self.close()
            raise BenchmarkInfrastructureError(f'CPU benchmark infrastructure failed: {error}') from error
        workers = tuple(self.workers)
        batches = [tasks[index::len(workers)] for index in range(len(workers))]
        _, timeout = execution_limits(self.config)
        last_report = time.monotonic()
        deadline = last_report + len(tasks) * timeout + 60
        pending, results = {}, {}
        try:
            for worker, batch in zip(workers, batches):
                if not batch:
                    continue
                future = self.client.submit(run_node_batch, batch, self.config,
                    self.manifest_path, self.context, workers=[worker], allow_other_workers=False,
                    resources={'benchmark_batch': 1}, retries=0, pure=False)
                pending[worker] = (future, {row['index'] for row in batch})
                self.futures.append(future)
            while pending:
                previous_completed = len(results)
                connected = scheduler_workers(self.client)
                for worker, (future, expected) in list(pending.items()):
                    if worker not in connected and not future.done():
                        raise RuntimeError(f'Validated CPU worker disappeared: {worker}; '
                                           f'scheduler workers: {sorted(connected)}')
                    if future.done():
                        rows = future.result()
                        if len(rows) != len(expected) or {row['index'] for row in rows} != expected:
                            raise ValueError('CPU worker returned an incomplete benchmark batch')
                        for row in rows:
                            if row['index'] in results or row['index'] not in range(len(tasks)):
                                raise ValueError('CPU worker returned duplicate or unknown benchmark indices')
                            results[row['index']] = row['result']
                        pending.pop(worker)
                now = time.monotonic()
                if progress and (len(results) != previous_completed or now - last_report >= self.heartbeat):
                    progress(len(results), len(tasks), len(pending), len(tasks) - len(results), None)
                    last_report = now
                if pending:
                    if now >= deadline:
                        raise TimeoutError('CPU benchmark batches exceeded their bounded execution deadline')
                    time.sleep(1)
            if len(results) != len(tasks):
                raise ValueError('CPU workers returned incomplete benchmark coverage')
            self.futures.clear()
            return [results[index] for index in range(len(tasks))]
        except Exception as error:
            self.close()
            raise BenchmarkInfrastructureError(f'CPU benchmark infrastructure failed: {error}') from error
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.closed:
            return
        self.closed = True
        errors = []
        actions = []
        if self.client is not None:
            if self.futures:
                actions.append(lambda: self.client.cancel(self.futures, force=True))
            actions.append(self.client.close)
        if self.cluster is not None:
            actions.append(self.cluster.close)
        for action in actions:
            try:
                action()
            except Exception as error:
                errors.append(f'{type(error).__name__}: {error}')
        if errors:
            print(f'Owned CPU benchmark pool cleanup errors: {errors}', file=sys.stderr, flush=True)
