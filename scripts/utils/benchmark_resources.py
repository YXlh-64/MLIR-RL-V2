"""Allocation-aware CPU/RAM admission and training baseline validation."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time
from scripts.utils.benchmark_data import (TRAINING_PROTOCOL, RESOURCE_PROTOCOL, digest,
    source_fingerprint, execution_runtime_fingerprint, compiler_fingerprint,
    positive_execution_threads, training_measurement_protocol)

CPU_SYSFS = Path('/sys/devices/system/cpu')


def allocated_logical_cpus():
    return sorted(os.sched_getaffinity(0))


def allocated_cpus():
    """One allocated logical CPU per physical core, ordered by NUMA node.

    Reuse Experiment 01's (package, core) selection. Fail if topology cannot be
    established instead of silently allocating SMT siblings as distinct cores.
    """
    chosen = {}
    for cpu in allocated_logical_cpus():
        base = CPU_SYSFS / f'cpu{cpu}'
        topology = base / 'topology'
        try:
            key = ((topology / 'physical_package_id').read_text().strip(),
                   (topology / 'core_id').read_text().strip())
            if not all(key):
                raise ValueError('Empty physical-core identifier')
        except (OSError, ValueError) as error:
            raise ValueError(f'Cannot determine physical-core topology for CPU {cpu}') from error
        nodes = sorted(int(path.name[4:]) for path in base.glob('node[0-9]*'))
        chosen.setdefault(key, (nodes[0] if nodes else 0, cpu))
    cpus = [cpu for _, cpu in sorted(chosen.values())]
    if os.getenv('SLURM_JOB_ID'):
        try:
            reserved = positive_execution_threads(os.getenv('SLURM_CPUS_PER_TASK'))
        except ValueError as error:
            raise ValueError('Slurm execution requires a positive SLURM_CPUS_PER_TASK; '
                             'run an explicitly sized srun --cpu-bind=cores step') from error
        if len(cpus) > reserved:
            raise ValueError(f'Affinity exposes {len(cpus)} physical cores but Slurm reserves '
                             f'{reserved} CPUs per task; run srun --cpu-bind=cores '
                             'so benchmark slots stay inside the reserved resources')
    return cpus


def evaluation_resources(entries, correctness_cases, budget):
    estimates = {e['id']: e['input_bytes'] * (correctness_cases + 5) + 512 * 1024**2
                 for e in entries}
    return dict(estimated_input_fixture_bytes=sum(e['input_bytes'] for e in entries) * correctness_cases,
                above_memory_budget=[name for name, size in estimates.items() if size > budget],
                largest_estimated_working_set_bytes=max(estimates.values(), default=0))


def cpu_model():
    for line in Path('/proc/cpuinfo').read_text().splitlines():
        if line.startswith('model name'):
            return line.split(':', 1)[1].strip()
    return 'unknown'


def memory_budget(gib=None, reserve_gib=8):
    if gib is None:
        candidates = []
        if os.getenv('SLURM_MEM_PER_NODE'):
            candidates.append(int(os.environ['SLURM_MEM_PER_NODE']) * 1024**2)
        for name in ('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory/memory.limit_in_bytes'):
            try:
                value = Path(name).read_text().strip()
                if value != 'max' and int(value) < 2**60:
                    candidates.append(int(value))
            except (OSError, ValueError):
                pass
        if not candidates and os.getenv('SLURM_JOB_ID'):
            result = subprocess.run(['scontrol', 'show', 'job', os.environ['SLURM_JOB_ID'], '-o'],
                                    capture_output=True, text=True, timeout=15)
            match = re.search(r'MinMemoryNode=(\d+)([MGT])', result.stdout)
            if match:
                candidates.append(int(match[1]) * {'M': 1024**2, 'G': 1024**3, 'T': 1024**4}[match[2]])
        if not candidates:
            raise ValueError('Cannot determine allocation RAM; pass --memory-gib explicitly')
        total = min(candidates)
    else:
        total = int(gib * 1024**3)
    available = total - int(reserve_gib * 1024**3)
    if available <= 0:
        raise ValueError('RAM budget must exceed the reserved memory')
    return available


def parallel_map(items, function, cpus, threads=1, memory_bytes=2**63,
                 estimate=lambda _: 1, workers=None, progress=None, heartbeat_seconds=10):
    """Ordered results; disjoint CPU slots and memory-weighted task admission."""
    threads = positive_execution_threads(threads)
    if len(set(cpus)) != len(cpus):
        raise ValueError('Worker CPU slots require distinct CPU IDs')
    if threads > len(cpus):
        raise ValueError('Worker threads must fit the allocated physical cores')
    if workers is not None:
        workers = positive_execution_threads(workers)
    count = min(len(cpus) // threads, workers if workers is not None else len(cpus))
    if count < 1:
        raise ValueError('At least one worker is required')
    if progress is not None and (not math.isfinite(heartbeat_seconds) or heartbeat_seconds <= 0):
        raise ValueError('Heartbeat interval must be finite and positive')
    slots = [cpus[i * threads:(i + 1) * threads] for i in range(count)]
    pending = list(enumerate(items))
    results = [None] * len(pending)
    running, used = {}, 0
    total, completed, last_report = len(pending), 0, time.monotonic()
    with ThreadPoolExecutor(max_workers=count) as pool:
        while pending or running:
            for index, item in list(pending):
                weight = max(1, int(estimate(item)))
                if weight > memory_bytes:
                    results[index] = dict(status='resource_limit', estimated_bytes=weight,
                                          budget_bytes=memory_bytes,
                                          reason='Estimated working set exceeds allocation budget')
                    pending.remove((index, item))
                    completed += 1
                elif slots and used + weight <= memory_bytes:
                    slot = slots.pop(0)
                    future = pool.submit(function, item, slot)
                    running[future] = (index, slot, weight)
                    used += weight
                    pending.remove((index, item))
            if running:
                done, _ = wait(running, return_when=FIRST_COMPLETED,
                               timeout=heartbeat_seconds if progress is not None else None)
                for future in done:
                    index, slot, weight = running.pop(future)
                    results[index] = future.result()
                    used -= weight
                    slots.append(slot)
                    completed += 1
            now = time.monotonic()
            if progress is not None and (completed == total or now - last_report >= heartbeat_seconds):
                progress(completed, total, len(running), len(pending), used)
                last_report = now
    return results


def validate_training_baseline(path, manifest, expected_threads=None, *,
                               expected_input_protocol=None, expected_input_seed=None,
                               expected_manifest_sha256=None, check_cpu_model=True):
    """Validate timings; only a remote GPU driver may defer CPU identity to workers."""
    path = Path(path)
    metadata = json.loads(Path(str(path) + '.metadata.json').read_text())
    expected_protocol = training_measurement_protocol(dict(benchmark_input_protocol=expected_input_protocol))
    if metadata.get('measurement_protocol') != expected_protocol \
            or metadata.get('input_protocol') != expected_input_protocol:
        raise ValueError('Baseline input/measurement protocol differs from this training configuration')
    if expected_input_protocol is not None and expected_input_seed is not None \
            and metadata.get('input_seed') != expected_input_seed:
        raise ValueError('Baseline input seed differs from this training configuration')
    if metadata.get('resource_protocol') != RESOURCE_PROTOCOL:
        raise ValueError('Baseline resource protocol differs; regenerate baselines in a new directory')
    threads = positive_execution_threads(metadata.get('execution_threads'))
    if expected_threads is not None and threads != positive_execution_threads(expected_threads):
        raise ValueError('Training baseline thread budget differs from execution_threads')
    values = json.loads(path.read_text())
    missing = [e['id'] for e in manifest['entries'] if not isinstance(values.get(e['id']), (float, int))
               or not math.isfinite(values[e['id']]) or values[e['id']] <= 0]
    if missing:
        raise ValueError(f'{len(missing)} inventory rows lack successful training baselines; see baseline coverage.json')
    if check_cpu_model and metadata.get('cpu_model') != cpu_model():
        raise ValueError('Training baseline CPU model differs from this allocation; regenerate baselines')
    if metadata.get('inventory_sha256') != manifest.get('inventory_sha256'):
        raise ValueError('Training baseline inventory differs from the prepared inventory')
    if expected_manifest_sha256 is not None and metadata.get('manifest_sha256') != expected_manifest_sha256:
        raise ValueError('Training baseline manifest differs from the prepared benchmark membership')
    if metadata.get('preprocess') != 'standard' or os.getenv('DISABLE_IMG2COL', '0') == '1':
        raise ValueError('Training requires standard preprocessing')
    implementation = metadata['implementation']
    if metadata.get('agent_sources') != source_fingerprint(implementation):
        raise ValueError('Training baseline agent sources changed; regenerate baselines')
    if metadata.get('execution_runtime_sources') != execution_runtime_fingerprint():
        raise ValueError('Training baseline execution runtime changed; regenerate baselines')
    if metadata.get('compiler') != compiler_fingerprint():
        raise ValueError('Training baseline compiler/tools differ; regenerate baselines')
    for e in manifest['entries']:
        if digest(e['source']) != e['sha256']:
            raise ValueError(f"Benchmark source changed: {e['source']}")
    return metadata
