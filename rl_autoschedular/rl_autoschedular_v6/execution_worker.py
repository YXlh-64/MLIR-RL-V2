"""Bootstrap a fresh JIT interpreter before importing the agent or native stack.

Launch this file by path: ``python -m`` imports the package's Torch-dependent
__init__ before this bootstrap can restore the assigned CPU slot.
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback

_OUTPUT_CONFIGURED = False


def configure_native_output():
    """Keep Python and libc assertion messages in the durable file descriptors."""
    global _OUTPUT_CONFIGURED
    if _OUTPUT_CONFIGURED:
        return True
    import ctypes
    import faulthandler
    libc = ctypes.CDLL(None)
    libc.fflush(None)
    libc.setvbuf.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    libc.setvbuf.restype = ctypes.c_int
    for name in ('stdout', 'stderr'):
        stream = ctypes.c_void_p.in_dll(libc, name)
        if libc.setvbuf(stream, None, 2, 0) != 0:  # glibc _IONBF
            raise RuntimeError(f'Could not disable native {name} buffering')
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(line_buffering=True, write_through=True)
    faulthandler.enable(file=sys.stderr, all_threads=True)
    _OUTPUT_CONFIGURED = True
    return True


def _save_result(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as output:
        json.dump(result, output, allow_nan=False, indent=2)
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(path)


def _start_phase(result, path, name):
    metadata = result.setdefault('execution_metadata', {})
    metadata.update(active_phase=name, last_phase=name, phase_started_ns=time.perf_counter_ns())
    metadata.setdefault('phase_timings_ns', {})
    metadata.setdefault('completed_phases', [])
    _save_result(path, result)
    return time.perf_counter_ns()


def _finish_phase(result, path, name, started):
    metadata = result['execution_metadata']
    metadata['phase_timings_ns'][name] = time.perf_counter_ns() - started
    metadata['completed_phases'].append(name)
    metadata['active_phase'] = None
    _save_result(path, result)


def bootstrap_execution(request, result, result_path):
    started = _start_phase(result, result_path, 'bootstrap')
    metadata = result['execution_metadata']
    cpus, threads = request.get('execution_cpus'), request.get('execution_threads')
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if cpus is not None or threads is not None:
        if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1 \
                or not isinstance(cpus, list) or len(cpus) != threads or len(set(cpus)) != threads \
                or any(isinstance(cpu, bool) or not isinstance(cpu, int) or cpu < 0 for cpu in cpus):
            raise ValueError('Child bootstrap requires the complete assigned execution CPU slot')
        metadata['bootstrap_affinity_before'] = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, cpus)
        metadata['bootstrap_assigned_cpus'] = cpus
        metadata['bootstrap_affinity_after'] = sorted(os.sched_getaffinity(0))
        if set(metadata['bootstrap_affinity_after']) != set(cpus):
            raise RuntimeError('Could not restore the complete assigned CPU slot before native imports')
        for key in ('OMP_PLACES', 'KMP_AFFINITY', 'KMP_HW_SUBSET', 'GOMP_CPU_AFFINITY'):
            os.environ.pop(key, None)
        os.environ.update(OMP_NUM_THREADS='1', OMP_THREAD_LIMIT=str(threads), OMP_PROC_BIND='false',
            OMP_DYNAMIC='FALSE', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    package_path = Path(__file__).resolve()
    # Direct script launch exposes agent-local utils as a top-level package,
    # which shadows repository utils even when the repository is first.
    sys.path[:] = [entry for entry in sys.path
                   if Path(entry).resolve() != package_path.parent]
    sys.path[:0] = [str(package_path.parents[2]), str(package_path.parents[1])]
    metadata['environment_before_native_imports'] = {name: os.getenv(name) for name in
        ('OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'OMP_PROC_BIND', 'OMP_PLACES', 'CUDA_VISIBLE_DEVICES')}
    metadata['native_output_unbuffered'] = configure_native_output()
    _finish_phase(result, result_path, 'bootstrap', started)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--code-path', type=Path, required=True)
    parser.add_argument('--pipeline-path', type=Path, required=True)
    parser.add_argument('--result-path', type=Path, required=True)
    parser.add_argument('--execution-request-path', type=Path, required=True)
    args = parser.parse_args(argv)
    result = {}
    try:
        request = json.loads(args.execution_request_path.read_text())
        bootstrap_execution(request, result, args.result_path)
        started = _start_phase(result, args.result_path, 'native_imports')
        execution = importlib.import_module('rl_autoschedular_v6.execution')
        _finish_phase(result, args.result_path, 'native_imports', started)
        request.update(diagnostics_path=str(args.result_path), artifact_dir=str(args.result_path.parent))
        execution._exec_child_worker(args.code_path.read_text(), result,
            args.pipeline_path.read_text(), **request)
    except Exception as error:
        metadata = result.setdefault('execution_metadata', {})
        metadata.setdefault('failed_phase', metadata.get('active_phase'))
        result.update(success=False, error=f'{type(error).__name__}: {error}')
        traceback.print_exc()
    finally:
        _save_result(args.result_path, result)


if __name__ == '__main__':
    main()
