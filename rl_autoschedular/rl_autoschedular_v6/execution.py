"""Code execution and caching module for MLIR benchmarks.

This module handles the execution of transformed MLIR code, including bufferization,
lowering, and performance measurement. It manages an execution cache to avoid redundant
computations and interfaces with the MLIR execution engine to measure actual execution times.
"""

import os
import ctypes
import ctypes.util
import json
import math
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from contextlib import contextmanager
from statistics import median
import numpy as np
from mlir._mlir_libs._mlir.ir import Module, MemRefType, IntegerType, F64Type, F32Type  # type: ignore
from mlir.execution_engine import ExecutionEngine
from mlir.runtime import get_ranked_memref_descriptor, make_nd_memref_descriptor, as_ctype, ranked_memref_to_numpy
from mlir.passmanager import PassManager
from mlir.dialects.func import FuncOp
from mlir.ir import Context  # type: ignore
from typing import TYPE_CHECKING, Optional, Protocol, overload
from rl_autoschedular_v6.transforms import transform_bufferize_and_lower_v
from rl_autoschedular_v6.utils.singleton import Singleton
from scripts.utils.benchmark_cache import (CONTEXT_ENV, THREADS_ENV, cache_prefix,
    guard_cache_file, validate_cache_data)
from scripts.utils.benchmark_data import RESOURCE_PROTOCOL, positive_execution_threads

if TYPE_CHECKING:
    from rl_autoschedular_v6.actions import Action


# Shared by direct execution inside a benchmark worker and the standalone JIT worker.
_EXEC_PASS_PIPELINE = """builtin.module(
            canonicalize,
            buffer-deallocation-pipeline,
            convert-bufferization-to-memref,
            convert-linalg-to-loops,
            scf-forall-to-parallel,
            convert-scf-to-openmp,
            expand-strided-metadata,
            finalize-memref-to-llvm,
            convert-scf-to-cf,
            lower-affine,

            convert-openmp-to-llvm,
            convert-vector-to-llvm,
            convert-math-to-llvm,
            convert-math-to-libm,
            finalize-memref-to-llvm,
            convert-func-to-llvm,
            convert-index-to-llvm,
            convert-arith-to-llvm,
            convert-cf-to-llvm,

            reconcile-unrealized-casts,
            canonicalize,
            cse
        )"""


def _persist_execution_result(path, result):
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as output:
        json.dump(result, output, allow_nan=False, indent=2)
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(path)


class _ExecutionProgress:
    """Flush before native calls so a signal leaves the last active phase."""
    def __init__(self, result, path=None):
        self.result, self.path = result, path
        self.metadata = result.setdefault('execution_metadata', {})
        self.metadata.setdefault('phase_timings_ns', {})
        self.metadata.setdefault('completed_phases', [])

    def flush(self):
        _persist_execution_result(self.path, self.result)

    @contextmanager
    def stage(self, name):
        self.metadata.update(active_phase=name, last_phase=name, phase_started_ns=time.perf_counter_ns())
        self.flush()
        started = time.perf_counter_ns()
        try:
            yield
        except BaseException:
            self.metadata['failed_phase'] = name
            raise
        else:
            self.metadata['completed_phases'].append(name)
            self.metadata['active_phase'] = None
        finally:
            self.metadata['phase_timings_ns'][name] = time.perf_counter_ns() - started
            self.flush()


@contextmanager
def _execution_output(directory):
    """Capture native fd output inside an already isolated in-process worker."""
    directory = Path(directory)
    saved = [os.dup(1), os.dup(2)]
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        ctypes.CDLL(None).fflush(None)
        with (directory / 'stdout.log').open('wb') as stdout, (directory / 'stderr.log').open('wb') as stderr:
            os.dup2(stdout.fileno(), 1)
            os.dup2(stderr.fileno(), 2)
            try:
                yield
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
                ctypes.CDLL(None).fflush(None)
    finally:
        for target, original in zip((1, 2), saved):
            os.dup2(original, target)
            os.close(original)


def _exec_child_worker(code_str: str, result_dict: dict, pass_pipeline: str, *,
                       execution_cpus=None, execution_threads=None, diagnostics_path=None,
                       artifact_dir=None, input_specs=None, input_protocol=None, input_seed=42) -> None:
    """Run the MLIR lowering + execution in the isolated child process."""
    progress = _ExecutionProgress(result_dict, diagnostics_path)
    metadata = progress.metadata
    metadata.update(artifact_dir=str(artifact_dir) if artifact_dir is not None else None,
        input_protocol=input_protocol, input_specs=input_specs, input_seed=input_seed,
        timing_samples_ns=[], timing_note='invoke_1 may include lazy JIT materialization')
    if artifact_dir is not None:
        metadata.update(stdout_path=str(Path(artifact_dir) / 'stdout.log'),
                        stderr_path=str(Path(artifact_dir) / 'stderr.log'))
    progress.flush()
    try:
        if not metadata.get('native_output_unbuffered'):
            with progress.stage('native_output_setup'):
                from rl_autoschedular_v6.execution_worker import configure_native_output
                metadata['native_output_unbuffered'] = configure_native_output()
        if execution_cpus is not None or execution_threads is not None:
            threads = positive_execution_threads(execution_threads)
            cpus = list(execution_cpus or [])
            if len(cpus) != threads or len(set(cpus)) != threads or any(
                    isinstance(cpu, bool) or not isinstance(cpu, int) or cpu < 0 for cpu in cpus):
                raise ValueError('JIT execution requires exactly execution_threads distinct CPU IDs')
            # Imports can initialize Torch/libgomp and narrow the initial thread's
            # mask. Set the LLVM budget separately, then restore the assigned slot
            # in the actual JIT process immediately before LLVM initialization.
            for key in ('KMP_AFFINITY', 'KMP_HW_SUBSET', 'GOMP_CPU_AFFINITY'):
                os.environ.pop(key, None)
            os.environ.update(OMP_NUM_THREADS=str(threads), OMP_THREAD_LIMIT=str(threads),
                OMP_DYNAMIC='FALSE', OMP_PROC_BIND='close',
                OMP_PLACES=','.join('{' + str(cpu) + '}' for cpu in cpus),
                MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
            metadata.update(resource_protocol=RESOURCE_PROTOCOL, execution_threads=threads,
                assigned_cpus=cpus, affinity_before_llvm=sorted(os.sched_getaffinity(0)),
                environment={key: os.environ.get(key) for key in ('OMP_NUM_THREADS',
                    'OMP_THREAD_LIMIT', 'OMP_PLACES', 'OMP_PROC_BIND', 'OMP_DYNAMIC',
                    'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})
            from scripts.utils.benchmark_backends import initialize_mlir_openmp
            with progress.stage('llvm_openmp_initialization'):
                metadata['openmp_placement'] = initialize_mlir_openmp(cpus, threads)
                metadata['affinity_after_llvm_initialization'] = sorted(os.sched_getaffinity(0))
        with Context():
            with progress.stage('parse'):
                module = Module.parse(code_str)
            with progress.stage('bufferization'):
                transform_bufferize_and_lower_v(module)
            with progress.stage('pass_pipeline_parse'):
                pm = PassManager.parse(pass_pipeline, module.context)
            with progress.stage('input_preparation'):
                inputs, outs_struct = Execution._create_params(module, input_specs=input_specs,
                                                               input_seed=input_seed)
                args = Execution._convert_to_args(inputs, outs_struct)
            with progress.stage('lowering'):
                pm.run(module.operation)
            with progress.stage('jit'):
                execution_engine = ExecutionEngine(module, opt_level=3,
                    shared_libs=os.getenv("MLIR_SHARED_LIBS", "").split(","))

            try:
                times = []
                for sample in range(1, 3):
                    if input_protocol is not None:
                        with progress.stage(f'input_reset_{sample}'):
                            from scripts.utils.benchmark_inputs import fill_input
                            if input_specs is None or len(input_specs) != len(inputs):
                                raise ValueError('Explicit input protocol requires one original plan per argument')
                            for index, (array, spec) in enumerate(zip(inputs, input_specs)):
                                fill_input(array, spec, seed=input_seed, case=0, index=index)
                    with progress.stage(f'invoke_{sample}'):
                        execution_engine.invoke("main", *args)
                        delta = outs_struct.delta
                        if not _valid_timing(delta):
                            raise ValueError(f"Expected positive finite execution timing, got {delta!r}")
                        times.append(delta)
                        metadata['timing_samples_ns'].append(delta)
                    with progress.stage(f'cleanup_{sample}'):
                        outs_struct.free_outputs()
            finally:
                with progress.stage('final_cleanup'):
                    outs_struct.free_outputs()

            result_dict['delta'] = median(times)
            result_dict['success'] = True
    except Exception as e:
        result_dict['success'] = False
        result_dict['error'] = str(e)
        traceback.print_exc()
    finally:
        from scripts.utils.benchmark_runtime import thread_affinities
        try:
            metadata['thread_cpu_affinity'] = thread_affinities()
        except OSError as error:
            metadata['thread_affinity_error'] = str(error)
        progress.flush()


def _valid_timing(delta) -> bool:
    return (isinstance(delta, (int, float)) and not isinstance(delta, bool)
            and math.isfinite(delta) and delta > 0)


def _execution_result(result: dict) -> tuple[int, bool, Optional[str]]:
    """Validate the child protocol before a timing can become a training reward."""
    if not isinstance(result, dict):
        return -1, False, "Invalid execution result: expected a JSON object"
    if result.get('success') is not True:
        return -1, False, str(result.get('error') or 'Worker reported no successful execution')
    delta = result.get('delta')
    if not _valid_timing(delta):
        return -1, False, f"Expected positive finite execution timing, got {delta!r}"
    return delta, True, None


def _run_execution_process(command: list[str], result_path: Path, timeout_s: float) -> tuple[int, bool, Optional[str]]:
    """Run one fresh interpreter with a bounded lifetime and an owned process group.

    File-backed diagnostics/result transport deliberately avoid stdout/stderr pipes:
    unrelated compiler children must never keep another task's communication open.
    """
    started = time.monotonic()
    process = None
    timed_out = False
    failure = None
    result_path = Path(result_path)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    stdout_path, stderr_path = result_path.parent / 'stdout.log', result_path.parent / 'stderr.log'
    env = dict(os.environ, PYTHONUNBUFFERED='1', CUDA_VISIBLE_DEVICES='')
    if '--execution-request-path' in command:
        request = json.loads(Path(command[command.index('--execution-request-path') + 1]).read_text())
        if request.get('execution_threads') is not None:
            threads = positive_execution_threads(request['execution_threads'])
            for key in ('OMP_PLACES', 'KMP_AFFINITY', 'KMP_HW_SUBSET', 'GOMP_CPU_AFFINITY'):
                env.pop(key, None)
            env.update(OMP_NUM_THREADS='1', OMP_THREAD_LIMIT=str(threads), OMP_PROC_BIND='false',
                OMP_DYNAMIC='FALSE', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    with stdout_path.open('w+b') as stdout, stderr_path.open('w+b') as stderr:
        try:
            process = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                close_fds=True, start_new_session=True, env=env,
            )
            try:
                process.wait(timeout=max(0.001, timeout_s - (time.monotonic() - started)))
            except subprocess.TimeoutExpired:
                timed_out = True
        except OSError as error:
            failure = f"Could not start execution worker: {error}"
        finally:
            if process is not None:
                # Also reap descendants left behind by a crashed/exited parent.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    failure = 'Execution worker did not exit after SIGKILL'

        elapsed = time.monotonic() - started
        tails = {}
        for name, stream in (('stdout', stdout), ('stderr', stderr)):
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - 8192))
            tails[name] = stream.read().decode('utf-8', errors='replace').strip()
        try:
            saved = json.loads(result_path.read_text())
        except (OSError, ValueError):
            saved = {}
        metadata = saved.get('execution_metadata', {}) if isinstance(saved, dict) else {}
        if not isinstance(metadata, dict):
            metadata = {}
        active_phase = metadata.get('active_phase') or metadata.get('failed_phase') or metadata.get('last_phase')
        result = (-1, False, None)
        status = f"elapsed {elapsed:.3f}s"
        if process is not None:
            status += f", exit code {process.returncode}"
        if timed_out:
            failure = f"Execution timed out after {timeout_s:g}s ({status})"
        elif failure:
            failure = f"{failure} ({status})"
        elif process.returncode != 0:
            failure = f"Execution worker failed ({status})"
        else:
            try:
                result = _execution_result(json.loads(result_path.read_text()))
            except (OSError, ValueError) as error:
                result = (-1, False, f"Missing or invalid execution result: {error}")
            if not result[1]:
                failure = f"{result[2]} ({status})"
        process_status = 'measured' if result[1] else 'error'
        if timed_out:
            process_status = 'timeout'
        elif process is not None and process.returncode is not None and process.returncode < 0:
            process_status = 'crash'
        _persist_execution_result(result_path.parent / 'supervisor.json', dict(
            status=process_status,
            process_exitcode=process.returncode if process is not None else None,
            elapsed_seconds=elapsed, timeout_seconds=timeout_s, active_phase=active_phase,
            stdout_path=str(stdout_path), stderr_path=str(stderr_path),
            stdout_tail=tails['stdout'], stderr_tail=tails['stderr'], error=failure))
        if result[1]:
            return result
        if active_phase:
            failure += f'; last execution phase: {active_phase}'
        for name in ('stdout', 'stderr'):
            if tails[name]:
                failure += f'; {name}: {tails[name]}'
        return -1, False, failure


class OutputsStructure(Protocol):
    """Placeholder for structure used as output of MLIR execution.

    Note:
        Used for type hinting only. The actual structure is defined
        inside [create_params()][..Execution._create_params].

    Attributes:
        delta: Execution time in nanoseconds.
    """

    delta: int

    def get_results(self) -> list[np.ndarray]:
        """Returns the output arrays as numpy arrays

        Returns:
            List of numpy arrays
        """
        ...

    def free_outputs(self):
        """Frees the output arrays"""
        ...


class Execution(metaclass=Singleton):
    """Class that deals with code execution and cache management

    Attributes:
        exec_data_file: Path to the local file where exec data is cached
        main_exec_data: External exec data that was read at the beginning of training
    """

    exec_data_file: str
    main_exec_data: Optional[dict[str, dict[str, int]]]

    @overload
    def __init__(self):
        """Get already existing instance"""
        ...

    @overload
    def __init__(self, exec_data_file: str):
        """Initialize a new first instance without main exec data

        Args:
            exec_data_file: Path to the local file where exec data is cached
        """
        ...

    @overload
    def __init__(self, exec_data_file: str, main_exec_data: dict[str, dict[str, int]]):
        """Initialize a new first instance

        Args:
            exec_data_file: Path to the local file where exec data is cached
            main_exec_data: External exec data that was read at the beginning of training
        """
        ...

    def __init__(self, exec_data_file: Optional[str] = None, main_exec_data: Optional[dict[str, dict[str, int]]] = None, *, in_process: bool = False,
                 execution_cpus=None, execution_threads=None, execution_artifact_dir=None,
                 execution_timeout_seconds=None, input_specs=None, input_protocol=None, input_seed=42):
        """Initialize a new instance

        Args:
            exec_data_file: Path to the local file where exec data is cached
            main_exec_data: External exec data that was read at the beginning of training
            in_process: Run JIT directly only inside an already isolated benchmark worker.
                The caller must bound and supervise that worker's complete lifetime.
            execution_cpus: Exact disjoint physical-core slot assigned by admission.
            execution_threads: Benchmark LLVM team budget, separate from policy Torch threads.
            execution_artifact_dir: Optional durable parent for per-invocation logs/progress.
            execution_timeout_seconds: Optional fresh-child limit; None keeps legacy environment defaults.
            input_specs: Argument roles/initializers derived from the original benchmark.
            input_protocol: Explicit shared initializer protocol; None preserves legacy zeros.
        """
        if exec_data_file is None:
            raise Exception("No existing instance of class Execution has been found")

        self.exec_data_file = exec_data_file
        self.main_exec_data = main_exec_data
        self.in_process = in_process
        self.execution_artifact_dir = Path(execution_artifact_dir) if execution_artifact_dir is not None else None
        self.execution_count = 0
        try:
            self.execution_timeout_seconds = (positive_execution_threads(execution_timeout_seconds)
                                               if execution_timeout_seconds is not None else None)
        except ValueError as error:
            raise ValueError('execution_timeout_seconds must be a positive integer') from error
        if isinstance(input_seed, bool) or not isinstance(input_seed, int) or input_seed < 0:
            raise ValueError('input_seed must be a nonnegative integer')
        if input_protocol is not None:
            from scripts.utils.benchmark_inputs import INPUT_PROTOCOL
            if input_protocol != INPUT_PROTOCOL:
                raise ValueError('Unsupported benchmark input protocol')
        elif input_specs is not None:
            raise ValueError('Explicit input_specs require an input_protocol')
        self.input_specs = input_specs
        self.input_protocol = input_protocol
        self.input_seed = input_seed
        self._active_input_specs = input_specs
        configured_threads = execution_threads if execution_threads is not None else os.getenv(THREADS_ENV)
        self.execution_threads = (positive_execution_threads(int(configured_threads))
                                  if isinstance(configured_threads, str) else
                                  positive_execution_threads(configured_threads)
                                  if configured_threads is not None else None)
        self.execution_cpus = list(execution_cpus) if execution_cpus is not None else None
        if self.execution_cpus is not None and (self.execution_threads is None or
                len(self.execution_cpus) != self.execution_threads or
                len(set(self.execution_cpus)) != self.execution_threads):
            raise ValueError('Execution CPU slot must match execution_threads')
        self.cache_context = json.loads(os.environ[CONTEXT_ENV]) if os.getenv(CONTEXT_ENV) else None
        self.cache_key_prefix = cache_prefix(self.cache_context) if self.cache_context else ''
        if self.cache_context:
            if self.execution_threads != self.cache_context['execution_threads']:
                raise ValueError('Execution thread budget differs from cache context')
            if (self.input_protocol is not None or 'input_protocol' in self.cache_context
                    or self.cache_context.get('schema') == 2) and self.input_protocol != self.cache_context.get('input_protocol'):
                raise ValueError('Execution input protocol differs from cache context')
            if (self.input_protocol is not None or 'input_seed' in self.cache_context
                    or self.cache_context.get('schema') == 2) and self.input_seed != self.cache_context.get('input_seed'):
                raise ValueError('Execution input seed differs from cache context')
            if exec_data_file:
                guard_cache_file(exec_data_file, self.cache_context)
            if main_exec_data is not None:
                validate_cache_data(main_exec_data, self.cache_context, 'external execution cache')
        # An explicit multithread baseline can run without a timing cache context;
        # it must never interpret historical action-only keys as measured timings.
        self.cache_disabled = self.execution_threads is not None and self.execution_threads > 1 and not self.cache_context
        self.last_execution_metadata = {}
        self.cache: Optional[dict[str, dict[str, int]]] = None  # in-memory snapshot, None = read file per lookup

    def refresh_cache(self):
        """Load exec_data_file into memory once. On failure keep self.cache=None (file fallback)."""
        try:
            with open(self.exec_data_file, "r") as file:
                self.cache = json.load(file)
            if self.cache_context:
                validate_cache_data(self.cache, self.cache_context, self.exec_data_file)
        except Exception:
            if self.cache_context:
                raise
            self.cache = None

    def execute_code(self, module: Module, bench_name: str, seq: list[list['Action']], root_exec_time: Optional[int] = None) -> tuple[int, bool, bool, Optional[str]]:
        """Executes the given MLIR module and measures execution time.

        Checks the execution cache first for code matching this sequence. If not found,
        applies bufferization and lowering transforms before executing the code.
        Uses a fresh interpreter unless already inside an isolated benchmark worker.

        Args:
            module: The MLIR module to execute.
            bench_name: The benchmark name for cache management.
            seq: The sequence of transformations applied to reach this code.
            root_exec_time: The unoptimized execution time in nanoseconds (for timeout calibration).

        Returns:
            tuple[int, bool, bool, Optional[str]]: (execution time, success, cache miss, error message)
        """
        code_cache_key = self.get_code_cache_key(seq)
        cache_exec_time = self.__check_execution_cache(bench_name, code_cache_key)
        if cache_exec_time is not None:
            return cache_exec_time, True, False, None
        if self.input_protocol is not None and self.input_specs is None:
            from scripts.utils.benchmark_inputs import analyze_inputs
            self._active_input_specs = analyze_inputs(str(module), benchmark_name=bench_name)
        else:
            self._active_input_specs = self.input_specs

        # Dynamic timeout based on original execution time, hard-capped so a
        # pathological compile can never hang a worker forever. The cap is
        # env-overridable for large full models (default preserves behavior).
        # NOTE: the child compiles (bufferize + lower + LLVM -O3 JIT) AND runs
        # inside one process timeout window. For gpt2-scale modules JIT alone takes
        # ~90 min while root exec is ~7s, so a pure run-time calibration
        # (5x) would kill every eval at 300s. COMPILE_MIN_TIMEOUT floors the
        # window for slow compiles; default 300 preserves legacy behavior.
        min_timeout = int(os.environ.get("MIN_EXEC_TIMEOUT", "300"))
        max_timeout = int(os.environ.get("MAX_EXEC_TIMEOUT", "300"))
        compile_floor = int(os.environ.get("COMPILE_MIN_TIMEOUT", "300"))
        timeout_s = max_timeout
        if root_exec_time and root_exec_time > 0:
            timeout_s = min(
                max_timeout,
                max(min_timeout, compile_floor, int((root_exec_time / 1e9) * 5)),
            )
        if self.execution_timeout_seconds is not None:
            timeout_s = self.execution_timeout_seconds

        real_exec_time, success, error_msg = self.__execute_bufferized_code_wrapper(module, timeout_s)
        return real_exec_time, success, True, error_msg

    def update_execution_cache(self, new_data: dict[str, dict[str, int]]):
        """Update the temp execution cache with the new data.

        Args:
            new_data: The new data to update.
        """
        if not self.exec_data_file:
            raise Exception("Execution data file not provided")
        if self.cache_disabled:
            raise ValueError('Multithread timing caches require a validated execution resource context')
        if self.cache_context:
            validate_cache_data(new_data, self.cache_context, 'new execution timings')

        with open(self.exec_data_file, "r") as file:
            data: dict[str, dict[str, int]] = json.load(file)
        if self.cache_context:
            validate_cache_data(data, self.cache_context, self.exec_data_file)

        for bench_name, bench_data in new_data.items():
            if bench_name not in data:
                data[bench_name] = {}
            data[bench_name].update(bench_data)

        try:
            with open(self.exec_data_file + ".tmp", "w") as file:
                json.dump(data, file, indent=2)
                file.flush()
                os.fsync(file.fileno())
            os.replace(self.exec_data_file + ".tmp", self.exec_data_file)
        finally:
            if os.path.exists(self.exec_data_file + ".tmp"):
                os.remove(self.exec_data_file + ".tmp")

    def get_code_cache_key(self, seq: list[list['Action']]) -> str:
        """Get the code cache key for the given operation state.

        Args:
            seq: The sequence of transformations applied to reach this code.

        Returns:
            the code cache key.
        """
        ops_codes = []
        for op_seq in seq:
            # TODO: There might be edge cases where part of a seq is invalid `env.py:301`
            ops_codes.append(''.join(map(str, op_seq)))

        return getattr(self, 'cache_key_prefix', '') + '|'.join(ops_codes)

    def __execute_bufferized_code_wrapper(self, module: Module, timeout_s: int):
        """Execute through the benchmark ABI; preserve primary failures unchanged."""
        code_str = str(module)
        if self.in_process:
            with self.__execution_directory() as directory:
                result = dict(execution_metadata=dict(artifact_dir=str(directory)))
                (directory / 'input.mlir').write_text(code_str)
                with _execution_output(directory):
                    _exec_child_worker(code_str, result, _EXEC_PASS_PIPELINE,
                        execution_cpus=self.execution_cpus, execution_threads=self.execution_threads,
                        diagnostics_path=directory / 'result.json', artifact_dir=directory,
                        input_specs=self._active_input_specs, input_protocol=self.input_protocol,
                        input_seed=self.input_seed)
                self.last_execution_metadata = result.get('execution_metadata', {})
                return _execution_result(result)
        return self.__execute_bufferized_code_isolated(code_str, timeout_s)

    @contextmanager
    def __execution_directory(self):
        if self.execution_artifact_dir is None:
            with tempfile.TemporaryDirectory(prefix='v6_execution_') as temporary:
                yield Path(temporary)
            return
        self.execution_artifact_dir.mkdir(parents=True, exist_ok=True)
        while True:
            self.execution_count += 1
            directory = self.execution_artifact_dir / f'execution_{self.execution_count:06d}'
            try:
                directory.mkdir()
                break
            except FileExistsError:
                continue  # Preserve a previous attempt, including incomplete diagnostics.
        yield directory

    def __execute_bufferized_code_isolated(self, code_str: str, timeout_s: int) -> tuple[int, bool, Optional[str]]:
        """Lowers and runs MLIR in a fresh Python interpreter, never a forked manager."""
        with self.__execution_directory() as directory:
            code_path = directory / 'input.mlir'
            pipeline_path = directory / 'pipeline.txt'
            result_path = directory / 'result.json'
            request_path = directory / 'execution_request.json'
            code_path.write_text(code_str)
            pipeline_path.write_text(_EXEC_PASS_PIPELINE)
            request_path.write_text(json.dumps(dict(execution_cpus=self.execution_cpus,
                execution_threads=self.execution_threads, diagnostics_path=str(result_path),
                artifact_dir=str(directory), input_specs=self._active_input_specs,
                input_protocol=self.input_protocol, input_seed=self.input_seed)))
            command = [
                sys.executable, '-u', str(Path(__file__).with_name('execution_worker.py')),
                '--code-path', str(code_path), '--pipeline-path', str(pipeline_path),
                '--result-path', str(result_path),
                '--execution-request-path', str(request_path),
            ]
            result = _run_execution_process(command, result_path, timeout_s)
            if result_path.exists():
                try:
                    self.last_execution_metadata = json.loads(result_path.read_text()).get('execution_metadata', {})
                except (OSError, ValueError):
                    self.last_execution_metadata = {}
            return result

    def __check_execution_cache(self, bench_name: str, cache_key: str) -> Optional[int]:
        """Check the execution cache for the given operation state.

        Args:
            bench_name: The benchmark name to check.
            cache_key: The cache key to check.

        Returns:
            the execution time in nanoseconds if the operation is found in the cache, otherwise None.
        """
        if self.cache_disabled:
            return None
        # Start by checking the main execution data
        if self.main_exec_data and bench_name in self.main_exec_data and cache_key in self.main_exec_data[bench_name]:
            return self.main_exec_data[bench_name][cache_key]

        # In-memory snapshot (refresh_cache) — avoids re-parsing the file per lookup
        if self.cache is not None:
            if bench_name in self.cache and cache_key in self.cache[bench_name]:
                return self.cache[bench_name][cache_key]
            return None

        # If no hit in the main cache file, check the temporary cache file
        if not self.exec_data_file:
            return None

        with open(self.exec_data_file, "r") as file:
            data: dict[str, dict[str, int]] = json.load(file)
        if self.cache_context:
            validate_cache_data(data, self.cache_context, self.exec_data_file)

        if bench_name in data and cache_key in data[bench_name]:
            return data[bench_name][cache_key]

        # No hit in both cache files
        return None

    @staticmethod
    def _create_params(module: Module, input_specs=None, input_seed=42) -> tuple[list[np.ndarray], OutputsStructure]:
        """Creates the input and output parameters for the given MLIR module.

        Args:
            module: The MLIR module to create the parameters for.

        Returns:
            The list of inputs as numpy arrays
            The outputs structure (output arrays + delta)
        """
        def __get_dtype(memref_type: MemRefType):
            et = memref_type.element_type
            match et:
                case F32Type():
                    np_dtype = np.float32
                case F64Type():
                    np_dtype = np.float64
                case IntegerType():
                    match et.width:
                        case 32:
                            np_dtype = np.int32
                        case 64:
                            np_dtype = np.int64
                        case _:
                            raise Exception(f'unexpected element type {et}')
                case _:
                    raise Exception(f'unexpected element type {et}')
            return np_dtype

        # Get the main function
        main_func = next(op for op in module.body.operations if isinstance(op, FuncOp) and (op.name.value == 'main'))

        # Create input params
        inputs: list[np.ndarray] = []
        if input_specs is not None and len(input_specs) != len(main_func.type.inputs):
            raise ValueError('Input plan argument count differs from the lowered benchmark ABI')
        for index, input_type in enumerate(main_func.type.inputs):
            assert isinstance(input_type, MemRefType), f'unexpected input type {input_type}'
            in_arr = np.zeros(input_type.shape, dtype=__get_dtype(input_type))
            if input_specs is not None:
                from scripts.utils.benchmark_inputs import fill_input
                fill_input(in_arr, input_specs[index], seed=input_seed, case=0, index=index)
            inputs.append(in_arr)

        # Create results arg
        res_types = main_func.type.results

        exec_time_type = res_types[-1]
        if not (isinstance(exec_time_type, IntegerType) and exec_time_type.width == 64):
            raise Exception(f'unexpected exec time type {exec_time_type}')

        out_fields: list[tuple[str, type[ctypes.Structure]]] = []
        for i, out_type in enumerate(res_types[:-1]):
            assert isinstance(out_type, MemRefType), f'unexpected output type {out_type}'
            descriptor_type = make_nd_memref_descriptor(out_type.rank, as_ctype(__get_dtype(out_type)))
            out_fields.append((f'out_{i}', descriptor_type))

        class _OutputsStructure(ctypes.Structure):
            _fields_ = [
                *out_fields,
                ("delta", ctypes.c_int64)
            ]
            delta: int

            def get_results(self):
                res: list[np.ndarray] = []
                for field_name, _ in out_fields:
                    out_array = ranked_memref_to_numpy([getattr(self, field_name)])
                    res.append(out_array.copy())
                return res

            def free_outputs(self):
                # Results can borrow an input or share an owned allocation.
                # Match the comparison runner's ownership rule before resetting
                # the original inputs for the next timing invocation.
                borrowed = [(array.ctypes.data, array.ctypes.data + max(1, array.nbytes))
                            for array in inputs]
                seen = set()
                for field_name, mem_desc_T in out_fields:
                    memref_descriptor: ctypes.Structure = getattr(self, field_name)
                    allocated_ptr: Optional[ctypes.c_longlong] = getattr(memref_descriptor, 'allocated', None)

                    address = ctypes.cast(allocated_ptr, ctypes.c_void_p).value if allocated_ptr else None
                    if address and address not in seen and not any(lo <= address < hi for lo, hi in borrowed):
                        Execution.free_pointer(ctypes.c_void_p(address))
                        seen.add(address)
                    setattr(self, field_name, mem_desc_T())

        outputs_structure = _OutputsStructure()
        for i, (field_name, field_type) in enumerate(out_fields):
            out_arg = field_type()
            setattr(outputs_structure, field_name, out_arg)

        return inputs, outputs_structure

    @staticmethod
    def _convert_to_args(inputs: list[np.ndarray], outputs_structure: OutputsStructure) -> list:
        """Converts input arrays and output structure into ctypes arguments for MLIR execution.

        Prepares arguments in the format required by the MLIR execution engine. Each argument
        is a double pointer (pointer to pointer) to allow proper handling in the C calling
        convention.

        Args:
            inputs: List of input numpy arrays to be passed to the MLIR kernel.
            outputs_structure: ctypes Structure containing output memref descriptors and
                execution time.

        Returns:
            List of double pointers to ctypes Structures suitable for passing to ExecutionEngine.invoke().
        """
        args: list[ctypes._Pointer[ctypes._Pointer[ctypes.Structure]]] = []
        args.append(ctypes.pointer(ctypes.pointer(outputs_structure)))
        for in_arr in inputs:
            args.append(ctypes.pointer(ctypes.pointer(
                get_ranked_memref_descriptor(in_arr)
            )))
        return args

    @staticmethod
    def free_pointer(ptr: ctypes.c_void_p):
        """Free the memory pointed to by the given pointer using the C standard library.

        Args:
            ptr: The pointer to free.
        """
        # Find the C standard library
        libc_path = ctypes.util.find_library('c')
        if not libc_path:
            raise RuntimeError("C standard library not found.")
        libc = ctypes.CDLL(libc_path)

        # Define the signature for free
        free = libc.free
        free.argtypes = [ctypes.c_void_p]
        free.restype = None

        # Call free
        free(ptr)
