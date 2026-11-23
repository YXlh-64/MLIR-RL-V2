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


def _exec_child_worker(code_str: str, result_dict: dict, pass_pipeline: str) -> None:
    """Run the MLIR lowering + execution in the isolated child process."""
    try:
        with Context():
            module = Module.parse(code_str)
            transform_bufferize_and_lower_v(module)
            pm = PassManager.parse(pass_pipeline, module.context)

            inputs, outs_struct = Execution._create_params(module)
            args = Execution._convert_to_args(inputs, outs_struct)

            pm.run(module.operation)
            execution_engine = ExecutionEngine(
                module,
                opt_level=3,
                shared_libs=os.getenv("MLIR_SHARED_LIBS", "").split(","),
            )

            try:
                times = []
                for _ in range(2):
                    execution_engine.invoke("main", *args)
                    outs_struct.free_outputs()
                    delta = outs_struct.delta
                    if not _valid_timing(delta):
                        raise ValueError(f"Expected positive finite execution timing, got {delta!r}")
                    times.append(delta)
            finally:
                outs_struct.free_outputs()

            result_dict['delta'] = median(times)
            result_dict['success'] = True
    except Exception as e:
        result_dict['success'] = False
        result_dict['error'] = str(e)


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
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        try:
            process = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                close_fds=True, start_new_session=True,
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
        stderr.seek(0, os.SEEK_END)
        stderr.seek(max(0, stderr.tell() - 8192))
        diagnostic = stderr.read().decode('utf-8', errors='replace').strip()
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
                result = _execution_result(json.loads(Path(result_path).read_text()))
            except (OSError, ValueError) as error:
                result = (-1, False, f"Missing or invalid execution result: {error}")
            if result[1]:
                return result
            failure = f"{result[2]} ({status})"
        if diagnostic:
            failure += f"; stderr: {diagnostic}"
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

    def __init__(self, exec_data_file: Optional[str] = None, main_exec_data: Optional[dict[str, dict[str, int]]] = None, *, in_process: bool = False):
        """Initialize a new instance

        Args:
            exec_data_file: Path to the local file where exec data is cached
            main_exec_data: External exec data that was read at the beginning of training
            in_process: Run JIT directly only inside an already isolated benchmark worker.
                The caller must bound and supervise that worker's complete lifetime.
        """
        if exec_data_file is None:
            raise Exception("No existing instance of class Execution has been found")

        self.exec_data_file = exec_data_file
        self.main_exec_data = main_exec_data
        self.in_process = in_process
        self.cache: Optional[dict[str, dict[str, int]]] = None  # in-memory snapshot, None = read file per lookup

    def refresh_cache(self):
        """Load exec_data_file into memory once. On failure keep self.cache=None (file fallback)."""
        try:
            with open(self.exec_data_file, "r") as file:
                self.cache = json.load(file)
        except Exception:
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

        real_exec_time, success, error_msg = self.__execute_bufferized_code_wrapper(module, timeout_s)
        return real_exec_time, success, True, error_msg

    def update_execution_cache(self, new_data: dict[str, dict[str, int]]):
        """Update the temp execution cache with the new data.

        Args:
            new_data: The new data to update.
        """
        if not self.exec_data_file:
            raise Exception("Execution data file not provided")

        with open(self.exec_data_file, "r") as file:
            data: dict[str, dict[str, int]] = json.load(file)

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

        return '|'.join(ops_codes)

    def __execute_bufferized_code_wrapper(self, module: Module, timeout_s: int):
        """Execute through the benchmark ABI; preserve primary failures unchanged."""
        code_str = str(module)
        if self.in_process:
            result = {}
            _exec_child_worker(code_str, result, _EXEC_PASS_PIPELINE)
            return _execution_result(result)
        return self.__execute_bufferized_code_isolated(code_str, timeout_s)

    def __execute_bufferized_code_isolated(self, code_str: str, timeout_s: int) -> tuple[int, bool, Optional[str]]:
        """Lowers and runs MLIR in a fresh Python interpreter, never a forked manager."""
        with tempfile.TemporaryDirectory(prefix='v6_execution_') as tmp:
            directory = Path(tmp)
            code_path = directory / 'input.mlir'
            pipeline_path = directory / 'pipeline.txt'
            result_path = directory / 'result.json'
            code_path.write_text(code_str)
            pipeline_path.write_text(_EXEC_PASS_PIPELINE)
            command = [
                sys.executable, '-m', 'rl_autoschedular_v6.execution_worker',
                '--code-path', str(code_path), '--pipeline-path', str(pipeline_path),
                '--result-path', str(result_path),
            ]
            return _run_execution_process(command, result_path, timeout_s)

    def __check_execution_cache(self, bench_name: str, cache_key: str) -> Optional[int]:
        """Check the execution cache for the given operation state.

        Args:
            bench_name: The benchmark name to check.
            cache_key: The cache key to check.

        Returns:
            the execution time in nanoseconds if the operation is found in the cache, otherwise None.
        """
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

        if bench_name in data and cache_key in data[bench_name]:
            return data[bench_name][cache_key]

        # No hit in both cache files
        return None

    @staticmethod
    def _create_params(module: Module) -> tuple[list[np.ndarray], OutputsStructure]:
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
        for input_type in main_func.type.inputs:
            assert isinstance(input_type, MemRefType), f'unexpected input type {input_type}'
            in_arr = np.zeros(input_type.shape, dtype=__get_dtype(input_type))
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
                for field_name, mem_desc_T in out_fields:
                    memref_descriptor: ctypes.Structure = getattr(self, field_name)
                    allocated_ptr: Optional[ctypes.c_longlong] = getattr(memref_descriptor, 'allocated', None)

                    if allocated_ptr:
                        address = ctypes.cast(allocated_ptr, ctypes.c_void_p)
                        if address.value:
                            Execution.free_pointer(address)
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
