"""Native, bounded integration checks for the complete V6 execution worker.

Only tiny 8x8 matrix operations run, with at most two CPU-affined workers.
No dataset files, checkpoints, or training outputs are modified.
"""

import os
import unittest

import test_v6_learning as learning


NATIVE_FIXTURE = '''
import json, os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from rl_autoschedular_v6.actions import Interchange, Tiling, Vectorization
from rl_autoschedular_v6.execution import Execution
from scripts.train.benchmark_executor import execute_benchmark

code = """module {
  func.func private @nanoTime() -> i64 attributes {llvm.emit_c_interface}
  func.func @main(%a: tensor<8x8xf64>, %b: tensor<8x8xf64>, %c: tensor<8x8xf64>)
      -> (tensor<8x8xf64>, i64) attributes {llvm.emit_c_interface} {
    %start = call @nanoTime() : () -> i64
    %out = linalg.matmul {tag = "op"}
      ins(%a, %b : tensor<8x8xf64>, tensor<8x8xf64>)
      outs(%c : tensor<8x8xf64>) -> tensor<8x8xf64>
    %end = call @nanoTime() : () -> i64
    %delta = arith.subi %end, %start : i64
    return %out, %delta : tensor<8x8xf64>, i64
  }
}
"""
config = json.loads(Path(os.environ['CONFIG_FILE_PATH']).read_text())
config['benchmark_timeout_seconds'] = 45
directory = Path(os.environ['V6_TEST_DIRECTORY'])
cpus = sorted(os.sched_getaffinity(0))
cache_helper = object.__new__(Execution)

def case(name):
    bench = benchmark(name, (8, 8, 8))
    bench.code = code
    bench.root_exec_time = 10000
    state = Env().reset([bench], 0)
    pointer = Interchange([1], operation_tag='op', process_params=False)
    pointer.ready = False
    interchange = Interchange([1, 0, 2], operation_tag='op', process_params=False)
    interchange.sub_actions = [pointer]
    state.transformation_history = [[
        interchange,
        Tiling([2, 2, 2], operation_tag='op', process_params=False),
        Vectorization(operation_tag='op', requires_transpose=False,
                      requires_decompose=False, decompose_tile_sizes=[]),
    ]]
    return state, bench

def check_measured(state, result, output):
    assert result is not None, (output / 'worker.log').read_text()
    rewards, speedup, elapsed, cache_miss, wall = result
    assert len(rewards) == 4, rewards
    assert all(math.isfinite(r) for r in rewards), rewards
    assert rewards[:-1] == [0.0, 0.0, 0.0], (rewards, (output / 'worker.log').read_text())
    assert math.isfinite(elapsed) and elapsed > 0, result
    assert math.isclose(speedup, 10000 / elapsed), result
    assert math.isclose(rewards[-1], math.log10(speedup)), result
    assert wall > 0
    saved = json.loads((output / 'result.json').read_text())
    assert saved['status'] == 'measured', saved
    assert saved['benchmark'] == state.bench_name
    return cache_miss
'''


@unittest.skipUnless(os.environ.get('LLVM_BUILD_PATH'), 'MLIR environment not sourced')
class NativeBenchmarkWorker(unittest.TestCase):
    def run_case(self, source):
        learning.V6LearningContracts.run_case(self, NATIVE_FIXTURE + '\n' + source)

    def test_two_concurrent_native_interchange_tile_vectorize_schedules(self):
        if len(os.sched_getaffinity(0)) < 2:
            self.skipTest('Two allocated CPUs are required for the native concurrency check')
        self.run_case('''
before_affinity = set(os.sched_getaffinity(0))
jobs = [case('native_matmul_a'), case('native_matmul_b')]
def run(item):
    index, (state, bench) = item
    output = directory / state.bench_name
    result = execute_benchmark(state, bench, config, [cpus[index]], output, {})
    assert check_measured(state, result, output) is True
    assert state.transformation_history[0][-1].extras['vectorized'] is True, (
        output / 'worker.log').read_text()
    return result
with ThreadPoolExecutor(max_workers=2) as pool:
    result = list(pool.map(run, enumerate(jobs)))
assert len(result) == 2
assert set(os.sched_getaffinity(0)) == before_affinity
children = set()
for task in Path('/proc/self/task').iterdir():
    children.update((task / 'children').read_text().split())
assert not children, f'Unreaped execution workers: {children}'
''')

    def test_native_vectorization_fallback_updates_history_and_uses_executed_cache_key(self):
        self.run_case('''
# A real unsuccessful helper invocation deterministically triggers V's supported
# fallback, while interchange, tiling, lowering, and execution still run natively.
os.environ['PRE_VEC_BIN_PATH'] = '/usr/bin/false'
state, bench = case('native_matmul_fallback')
output = directory / 'fallback'
result = execute_benchmark(state, bench, config, [cpus[0]], output, {})
assert check_measured(state, result, output) is True
assert state.transformation_history[0][-1].extras['vectorized'] is False
key = cache_helper.get_code_cache_key(state.transformation_history)
assert key == 'I(1,0,2)T(2,2,2)V(False)', key
assert state.transformation_history[0][0].sub_actions[0].ready is False

# An independently reconstructed V(True) request executes the same fallback and
# must look up the actual V(False) history, rather than caching its planned label.
state, bench = case('native_matmul_fallback')
output = directory / 'cached_fallback'
cached = {key: 25}
result = execute_benchmark(state, bench, config, [cpus[0]], output, cached)
assert check_measured(state, result, output) is False
assert result[2] == 25 and result[1] == 400, result
assert state.transformation_history[0][-1].extras['vectorized'] is False
assert cache_helper.get_code_cache_key(state.transformation_history) == key
assert cached == {key: 25}, 'A worker must not modify the driver cache snapshot'
''')


if __name__ == '__main__':
    unittest.main()
