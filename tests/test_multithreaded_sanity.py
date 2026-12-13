"""Manual-run unit contracts; native processes/compiler calls are substituted.

These tests were prepared before implementation and were not executed during
the strictly inspect/edit-only workflow preparation. The final block test is
native and requires explicit MLIR_RL_RUN_NATIVE_BLOCK_SANITY=1 in an allocation.
"""
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.utils import benchmark_runtime as runtime
from scripts.utils.benchmark_data import RESOURCE_PROTOCOL, write_json


class ParameterizedOpenMPControl(unittest.TestCase):
    def run_control(self, count, *, legacy=False, wrong_team=False):
        cpus = list(range(100, 100 + count))

        class NativeRun:
            def __call__(self, threads, iterations, records):
                for lane, record in enumerate(records):
                    record.thread = lane if threads > 1 else 0
                    record.team = threads - 1 if wrong_team and threads > 1 else threads
                    record.tid = 1000 + record.thread
                    record.cpu = cpus[record.thread]
                    record.affinity_count = 1
                    record.affinity_cpu = record.cpu
                    record.cpu_seconds = .5
                    record.checksum = lane + 1

        progress = SimpleNamespace(result={})
        config = dict(cpus=cpus, threads=[count] if legacy else count)
        placement = dict(assigned_cpus=cpus, places=[[cpu] for cpu in cpus], max_threads=count)
        with patch.dict(sys.modules, {'torch': SimpleNamespace(set_num_threads=lambda _: None)}), \
                patch('scripts.utils.benchmark_backends.initialize_mlir_openmp',
                      return_value=placement) as initialize, \
                patch('ctypes.CDLL', return_value=SimpleNamespace(
                    run_control=NativeRun(), control_lane_count=lambda: count)), \
                patch.object(runtime.time, 'perf_counter',
                             side_effect=[0, 1, 2, 3, 4, 10, 11, 11.5]):
            runtime.openmp_control(config, Path('/fixture'), progress)
        initialize.assert_called_once_with(cpus, count)
        return progress.result

    def test_control_uses_twelve_lanes_and_records_actual_team(self):
        result = self.run_control(12)
        self.assertEqual(result['status'], 'verified')
        self.assertEqual(len(result['parallel']['lanes']), 12)
        self.assertTrue(result['checks']['requested_team_size'])
        self.assertTrue(result['checks']['distinct_allocated_cpus'])

    def test_original_eight_thread_list_remains_accepted(self):
        self.assertEqual(self.run_control(8, legacy=True)['status'], 'verified')

    def test_max_threads_alone_cannot_hide_an_incorrect_actual_team(self):
        result = self.run_control(12, wrong_team=True)
        self.assertEqual(result['status'], 'error')
        self.assertFalse(result['checks']['requested_team_size'])


class ExecutionSanity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sanity = importlib.import_module('scripts.utils.check_execution')

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = self.root / 'train/config.json'
        manifest = self.root / 'train/manifest.json'
        write_json(manifest, dict(entries=[dict(id='a', estimated_memory_bytes=1)]))
        write_json(self.config, dict(implementation='rl_autoschedular_v6', execution_threads=12,
                                    benchmark_manifest=str(manifest), seed=2026))
        self.output = self.root / 'sanity'

    @unittest.skipUnless(os.environ.get('LLVM_BUILD_PATH'), 'MLIR environment not sourced')
    def test_parallel_probe_passes_the_local_mlir_verifier(self):
        """Catch invalid probe syntax before it can block both JIT sanity paths."""
        from mlir.ir import Context, Module, StringAttr
        for threads in (1, 12):
            with self.subTest(threads=threads), Context():
                module = Module.parse(self.sanity.jit_probe_ir(threads))
                self.assertTrue(module.operation.verify())
                main = next(op for op in module.body.operations
                            if op.operation.name == 'func.func'
                            and StringAttr(op.attributes['sym_name']).value == 'main')
                parallel = next(op for op in main.regions[0].blocks[0].operations
                                if op.operation.name == 'scf.parallel')
                terminator = list(parallel.regions[0].blocks[0].operations)[-1]
                self.assertEqual(terminator.operation.name, 'scf.reduce')
                self.assertEqual(len(terminator.operands), 0)
                self.assertEqual(len(terminator.regions), 0)

    def metadata(self, slot, count=12):
        return dict(resource_protocol=RESOURCE_PROTOCOL, execution_threads=count, assigned_cpus=slot,
            openmp_placement=dict(assigned_cpus=slot, max_threads=count,
                                  places=[[cpu] for cpu in slot]),
            environment=dict(OMP_NUM_THREADS=str(count), OMP_THREAD_LIMIT=str(count),
                OMP_PLACES=','.join('{' + str(cpu) + '}' for cpu in slot),
                OMP_PROC_BIND='close', OMP_DYNAMIC='FALSE', MKL_NUM_THREADS='1',
                OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1'),
            affinity_after_llvm_initialization=slot[:1], thread_cpu_affinity={'1': slot[:1]})

    def run_driver(self, *, fail_jit=False):
        calls = []

        def launch(task, python, timeout, threads):
            calls.append(task)
            if task['mode'] == 'openmp_control':
                return dict(status='verified', checks={'requested_team_size': True})
            status = 'error' if fail_jit and not task['config']['in_process'] else 'verified'
            return dict(status=status, checks={'executor_success': status == 'verified'},
                        jit_execution=self.metadata(task['cpus']))

        with patch.object(sys, 'argv', ['check_execution.py', '--config', str(self.config),
                                      '--output', str(self.output)]), \
                patch.object(self.sanity, 'allocated_cpus', return_value=list(range(96))), \
                patch.object(self.sanity, 'memory_budget', return_value=4 * 1024**3), \
                patch.object(self.sanity, 'cpu_model', return_value='fixture CPU'), \
                patch.object(self.sanity, 'source_fingerprint', return_value={'execution.py': 'agent'}), \
                patch.object(self.sanity, 'execution_runtime_fingerprint', return_value={'runtime.py': 'runtime'}), \
                patch.object(self.sanity, 'compiler_fingerprint', return_value={'libomp.so': 'native'}), \
                patch.object(self.sanity.runtime, 'compile_openmp_control', return_value={'lane_count': 12}), \
                patch.object(self.sanity.runtime, 'load_environment'), \
                patch.object(self.sanity.runtime, 'launch', side_effect=launch), \
                patch.dict(os.environ, CONDA_ENV='/fixture'):
            result = self.sanity.main()
        return result, calls

    def test_driver_checks_control_and_both_final_execution_paths(self):
        result, calls = self.run_driver()
        self.assertEqual(result, 0)
        self.assertEqual([task['mode'] for task in calls], ['openmp_control', 'jit', 'jit'])
        self.assertEqual([task['config']['in_process'] for task in calls[1:]], [True, False])
        saved = json.loads((self.output / 'result.json').read_text())
        self.assertEqual(saved['status'], 'verified')
        self.assertEqual(saved['execution_threads'], 12)
        self.assertEqual(saved['resource_protocol'], RESOURCE_PROTOCOL)
        self.assertEqual(saved['cpu_model'], 'fixture CPU')
        self.assertEqual(saved['execution_runtime_sources'], {'runtime.py': 'runtime'})
        self.assertEqual(saved['agent_sources'], {'execution.py': 'agent'})
        self.assertIn('scripts/utils/check_execution.py', saved['sanity_sources'])
        self.assertEqual(set(saved['sanity_sources']),
                         {'scripts/utils/check_execution.py', 'scripts/utils/benchmark_runtime.py'})
        slots = saved['physical_core_slots']
        self.assertEqual(len(slots), 8)
        self.assertEqual(len({cpu for slot in slots for cpu in slot}), 96)

    def test_memory_plan_includes_fresh_worker_startup_overhead(self):
        result, _ = self.run_driver()
        self.assertEqual(result, 0)
        saved = json.loads((self.output / 'result.json').read_text())
        self.assertEqual(saved['worker_memory_overhead_bytes'], 512 * 1024**2)
        self.assertEqual(saved['largest_benchmark_estimate_bytes'], 512 * 1024**2 + 1)
        self.assertEqual(saved['workers_for_largest_estimate'], 7)

    def test_incomplete_jit_validation_prevents_verified_status(self):
        result, _ = self.run_driver(fail_jit=True)
        self.assertEqual(result, 1)
        self.assertEqual(json.loads((self.output / 'result.json').read_text())['status'], 'error')

    def test_preexisting_output_without_provenance_is_preserved_and_rejected(self):
        self.output.mkdir()
        (self.output / 'old.txt').write_text('preserve')
        with self.assertRaisesRegex(ValueError, 'provenance'):
            self.run_driver()
        self.assertEqual((self.output / 'old.txt').read_text(), 'preserve')

    def test_final_metadata_checks_place_and_budget_in_actual_jit_process(self):
        slot = list(range(12))
        metadata = self.metadata(slot)
        self.assertTrue(all(self.sanity.placement_checks(metadata, slot, 12).values()))
        metadata['environment']['OMP_THREAD_LIMIT'] = '1'
        self.assertFalse(all(self.sanity.placement_checks(metadata, slot, 12).values()))
        metadata['openmp_placement']['places'] = [[slot[0]]]
        self.assertFalse(self.sanity.placement_checks(metadata, slot, 12)['llvm_places'])

    def test_compiler_helper_parameterizes_the_existing_control_source(self):
        helper = runtime
        self.assertIn('#define CONTROL_LANES 8', helper.OPENMP_CONTROL_SOURCE)
        self.assertIn('lane < CONTROL_LANES', helper.OPENMP_CONTROL_SOURCE)
        def compiled(command, **kwargs):
            Path(command[command.index('-o') + 1]).write_bytes(b'compiler artifact fixture')
        with patch.dict(os.environ, LLVM_BUILD_PATH=str(self.root / 'llvm'),
                        CONDA_ENV=str(self.root / 'conda')), \
                patch.object(helper.subprocess, 'run', side_effect=compiled) as compile_process:
            result = helper.compile_openmp_control(self.root / 'control', threads=12)
        self.assertIn('-DCONTROL_LANES=12', compile_process.call_args.args[0])
        self.assertEqual(result['lane_count'], 12)


@unittest.skipUnless(os.getenv('MLIR_RL_RUN_NATIVE_BLOCK_SANITY') == '1',
                     'Native block check requires explicit opt-in and 12 allocated physical cores')
class NativeTwoOperationBlock(unittest.TestCase):
    def test_two_operation_schedule_execution_and_terminal_reward(self):
        """One tiny baseline and one mixed MatMul/Generic schedule; no policy forward."""
        import test_v6_learning as learning
        learning.V6LearningContracts.run_case(self, r'''
import hashlib
import json
import os
from mlir.ir import Context, Module
from rl_autoschedular_v6.actions import NoTransformation
from rl_autoschedular_v6.execution import Execution
from scripts.train.benchmark_executor import execute_benchmark
from scripts.utils.benchmark_cache import build_cache_context, CONTEXT_ENV, THREADS_ENV
from scripts.utils.benchmark_data import (TRAINING_PROTOCOL, RESOURCE_PROTOCOL,
    source_fingerprint, compiler_fingerprint, execution_runtime_fingerprint, write_json)
from scripts.utils.benchmark_resources import allocated_cpus, cpu_model

threads = 12
cpus = allocated_cpus()[:threads]
assert len(cpus) == threads, 'Native block check requires twelve allocated physical cores'
directory = Path(os.environ['V6_TEST_DIRECTORY'])
os.environ.pop(CONTEXT_ENV, None)
os.environ[THREADS_ENV] = str(threads)
code = """module {
  func.func private @nanoTime() -> i64 attributes {llvm.emit_c_interface}
  func.func @main(%a: tensor<8x8xf64>, %b: tensor<8x8xf64>,
                  %c: tensor<8x8xf64>, %d: tensor<8x8xf64>)
      -> (tensor<8x8xf64>, i64) attributes {llvm.emit_c_interface} {
    %start = call @nanoTime() : () -> i64
    %product = linalg.matmul {tag = "op0"}
      ins(%a, %b : tensor<8x8xf64>, tensor<8x8xf64>)
      outs(%c : tensor<8x8xf64>) -> tensor<8x8xf64>
    %out = linalg.generic {
      indexing_maps = [affine_map<(i,j) -> (i,j)>, affine_map<(i,j) -> (i,j)>],
      iterator_types = ["parallel", "parallel"], tag = "op1"}
      ins(%product : tensor<8x8xf64>) outs(%d : tensor<8x8xf64>) {
        ^bb0(%x: f64, %y: f64):
          %sum = arith.addf %x, %y : f64
          linalg.yield %sum : f64
      } -> tensor<8x8xf64>
    %end = call @nanoTime() : () -> i64
    %elapsed = arith.subi %end, %start : i64
    return %out, %elapsed : tensor<8x8xf64>, i64
  }
}
"""
cache = directory / 'baseline_cache.json'
write_json(cache, {})
executor = Execution(str(cache), None, execution_cpus=cpus, execution_threads=threads)
with Context():
    elapsed, success, _, error = executor.execute_code(Module.parse(code), 'two_operation_block', [])
assert success and elapsed > 0, error
metadata = dict(measurement_protocol=TRAINING_PROTOCOL, resource_protocol=RESOURCE_PROTOCOL,
    cpu_model=cpu_model(), inventory_sha256=hashlib.sha256(code.encode()).hexdigest(),
    implementation='rl_autoschedular_v6', execution_threads=threads,
    agent_sources=source_fingerprint('rl_autoschedular_v6'), compiler=compiler_fingerprint(),
    execution_runtime_sources=execution_runtime_fingerprint())
os.environ[CONTEXT_ENV] = json.dumps(build_cache_context(metadata, threads))
producer = benchmark('producer', (8, 8, 8)).operations['op'].copy()
consumer = benchmark('consumer', (8, 8)).operations['op'].copy()
producer.consumers = [('op1', 0)]
consumer.producers = [('op0', 0)]
block = BenchmarkFeatures('two_operation_block', code, ['op0', 'op1'],
                          {'op0': producer, 'op1': consumer}, elapsed)
environment = Env()
state = environment.reset([block], 0)
assert state.operation_tag == 'op1'
assert TiledParallelization.is_allowed(state)
state = environment.step(state, TiledParallelization([4, 4], state, process_params=False))
state = environment.step(state, NoTransformation(state))
state = environment.get_next_op_state(state)
assert state is not None and state.operation_tag == 'op0'
assert Tiling.is_allowed(state)
state = environment.step(state, Tiling([4, 4, 4], state, process_params=False))
state = environment.step(state, NoTransformation(state))
assert environment.get_next_op_state(state) is None
assert len(state.transformation_history) == 2
config = json.loads(Path(os.environ['CONFIG_FILE_PATH']).read_text())
config.update(execution_threads=threads, benchmark_timeout_seconds=45)
output = directory / 'block_execution'
result = execute_benchmark(state, block, config, cpus, output, {})
assert result is not None, (output / 'worker.log').read_text()
rewards, speedup, optimized_ns, cache_miss, wall = result
assert len(rewards) == 4 and rewards[:-1] == [0., 0., 0.], rewards
assert optimized_ns > 0 and math.isfinite(speedup) and speedup > 0, result
assert math.isclose(speedup, elapsed / optimized_ns), result
assert math.isclose(rewards[-1], math.log10(speedup)), result
assert cache_miss and wall > 0
saved = json.loads((output / 'result.json').read_text())
assert saved['status'] == 'measured', saved
assert len(saved['sequence']) == 2
from importlib import import_module
sanity = import_module('scripts.utils.check_execution')
assert all(sanity.placement_checks(saved['jit_execution'], cpus, threads).values()), saved
''', execution_threads=12)


if __name__ == '__main__':
    unittest.main()
