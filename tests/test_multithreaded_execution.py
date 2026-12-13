"""Resource-contract regressions; execute manually, never during campaign setup.

Native contract checks require the configured MLIR environment. They mock JIT
invocation; the experiment's separate sanity check validates real OpenMP teams.
"""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class SlurmAllocationContracts(unittest.TestCase):
    def topology(self, directory, cpus):
        for cpu in cpus:
            path = Path(directory) / f'cpu{cpu}' / 'topology'
            path.mkdir(parents=True)
            (path / 'physical_package_id').write_text('0')
            (path / 'core_id').write_text(str(cpu // 2))

    def test_broad_physical_mask_cannot_exceed_slurm_cpu_budget(self):
        from scripts.utils import benchmark_resources as resources
        with tempfile.TemporaryDirectory() as tmp:
            self.topology(tmp, range(8))
            with patch.object(resources, 'CPU_SYSFS', Path(tmp)), \
                    patch.object(resources, 'allocated_logical_cpus', return_value=list(range(8))), \
                    patch.dict(os.environ, SLURM_JOB_ID='123', SLURM_CPUS_PER_TASK='2'):
                with self.assertRaisesRegex(ValueError, 'srun.*cpu-bind'):
                    resources.allocated_cpus()

    def test_smt_siblings_and_smaller_masks_respect_physical_budget(self):
        from scripts.utils import benchmark_resources as resources
        with tempfile.TemporaryDirectory() as tmp:
            self.topology(tmp, range(8))
            with patch.object(resources, 'CPU_SYSFS', Path(tmp)), \
                    patch.object(resources, 'allocated_logical_cpus', return_value=list(range(8))), \
                    patch.dict(os.environ, SLURM_JOB_ID='123', SLURM_CPUS_PER_TASK='4'):
                self.assertEqual(resources.allocated_cpus(), [0, 2, 4, 6])
            with patch.object(resources, 'CPU_SYSFS', Path(tmp)), \
                    patch.object(resources, 'allocated_logical_cpus', return_value=[0, 1]), \
                    patch.dict(os.environ, SLURM_JOB_ID='123', SLURM_CPUS_PER_TASK='4'):
                self.assertEqual(resources.allocated_cpus(), [0])


def resource_metadata(threads=12):
    """Small validated-baseline stand-in for dispatcher unit contracts."""
    from scripts.utils.benchmark_data import RESOURCE_PROTOCOL
    return dict(measurement_protocol='training-v1', resource_protocol=RESOURCE_PROTOCOL,
                cpu_model='test cpu', inventory_sha256='inventory',
                implementation='rl_autoschedular_v6', execution_threads=threads,
                agent_sources={'execution.py': 'source'}, compiler={'libomp': 'binary'},
                execution_runtime_sources={'benchmark_runtime.py': 'runtime'})


class ResourceCacheContracts(unittest.TestCase):
    def metadata(self):
        return resource_metadata()

    def test_thread_hardware_and_runtime_changes_isolate_cache_keys(self):
        from scripts.utils.benchmark_cache import build_cache_context, cache_prefix
        metadata = self.metadata()
        original = cache_prefix(build_cache_context(metadata, 12))
        for field, value in [('execution_threads', 1), ('cpu_model', 'other cpu'),
                             ('compiler', {'libomp': 'other'}),
                             ('execution_runtime_sources', {'benchmark_runtime.py': 'other'})]:
            changed = copy.deepcopy(metadata)
            changed[field] = value
            self.assertNotEqual(original, cache_prefix(build_cache_context(
                changed, changed['execution_threads'])))

    def test_unversioned_and_incompatible_external_cache_cannot_enter_campaign(self):
        from scripts.utils.benchmark_cache import (build_cache_context, cache_prefix,
                                                    validate_cache_data)
        context = build_cache_context(self.metadata(), 12)
        prefix = cache_prefix(context)
        validate_cache_data({'bench': {prefix + 'TP(4,4)': 25}}, context, 'external')
        for key in ['TP(4,4)', 'execution-resource-v1:other:TP(4,4)']:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'incompatible'):
                validate_cache_data({'bench': {key: 25}}, context, 'external')

    def test_rejected_cache_is_preserved_and_empty_cache_gets_context_sidecar(self):
        from scripts.utils.benchmark_cache import build_cache_context, guard_cache_file
        context = build_cache_context(self.metadata(), 12)
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / 'exec.json'
            old = json.dumps({'bench': {'T(4)': 100}})
            cache.write_text(old)
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                guard_cache_file(cache, context)
            self.assertEqual(cache.read_text(), old)
            cache.write_text('{}')
            guard_cache_file(cache, context)
            self.assertEqual(json.loads(Path(str(cache) + '.context.json').read_text()), context)
            changed = self.metadata()
            changed['execution_threads'] = 1
            with self.assertRaisesRegex(ValueError, 'context'):
                guard_cache_file(cache, build_cache_context(changed, 1))


@unittest.skipUnless(os.environ.get('LLVM_BUILD_PATH'), 'MLIR environment not sourced')
class FinalJITResourceContracts(unittest.TestCase):
    def run_case(self, source):
        import test_v6_learning as learning
        learning.V6LearningContracts.run_case(self, source)

    def test_logger_preserves_existing_cache_for_resource_guard_to_inspect(self):
        self.run_case('''
from rl_autoschedular_v6.utils.file_logger import FileLogger
from rl_autoschedular_v6.utils.singleton import Singleton
Singleton._instances.pop(FileLogger, None)
cache = Path(Config().results_dir) / 'logs/exec_data.json'
cache.parent.mkdir(parents=True, exist_ok=True)
previous = '{"old_benchmark": {"T(4)": 25}}'
cache.write_text(previous)
logger = FileLogger()
assert Path(logger.exec_data_file).read_text() == previous
''')

    def test_jit_initializes_llvm_after_imports_using_complete_assigned_slot(self):
        self.run_case('''
from unittest.mock import patch
from rl_autoschedular_v6.execution import _exec_child_worker
slot = list(range(12))
result = {}
with patch('scripts.utils.benchmark_backends.initialize_mlir_openmp',
           return_value={'assigned_cpus': slot, 'places': [[c] for c in slot], 'max_threads': 12}) as initialize, \
     patch('rl_autoschedular_v6.execution.Context', side_effect=RuntimeError('stop before lowering')):
    _exec_child_worker('module {}', result, '', execution_cpus=slot, execution_threads=12)
initialize.assert_called_once_with(slot, 12)
assert result['execution_metadata']['openmp_placement']['max_threads'] == 12
assert result['execution_metadata']['environment']['OMP_THREAD_LIMIT'] == '12'
assert result['success'] is False
''')

    def test_fresh_jit_request_carries_slot_budget_and_returns_placement_metadata(self):
        self.run_case('''
import json, os
from unittest.mock import patch
from rl_autoschedular_v6.execution import Execution
from rl_autoschedular_v6.utils.singleton import Singleton
os.environ.pop('MLIR_RL_EXECUTION_CACHE_CONTEXT', None)
os.environ.pop('MLIR_RL_EXECUTION_THREADS', None)
Singleton._instances.pop(Execution, None)
cache = Path(os.environ['V6_TEST_DIRECTORY']) / 'threaded_cache.json'
cache.write_text('{}')
executor = Execution(str(cache), None, execution_cpus=list(range(12)), execution_threads=12)
def fake_run(command, result_path, timeout):
    request_path = Path(command[command.index('--execution-request-path') + 1])
    request = json.loads(request_path.read_text())
    assert request['execution_cpus'] == list(range(12)) and request['execution_threads'] == 12
    assert request['diagnostics_path'] == str(result_path)
    result_path.write_text(json.dumps({'success': True, 'delta': 25,
        'execution_metadata': {'openmp_placement': {'max_threads': 12}}}))
    return 25, True, None
with patch('rl_autoschedular_v6.execution._run_execution_process', side_effect=fake_run):
    assert executor._Execution__execute_bufferized_code_isolated('module {}', 10) == (25, True, None)
assert executor.last_execution_metadata['openmp_placement']['max_threads'] == 12
''')

    def test_explicit_execution_timeout_and_artifact_directory_are_retained(self):
        self.run_case('''
import json, os
from unittest.mock import patch
from rl_autoschedular_v6.execution import Execution
from rl_autoschedular_v6.utils.singleton import Singleton
os.environ.pop('MLIR_RL_EXECUTION_CACHE_CONTEXT', None)
os.environ.pop('MLIR_RL_EXECUTION_THREADS', None)
Singleton._instances.pop(Execution, None)
directory = Path(os.environ['V6_TEST_DIRECTORY']) / 'durable_jit'
cache = directory.parent / 'cache.json'
cache.write_text('{}')
executor = Execution(str(cache), None, execution_timeout_seconds=900,
                     execution_artifact_dir=directory)
def fake_run(command, result_path, timeout):
    assert timeout == 900
    result_path.write_text(json.dumps({'success': False, 'error': 'native failure',
        'execution_metadata': {'active_phase': 'invoke_1'}}))
    return -1, False, 'native failure'
with patch('rl_autoschedular_v6.execution._run_execution_process', side_effect=fake_run):
    assert not executor.execute_code('module {}', 'probe', [])[1]
assert (directory / 'execution_000001/result.json').is_file()
assert (directory / 'execution_000001/input.mlir').is_file()
assert executor.last_execution_metadata['active_phase'] == 'invoke_1'
''')

    def test_original_input_plan_fills_readonly_inputs_and_keeps_output_initializers_zero(self):
        self.run_case('''
from mlir.ir import Context, Module
from rl_autoschedular_v6.execution import Execution
import numpy as np
specs = [dict(name='a', shape=[2, 2], dtype='float64', role='readonly', initializer='positive_uniform'),
         dict(name='out', shape=[2, 2], dtype='float64', role='output', initializer='zeros')]
with Context():
    module = Module.parse('module { func.func @main(%a: memref<2x2xf64>, %out: memref<2x2xf64>) -> (memref<2x2xf64>, i64) { %c = arith.constant 1 : i64 return %out, %c : memref<2x2xf64>, i64 } }')
    arrays, _ = Execution._create_params(module, input_specs=specs, input_seed=42)
assert np.all(arrays[0] > 0) and np.all(arrays[0] < 1)
assert np.all(arrays[1] == 0)
''')

    def test_positive_input_protocol_resets_mutated_arguments_before_both_invocations(self):
        self.run_case('''
import numpy as np
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch
from rl_autoschedular_v6 import execution
from scripts.utils.benchmark_inputs import INPUT_PROTOCOL
arrays = [np.zeros((2, 2), dtype=np.float64)]
specs = [dict(name='a0', shape=[2, 2], dtype='float64', role='readonly', initializer='positive_uniform')]
outputs = SimpleNamespace(delta=17, free_outputs=lambda: None)
observed = []
class Engine:
    def invoke(self, *args):
        observed.append(arrays[0].copy())
        arrays[0].fill(99)
result = {'execution_metadata': {'native_output_unbuffered': True}}
with patch.object(execution, 'Context', side_effect=nullcontext), \
     patch.object(execution, 'Module', SimpleNamespace(parse=lambda code: SimpleNamespace(context=None, operation=None))), \
     patch.object(execution, 'transform_bufferize_and_lower_v'), \
     patch.object(execution, 'PassManager', SimpleNamespace(parse=lambda *args: SimpleNamespace(run=lambda operation: None))), \
     patch.object(execution.Execution, '_create_params', return_value=(arrays, outputs)), \
     patch.object(execution.Execution, '_convert_to_args', return_value=[]), \
     patch.object(execution, 'ExecutionEngine', return_value=Engine()):
    execution._exec_child_worker('module {}', result, '', input_specs=specs,
                                input_protocol=INPUT_PROTOCOL, input_seed=42)
assert result['success'], result
assert len(observed) == 2 and np.array_equal(observed[0], observed[1])
assert np.all(observed[0] > 0) and np.all(observed[0] < 1)
assert all(name in result['execution_metadata']['completed_phases']
           for name in ('input_reset_1', 'input_reset_2'))
''')

    def test_returned_inputs_are_borrowed_and_shared_owned_outputs_are_freed_once(self):
        self.run_case('''
from mlir.ir import Context, Module
from mlir.runtime import get_ranked_memref_descriptor
from rl_autoschedular_v6.execution import Execution
from unittest.mock import patch
import numpy as np
with Context():
    module = Module.parse('module { func.func @main(%a: memref<2x2xf64>) -> (memref<2x2xf64>, memref<2x2xf64>, i64) { %c = arith.constant 1 : i64 return %a, %a, %c : memref<2x2xf64>, memref<2x2xf64>, i64 } }')
    arrays, outputs = Execution._create_params(module)
outputs.out_0 = type(outputs.out_0).from_buffer_copy(get_ranked_memref_descriptor(arrays[0]))
outputs.out_1 = type(outputs.out_1).from_buffer_copy(get_ranked_memref_descriptor(arrays[0]))
with patch.object(Execution, 'free_pointer') as free:
    outputs.free_outputs()
    free.assert_not_called()
owned = np.zeros((2, 2), dtype=np.float64)
outputs.out_0 = type(outputs.out_0).from_buffer_copy(get_ranked_memref_descriptor(owned))
outputs.out_1 = type(outputs.out_1).from_buffer_copy(get_ranked_memref_descriptor(owned))
with patch.object(Execution, 'free_pointer') as free:
    outputs.free_outputs()
    outputs.free_outputs()
    assert free.call_count == 1
assert not outputs.out_0.allocated and not outputs.out_1.allocated
''')

    def test_constrained_cache_requires_matching_input_protocol_and_seed(self):
        self.run_case('''
import json, os
from rl_autoschedular_v6.execution import Execution
from scripts.utils.benchmark_cache import build_cache_context, CONTEXT_ENV
from scripts.utils.benchmark_data import RESOURCE_PROTOCOL, CONSTRAINED_TRAINING_PROTOCOL
from scripts.utils.benchmark_inputs import INPUT_PROTOCOL
metadata = dict(measurement_protocol=CONSTRAINED_TRAINING_PROTOCOL,
    resource_protocol=RESOURCE_PROTOCOL, cpu_model='fixture', inventory_sha256='inventory',
    implementation='rl_autoschedular_v6', execution_threads=12,
    agent_sources={}, compiler={}, execution_runtime_sources={}, input_protocol=INPUT_PROTOCOL,
    input_seed=42, manifest_sha256='manifest')
os.environ[CONTEXT_ENV] = json.dumps(build_cache_context(metadata, 12))
cache = Path(os.environ['V6_TEST_DIRECTORY']) / 'context_cache.json'
cache.write_text('{}')
for protocol, seed in [(None, 42), (INPUT_PROTOCOL, 43)]:
    try:
        Execution.__init__(object.__new__(Execution), str(cache), None,
            execution_threads=12, input_protocol=protocol, input_seed=seed)
    except ValueError as error:
        assert 'input' in str(error).lower(), error
    else:
        raise AssertionError('Incompatible cached input conditions were accepted')
Execution.__init__(object.__new__(Execution), str(cache), None,
    execution_threads=12, input_protocol=INPUT_PROTOCOL, input_seed=42)
''')


if __name__ == '__main__':
    unittest.main()
