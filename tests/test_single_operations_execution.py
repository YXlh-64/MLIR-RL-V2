"""Regression checks for fresh-process training benchmark dispatch."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_v6_learning as learning
from test_multithreaded_execution import resource_metadata


class ExecutionConfigurationContracts(unittest.TestCase):
    def install_test_dispatch(self, root, configured):
        from scripts.train.benchmark_executor import install_dispatch
        manifest = Path(root) / 'manifest.json'
        manifest.write_text(json.dumps({'entries': []}))
        config = dict(single_operations_manifest=str(manifest), json_file='unused',
                      execution_threads=1, implementation='rl_autoschedular_v6', **configured)
        cache = Path(root) / 'exec_data.json'
        cache.write_text('{}')
        manager = SimpleNamespace()
        modules = {
            'utils.dask_manager': SimpleNamespace(DaskManager=lambda: manager),
            'utils.file_logger': SimpleNamespace(FileLogger=lambda: SimpleNamespace(
                logs_dir=root, exec_data_file=str(cache))),
        }
        with patch('scripts.train.benchmark_executor.validate_training_baseline',
                   return_value=resource_metadata(1)), \
                patch('utils.implementation.import_autoschedular_module',
                      side_effect=lambda name, implementation: modules[name]), \
                patch('scripts.train.benchmark_executor.allocated_cpus', return_value=[0]), \
                patch('scripts.train.benchmark_executor.memory_budget', return_value=1024**3), \
                patch.dict(os.environ, {'DASK_NODES': '0'}):
            installed = install_dispatch(config, 'rl_autoschedular_v6')
        self.assertIs(installed, manager)
        return manager

    def test_dispatch_publishes_the_worker_timeout_for_failure_recovery(self):
        for configured, expected in (({}, 300.0), ({'benchmark_timeout_seconds': 17.5}, 17.5)):
            with self.subTest(configured=configured), tempfile.TemporaryDirectory() as tmp:
                manager = self.install_test_dispatch(tmp, configured)
                self.assertEqual(getattr(manager, 'batch_timeout', None), expected)

    def test_dispatch_rejects_invalid_worker_timeouts_before_setup(self):
        for timeout in (0, -1, float('nan'), float('inf')):
            with self.subTest(timeout=timeout), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(ValueError, 'benchmark_timeout_seconds'):
                    self.install_test_dispatch(tmp, {'benchmark_timeout_seconds': timeout})

    def test_training_rejects_thread_counts_that_differ_from_baseline(self):
        from scripts.train.benchmark_executor import install_dispatch
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / 'manifest.json'
            manifest.write_text(json.dumps({'entries': []}))
            config = dict(single_operations_manifest=str(manifest), json_file='unused',
                          execution_threads=2, implementation='rl_autoschedular_v6')
            with patch('scripts.train.benchmark_executor.validate_training_baseline',
                       return_value={'implementation': 'rl_autoschedular_v6', 'execution_threads': 1}):
                with self.assertRaisesRegex(ValueError, 'thread'):
                    install_dispatch(config, 'rl_autoschedular_v6')

    def test_unsupported_implementations_fail_before_worker_launch(self):
        from scripts.train.benchmark_executor import install_dispatch
        with self.assertRaisesRegex(ValueError, 'V6'):
            install_dispatch({}, 'rl_autoschedular_v5')


@unittest.skipUnless(os.environ.get('LLVM_BUILD_PATH'), 'MLIR environment not sourced')
class IsolatedTrainingExecution(unittest.TestCase):
    def run_case(self, source):
        learning.V6LearningContracts.run_case(self, source)

    def test_action_roundtrip_keeps_pointer_records_and_vectorization(self):
        self.run_case("""
            import json
            from rl_autoschedular_v6.actions import Interchange, NoTransformation, Vectorization
            from scripts.train.benchmark_executor import action_to_spec, action_from_spec
            vector = Vectorization(operation_tag='op', requires_transpose=False,
                requires_decompose=False, decompose_tile_sizes=[])
            vector.extras['vectorized'] = False
            partial = Interchange([2], operation_tag='op', process_params=False)
            partial.ready = False
            complete = Interchange([2, 0, 1], operation_tag='op', process_params=False)
            complete.sub_actions = [partial]
            actions = [complete, vector, NoTransformation(operation_tag='op'),
                Tiling([2, 4, 0], operation_tag='op', process_params=False),
                TiledParallelization([2, 4, 0], operation_tag='op',
                    iterators=['parallel', 'parallel', 'reduction'], process_params=False),
                TiledFusion([2, 4, 0], operation_tag='op', producer_tag='producer',
                    producer_operand_idx=0, iterators=['parallel', 'parallel', 'reduction'],
                    process_params=False)]
            for action in actions:
                spec = json.loads(json.dumps(action_to_spec(action)))
                restored = action_from_spec(spec, 'rl_autoschedular_v6')
                assert type(restored) is type(action)
                assert str(restored) == str(action)
                assert restored.extras == action.extras
                assert restored.ready == action.ready
                assert len(restored.sub_actions) == len(action.sub_actions)
                if action.sub_actions:
                    assert not restored.sub_actions[0].ready
            assert callable(action_from_spec(action_to_spec(vector),
                'rl_autoschedular_v6').preprocessing[-1])
        """)

    def test_complete_benchmark_deadline_includes_worker_startup(self):
        self.run_case("""
            import json, os, time
            from scripts.train.benchmark_executor import execute_benchmark
            from rl_autoschedular_v6.actions import NoTransformation
            state = states[0]
            state.transformation_history = [[NoTransformation(operation_tag='op')]]
            directory = Path(os.environ['V6_TEST_DIRECTORY']) / 'deadline'
            config = json.loads(Path(os.environ['CONFIG_FILE_PATH']).read_text())
            config['benchmark_timeout_seconds'] = 0.05
            before = set(os.sched_getaffinity(0))
            started = time.monotonic()
            result = execute_benchmark(state, data[0], config, [min(before)], directory, {})
            assert result is None
            saved = json.loads((directory / 'result.json').read_text())
            assert saved['status'] == 'timeout', saved
            assert saved['process_wall_ns'] > 0
            assert time.monotonic() - started < 10
            assert set(os.sched_getaffinity(0)) == before
            assert (directory / 'worker.log').exists()
            request = json.loads((directory / 'request.json').read_text())
            assert request['sequence'][0][0]['symbol'] == 'NT'
        """)

    def test_worker_returns_cached_timing_and_preserves_transition_count(self):
        self.run_case("""
            import json, os
            from scripts.train.benchmark_executor import execute_benchmark
            from rl_autoschedular_v6.actions import Interchange, NoTransformation
            state = states[0]
            first = Interchange([0], operation_tag='op', process_params=False)
            first.ready = False
            complete = Interchange([0, 1, 2], operation_tag='op', process_params=False)
            complete.sub_actions = [first]
            state.transformation_history = [[complete, NoTransformation(operation_tag='op')]]
            # A parseable module is needed even for the timing cache path.
            data[0].code = 'module {}'
            directory = Path(os.environ['V6_TEST_DIRECTORY']) / 'cached'
            config = json.loads(Path(os.environ['CONFIG_FILE_PATH']).read_text())
            result = execute_benchmark(state, data[0], config,
                [min(os.sched_getaffinity(0))], directory,
                {'I(0,1,2)NT()': 25})
            assert result is not None, (directory / 'worker.log').read_text()
            rewards, speedup, elapsed, cache_miss, wall = result
            assert len(rewards) == 3, rewards
            assert elapsed == 25 and speedup == 4.0 and not cache_miss
            assert wall > 0
            saved = json.loads((directory / 'result.json').read_text())
            assert saved['status'] == 'measured', saved
            assert saved['benchmark'] == state.bench_name
        """)

    def test_malformed_program_records_worker_error_without_parent_crash(self):
        self.run_case("""
            import json, os
            from scripts.train.benchmark_executor import execute_benchmark
            from rl_autoschedular_v6.actions import NoTransformation
            state = states[0]
            state.transformation_history = [[NoTransformation(operation_tag='op')]]
            data[0].code = 'this is not MLIR'
            directory = Path(os.environ['V6_TEST_DIRECTORY']) / 'invalid'
            config = json.loads(Path(os.environ['CONFIG_FILE_PATH']).read_text())
            result = execute_benchmark(state, data[0], config,
                [min(os.sched_getaffinity(0))], directory, {})
            assert result is None
            saved = json.loads((directory / 'result.json').read_text())
            assert saved['status'] == 'error', saved
            assert saved['reason']
            assert 'MLIR' in (directory / 'worker.log').read_text()
        """)

    def test_execution_errors_do_not_claim_a_numerical_mismatch(self):
        self.run_case("""
            from contextlib import redirect_stderr
            import io, os
            from unittest.mock import patch
            from rl_autoschedular_v6.execution import Execution
            from rl_autoschedular_v6.actions import NoTransformation
            env = Env()
            env.benchmark_data = data[0]
            env.benchmark_data.code = 'module {}'
            Execution(str(Path(os.environ['V6_TEST_DIRECTORY']) / 'cache.json'))
            output = io.StringIO()
            with patch.object(Execution, 'execute_code', return_value=(-1, False, True, 'compile timeout')):
                with redirect_stderr(output):
                    result = env.apply_and_run_sequence([[NoTransformation(operation_tag='op')]])
            assert result[0] == [-20.0] and result[2] is None
            assert 'Execution failed: compile timeout' in output.getvalue(), output.getvalue()
            assert 'Incorrect results' not in output.getvalue()
        """)


if __name__ == '__main__':
    unittest.main()
