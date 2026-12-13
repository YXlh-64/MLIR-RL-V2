"""Prepared driver/remote execution contracts; no cluster or native work runs.

These tests are intended for the user's manual verification. They isolate JSON
transport and driver-side reward/history consumption from policy/MLIR imports.
"""
import copy
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.train import benchmark_executor as executor
from scripts.utils.benchmark_cache import CONTEXT_ENV, build_cache_context
from scripts.utils.benchmark_data import RESOURCE_PROTOCOL, write_json


ROOT = Path(__file__).resolve().parents[1]


def action(symbol='T', *, vectorized=True):
    return SimpleNamespace(symbol=symbol, parameters=[4, 4] if symbol == 'T' else [],
        extras={'operation_tag': 'operation_0', **({'vectorized': vectorized} if symbol == 'V' else {})},
        ready=True, sub_actions=[])


def state(name='bench'):
    return SimpleNamespace(bench_name=name, bench_idx=0,
        transformation_history=[[action(), action('V')]], nonserializable_native_state=object())


def context():
    return build_cache_context(dict(measurement_protocol='test_training_protocol',
        resource_protocol=RESOURCE_PROTOCOL, cpu_model='test benchmark CPU',
        inventory_sha256='inventory', implementation='rl_autoschedular_v6', execution_threads=12,
        agent_sources={'execution.py': 'source'}, compiler={'libomp': 'binary'},
        execution_runtime_sources={'benchmark_runtime.py': 'runtime'}), 12)


def measured(*, elapsed=50, fallback=True):
    sequence = [[executor.action_to_spec(action()),
                 executor.action_to_spec(action('V', vectorized=not fallback))]]
    return dict(status='measured', execution_result=[[0.0, 0.30103], 2.0, elapsed, True, 0.5],
                sequence=sequence, assigned_cpus=list(range(24, 36)),
                jit_execution={'execution_threads': 12}, transformation_diagnostics=[])


def rebuild(spec, implementation):
    if implementation != 'rl_autoschedular_v6':
        raise AssertionError('Unexpected implementation')
    return SimpleNamespace(**copy.deepcopy(spec))


class DriverExecutionContracts(unittest.TestCase):
    def test_repeated_benchmarks_keep_distinct_artifact_directories(self):
        batch = Path('/campaign/batch_000001')
        originals = [state('a'), state('b'), state('a'), state('a')]
        paths = executor.execution_case_paths(batch, originals)
        self.assertEqual(paths[:2], [batch / 'a', batch / 'b'])
        self.assertEqual(len(paths), len(set(paths)))
        self.assertEqual(paths[2:], [batch / 'a/replica_000001', batch / 'a/replica_000002'])

    def test_unique_benchmark_artifacts_retain_the_existing_flat_layout(self):
        batch = Path('/campaign/batch_000001')
        self.assertEqual(executor.execution_case_paths(batch, [state('a'), state('b')]),
                         [batch / 'a', batch / 'b'])

    def test_task_transport_is_json_without_states_models_or_device_objects(self):
        original = state()
        benchmark = SimpleNamespace(bench_name='bench', code='module {}', root_exec_time=100,
                                    nonserializable_module=object(), device_tensor=object())
        config = dict(seed=42, implementation='rl_autoschedular_v6', execution_threads=12,
                      benchmark_timeout_seconds=600)
        recipe = [dict(name='a0', shape=[2, 2], dtype='float32', role='readonly',
                       initializer='positive_uniform')]
        with patch.dict(os.environ, {CONTEXT_ENV: json.dumps(context()),
                                     'CONFIG_FILE_PATH': '/campaign/train/config.json'}):
            payload = executor.build_execution_task(original, benchmark, config,
                Path('/campaign/batch/bench'), {}, input_specs=recipe)
        transported = json.loads(json.dumps(payload, allow_nan=False))
        self.assertEqual(transported, payload)
        self.assertEqual(payload['benchmark']['code'], benchmark.code)
        self.assertEqual(payload['benchmark']['input_specs'], recipe)
        self.assertEqual(payload['cpus'], [])
        self.assertEqual(payload['sequence'][0][1]['symbol'], 'V')
        self.assertNotIn('model', payload)
        self.assertNotIn('state', payload)
        self.assertNotIn('device_tensor', payload['benchmark'])
        self.assertNotIn('nonserializable_module', payload['benchmark'])

    def test_task_transport_rejects_unversioned_cached_timings(self):
        benchmark = SimpleNamespace(bench_name='bench', code='module {}', root_exec_time=100)
        config = dict(seed=42, implementation='rl_autoschedular_v6', execution_threads=12)
        with patch.dict(os.environ, {CONTEXT_ENV: json.dumps(context()),
                                     'CONFIG_FILE_PATH': '/campaign/train/config.json'}):
            with self.assertRaisesRegex(ValueError, 'incompatible|unversioned'):
                executor.build_execution_task(state(), benchmark, config,
                    Path('/campaign/batch/bench'), {'T(4,4)': 50})

    def test_vectorization_fallback_is_applied_to_driver_history_before_cache_key_use(self):
        original = state()
        saved = measured(fallback=True)
        with patch.object(executor, 'action_from_spec', side_effect=rebuild):
            result = executor.consume_execution_result(original,
                dict(implementation='rl_autoschedular_v6'), saved['assigned_cpus'],
                Path('/campaign/batch/bench'), saved)
        self.assertEqual(result, tuple(saved['execution_result']))
        self.assertFalse(original.transformation_history[0][-1].extras['vectorized'])
        self.assertEqual(original.execution_diagnostics['status'], 'measured')
        self.assertEqual(original.execution_diagnostics['assigned_cpus'], list(range(24, 36)))

    def test_infrastructure_failure_remains_none_for_existing_ppo_failure_handling(self):
        for status in ('timeout', 'crash', 'error', 'unavailable'):
            with self.subTest(status=status):
                original = state()
                before = original.transformation_history
                saved = dict(status=status, reason='worker lost or deadline exceeded')
                result = executor.consume_execution_result(original,
                    dict(implementation='rl_autoschedular_v6'), list(range(12)),
                    Path('/campaign/batch/bench'), saved)
                self.assertIsNone(result)
                self.assertIs(original.transformation_history, before)
                self.assertEqual(original.execution_diagnostics['status'], status)
                self.assertIn('deadline', original.execution_diagnostics['reason'])

    def test_execution_failure_preserves_reward_entries_and_missing_latency(self):
        original = state()
        saved = measured()
        saved.update(status='execution_error', reason='Native execution failed',
                     execution_result=[[-5.0, -20.0], 1.0, None, True, 0.5])
        with patch.object(executor, 'action_from_spec', side_effect=rebuild):
            result = executor.consume_execution_result(original,
                dict(implementation='rl_autoschedular_v6'), list(range(12)), Path('/out'), saved)
        self.assertEqual(result[0], [-5.0, -20.0])
        self.assertIsNone(result[2])
        self.assertEqual(original.execution_diagnostics['status'], 'execution_error')

    def test_malformed_remote_transition_count_does_not_enter_ppo(self):
        original = state()
        saved = measured()
        saved['execution_result'][0] = [0.30103]
        with self.assertRaisesRegex(RuntimeError, 'transition count'):
            executor.consume_execution_result(original, dict(implementation='rl_autoschedular_v6'),
                list(range(12)), Path('/out'), saved)

    def test_two_ordered_results_remain_associated_with_their_original_states(self):
        originals = [state('first'), state('second')]
        saved = [measured(elapsed=10, fallback=False), measured(elapsed=20, fallback=True)]
        with patch.object(executor, 'action_from_spec', side_effect=rebuild):
            results = [executor.consume_execution_result(original,
                dict(implementation='rl_autoschedular_v6'), record['assigned_cpus'],
                Path('/out') / original.bench_name, record)
                for original, record in zip(originals, saved)]
        self.assertEqual([r[2] for r in results], [10, 20])
        self.assertTrue(originals[0].transformation_history[0][-1].extras['vectorized'])
        self.assertFalse(originals[1].transformation_history[0][-1].extras['vectorized'])

    def test_dask_dispatch_uses_remote_results_without_admitting_native_work_on_four_cpu_driver(self):
        pools = []
        class Pool:
            def __init__(self, config, manifest_path, cache_context, output_root):
                self.closed = False
                self.calls = []
                self.reports = [dict(hostname='node-a', cpu_slots=8),
                                dict(hostname='node-b', cpu_slots=8)]
                pools.append(self)

            def start(self):
                return self.reports

            def map(self, tasks, progress=None):
                self.calls.append(json.loads(json.dumps(tasks, allow_nan=False)))
                results = []
                for row in tasks:
                    saved = measured(elapsed=10 + row['index'], fallback=row['index'] == 1)
                    task = dict(row['task'], cpus=saved['assigned_cpus'])
                    write_json(Path(task['out']) / 'request.json', task)
                    write_json(Path(task['out']) / 'result.json', saved)
                    results.append(saved)
                return results

            def close(self):
                self.closed = True

        def __execute_states():
            pass

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            manifest = directory / 'manifest.json'
            write_json(manifest, dict(entries=[dict(id=name, dataset='test', benchmark=name + '.mlir',
                estimated_memory_bytes=1024) for name in ('first', 'second')]))
            cache = directory / 'agent/logs/cache.json'
            write_json(cache, {})
            manager = SimpleNamespace()
            modules = {'utils.dask_manager': SimpleNamespace(ENABLED=False, DaskManager=lambda: manager),
                'utils.file_logger': SimpleNamespace(FileLogger=lambda:
                    SimpleNamespace(logs_dir=str(cache.parent), exec_data_file=str(cache)))}
            config = dict(implementation='rl_autoschedular_v6', execution_backend='dask',
                benchmark_manifest=str(manifest), json_file='unused', dask_node_count=0,
                execution_threads=12, seed=42, benchmark_timeout_seconds=600)
            originals = [state('first'), state('second')]
            benchmarks = [SimpleNamespace(bench_name=name, code='module {}', root_exec_time=100)
                          for name in ('first', 'second')]
            originals[1].bench_idx = 1
            with patch.object(executor, 'validate_training_baseline', return_value=context()) as baseline, \
                    patch('utils.implementation.import_autoschedular_module',
                          side_effect=lambda name, implementation: modules[name]), \
                    patch('scripts.train.dask_benchmarks.DaskBenchmarkPool', Pool), \
                    patch.object(executor, 'allocated_cpus') as local_cpus, \
                    patch.object(executor, 'memory_budget') as local_memory, \
                    patch.object(executor.runtime, 'launch') as native_launch, \
                    patch.object(executor, 'action_from_spec', side_effect=rebuild), \
                    patch.dict(os.environ, DASK_NODES='0', SLURM_CPUS_PER_TASK='4',
                               SLURM_MEM_PER_NODE='32768', CONFIG_FILE_PATH=str(directory / 'config.json')):
                selected = executor.install_dispatch(config, 'rl_autoschedular_v6')
                results = selected.map_objs(__execute_states, originals, benchmarks, {}, True)
                local_cpus.assert_not_called()
                local_memory.assert_not_called()
                native_launch.assert_not_called()
                self.assertFalse(baseline.call_args.kwargs['check_cpu_model'])
                self.assertEqual([row[2] for row in results], [10, 11])
                self.assertEqual([row['index'] for row in pools[0].calls[0]], [0, 1])
                self.assertTrue(all(not row['task']['cpus'] for row in pools[0].calls[0]))
                self.assertFalse(originals[1].transformation_history[0][-1].extras['vectorized'])
                selected.close_benchmark_dispatch()
                self.assertTrue(pools[0].closed)

    def test_elastic_pool_growth_updates_driver_and_persisted_resources_once(self):
        pools = []
        class Pool:
            def __init__(self, config, manifest_path, cache_context, output_root):
                self.reports = [dict(hostname='node-a', cpu_slots=2)]
                self.calls = 0
                pools.append(self)

            def start(self):
                return self.reports

            def map(self, tasks, progress=None):
                self.calls += 1
                if self.calls == 1:
                    # A real pool can extend its report list in place at a boundary.
                    self.reports.extend([dict(hostname='node-b', cpu_slots=2),
                                         dict(hostname='node-c', cpu_slots=2)])
                return [measured(elapsed=10 + row['index']) for row in tasks]

            def close(self):
                pass

        def __execute_states():
            pass

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            manifest = directory / 'manifest.json'
            write_json(manifest, dict(entries=[dict(id='first', dataset='test',
                benchmark='first.mlir', estimated_memory_bytes=1024)]))
            cache = directory / 'agent/logs/cache.json'
            write_json(cache, {})
            manager = SimpleNamespace()
            modules = {'utils.dask_manager': SimpleNamespace(DaskManager=lambda: manager),
                'utils.file_logger': SimpleNamespace(FileLogger=lambda:
                    SimpleNamespace(logs_dir=str(cache.parent), exec_data_file=str(cache)))}
            config = dict(implementation='rl_autoschedular_v6', execution_backend='dask',
                benchmark_manifest=str(manifest), json_file='unused', dask_node_count=0,
                execution_threads=12, seed=42, benchmark_timeout_seconds=600)
            benchmark = SimpleNamespace(bench_name='first', code='module {}', root_exec_time=100)
            with patch.object(executor, 'validate_training_baseline', return_value=context()), \
                    patch('utils.implementation.import_autoschedular_module',
                          side_effect=lambda name, implementation: modules[name]), \
                    patch('scripts.train.dask_benchmarks.DaskBenchmarkPool', Pool), \
                    patch.object(executor, 'action_from_spec', side_effect=rebuild), \
                    patch.object(executor, 'write_json', wraps=write_json) as writes, \
                    patch.dict(os.environ, DASK_NODES='0', CONFIG_FILE_PATH=str(directory / 'config.json')):
                selected = executor.install_dispatch(config, 'rl_autoschedular_v6')
                self.assertEqual(selected.benchmark_worker_count, 1)
                selected.map_objs(__execute_states, [state('first')], [benchmark], {}, True)
                self.assertEqual(selected.benchmark_worker_count, 3)
                resource_paths = list((directory / 'agent/logs/executions').glob('*/resource_context.json'))
                self.assertEqual(len(resource_paths), 1)
                saved = json.loads(resource_paths[0].read_text())
                self.assertEqual(saved['workers'], pools[0].reports)
                self.assertEqual(saved['execution_threads'], 12)
                selected.map_objs(__execute_states, [state('first')], [benchmark], {}, True)
                self.assertEqual(selected.benchmark_worker_count, 3)
                self.assertEqual(sum(Path(call.args[0]).name == 'resource_context.json'
                                     for call in writes.call_args_list), 2)
                selected.close_benchmark_dispatch()


if __name__ == '__main__':
    unittest.main()
