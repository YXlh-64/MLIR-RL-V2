"""Schedule reports preserve chosen actions, fallbacks, failures and resume history."""
import importlib
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.utils.benchmark_data import write_json
from test_multithreaded_execution import resource_metadata


class ScheduleReports(unittest.TestCase):
    def setUp(self):
        self.assertTrue(Path('scripts/utils/benchmark_schedules.py').exists(),
                        'Shared schedule reporting is missing')
        self.report = importlib.import_module('scripts.utils.benchmark_schedules')
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.entries = [dict(id=name, dataset='paper', benchmark=name + '.mlir')
                        for name in ('a', 'b')]

    def action(self, symbol, parameters=None, **extras):
        return dict(symbol=symbol, parameters=parameters, ready=True, sub_actions=[],
                    extras=dict(operation_tag='operation_0', **extras))

    def batch(self, name, benchmark='a', status='measured'):
        batch = self.root / 'agent/logs/executions/session' / name
        case = batch / benchmark
        chosen = [[self.action('I', [1, 0, 2]), self.action('V', vectorized=True)]]
        returned = [[self.action('I', [1, 0, 2]), self.action('V', vectorized=False)]]
        write_json(case / 'request.json', dict(benchmark=dict(name=benchmark), sequence=chosen))
        write_json(case / 'result.json', dict(status=status, sequence=returned,
            execution_result=[[0, 0], 2. if status == 'measured' else 1.,
                              100 if status == 'measured' else None, False, .1],
            reason=None if status == 'measured' else 'compiler failed'))
        return batch

    def test_training_shows_chosen_and_returned_actions_and_keeps_one_record_per_benchmark(self):
        output = self.root / 'agent'
        batch = self.batch('batch_000001')
        self.report.update_training_schedules(output, batch, self.entries)
        text = (output / 'SCHEDULE.md').read_text()
        self.assertIn('<details>', text)
        self.assertIn('paper/a.mlir', text)
        self.assertIn('I(1,0,2)', text)
        self.assertIn('V(True)', text)
        self.assertIn('V(False)', text)
        self.assertIn('fallback', text.lower())
        self.assertIn('No recorded schedule', text)
        self.assertIn('request.json', text)
        self.report.update_training_schedules(output, self.batch('batch_000002', 'b'), self.entries)
        self.report.update_training_schedules(output, self.batch('batch_000003'), self.entries)
        text = (output / 'SCHEDULE.md').read_text()
        self.assertEqual(text.count('<details>'), 2)
        self.assertIn('batch_000003', text)
        self.assertNotIn('batch_000001', text)

    def test_training_failure_does_not_report_the_agents_fallback_speedup_as_measured(self):
        output = self.root / 'agent'
        self.report.update_training_schedules(output,
            self.batch('batch_000001', status='execution_error'), self.entries)
        text = (output / 'SCHEDULE.md').read_text()
        self.assertIn('execution_error', text)
        self.assertIn('compiler failed', text)
        self.assertNotIn('Training speedup:', text)

    def test_repeated_benchmark_report_uses_the_last_replica_and_preserves_its_failure(self):
        output = self.root / 'agent'
        batch = self.batch('batch_000001')
        replica = batch / 'a/replica_000001'
        sequence = [[self.action('T', [8, 8])]]
        write_json(replica / 'request.json', dict(benchmark=dict(name='a'), sequence=sequence))
        write_json(replica / 'result.json', dict(status='execution_error', sequence=sequence,
            execution_result=[[-20.0], 1.0, None, True, .1], reason='replica failed'))
        self.report.update_training_schedules(output, batch, self.entries)
        text = (output / 'SCHEDULE.md').read_text()
        self.assertIn('replica_000001', text)
        self.assertIn('T(8,8)', text)
        self.assertIn('replica failed', text)
        self.assertIn('execution_error', text)
        self.assertNotIn('Training speedup:', text)

    def test_backfill_uses_latest_existing_artifacts_and_survives_missing_worker_results(self):
        output = self.root / 'agent'
        self.batch('batch_000001', 'b')
        batch = self.batch('batch_000002')
        (batch / 'a/result.json').unlink()
        self.report.backfill_training_schedules(output, output / 'logs/executions', self.entries)
        text = (output / 'SCHEDULE.md').read_text()
        self.assertIn('paper/a.mlir', text)
        self.assertIn('paper/b.mlir', text)
        self.assertIn('missing_result', text)
        self.assertIn('V(True)', text)
        before = (output / 'SCHEDULE.md').read_bytes()
        self.report.backfill_training_schedules(output, output / 'logs/executions', self.entries)
        self.assertEqual((output / 'SCHEDULE.md').read_bytes(), before)

    def test_evaluation_links_chosen_actions_actual_application_and_ir_with_full_coverage(self):
        output = self.root / 'evaluation'
        stage = output / 'checkpoints/model_1000/a/schedule'
        write_json(stage / 'schedule.json', [dict(operation='operation_0', action='T(8,4,4)', ready=True)])
        write_json(stage / 'applied_actions.json', [dict(operation='operation_0',
            planned='T(8,4,4)', actual='T(8,4,4)', status='applied')])
        (stage / 'scheduled.mlir').write_text('saved IR artifact')
        rows = [dict(benchmark='a', checkpoint='model_1000', status='valid', speedup=2.),
                dict(benchmark='b', checkpoint='model_1000', status='scheduling_failed', reason='timeout')]
        self.report.write_evaluation_schedules(output, self.entries,
            [dict(label='model_1000', checkpoint='/checkpoints/model_1000.pt')], rows)
        text = (output / 'SCHEDULE.md').read_text()
        self.assertEqual(text.count('<details>'), 2)
        for value in ('model_1000', 'T(8,4,4)', 'Applied:', 'scheduled.mlir',
                      'schedule.json', 'scheduling_failed', 'timeout'):
            self.assertIn(value, text)

    def test_training_dispatch_updates_the_report_after_collecting_worker_results(self):
        from scripts.train import benchmark_executor as executor
        output = self.root / 'agent'
        logs = output / 'logs'
        cache = logs / 'exec_data.json'
        write_json(cache, {})
        entries = [dict(entry, estimated_memory_bytes=1024) for entry in self.entries]
        manifest = self.root / 'manifest.json'
        write_json(manifest, dict(entries=entries))
        manager = SimpleNamespace()
        modules = {
            'utils.dask_manager': SimpleNamespace(DaskManager=lambda: manager),
            'utils.file_logger': SimpleNamespace(FileLogger=lambda:
                SimpleNamespace(logs_dir=str(logs), exec_data_file=str(cache))),
        }
        config = dict(benchmark_manifest=str(manifest), json_file='unused',
                      implementation='rl_autoschedular_v6', dask_node_count=0)
        def execute(task, python, timeout, threads):
            directory = Path(task['out'])
            sequence = task['sequence']
            result = [[0], 2., 100, False, .1]
            saved = dict(status='measured', sequence=sequence,
                         execution_result=result, assigned_cpus=task['cpus'])
            write_json(directory / 'result.json', saved)
            return saved
        def __execute_states():
            pass
        with patch.object(executor, 'validate_training_baseline', return_value=resource_metadata(1)), \
                patch('utils.implementation.import_autoschedular_module',
                      side_effect=lambda name, implementation: modules[name]), \
                patch.object(executor, 'allocated_cpus', return_value=[0]), \
                patch.object(executor, 'memory_budget', return_value=1024**3), \
                patch.object(executor.runtime, 'launch', side_effect=execute), \
                patch.object(executor, 'action_from_spec', side_effect=lambda spec, implementation:
                    SimpleNamespace(**spec)), \
                patch.dict(os.environ, DASK_NODES='0', CONFIG_FILE_PATH='unused'):
            executor.install_dispatch(config, 'rl_autoschedular_v6')
            manager.map_objs(__execute_states,
                [SimpleNamespace(bench_name='a', bench_idx=0, transformation_history=[[
                    SimpleNamespace(**self.action('T', [8, 4, 4]))]])],
                [SimpleNamespace(bench_name='a', code='module {}', root_exec_time=200)], {}, True)
        self.assertIn('T(8,4,4)', (output / 'SCHEDULE.md').read_text())


if __name__ == '__main__':
    unittest.main()
