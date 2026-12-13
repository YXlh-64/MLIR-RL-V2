"""Source-prepared evaluation regressions; native workers are substituted.

These tests are intentionally not run during the inspect/edit-only task.
"""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.eval import evaluate_benchmarks as evaluation
from scripts.utils.benchmark_data import RESOURCE_PROTOCOL, digest, write_json


class EvaluationContracts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / 'block.mlir'
        self.source.write_text('native-free fixture')
        self.manifest = self.root / 'manifest.json'
        self.entries = [dict(id='block', benchmark='block.mlir', dataset='ops_and_blocks',
            category='multi_operation_blocks', operation_count=2,
            operation_types='["linalg.matmul", "linalg.generic"]', source=str(self.source),
            sha256=digest(self.source), input_bytes=1, estimated_memory_bytes=1)]
        write_json(self.manifest, dict(entries=self.entries, inventory_sha256='inventory',
                                      evaluation_scope='held_out'))
        self.config = self.root / 'v6.json'
        write_json(self.config, dict(implementation='rl_autoschedular_v6', execution_threads=1,
                                    main_exec_data_file='/old/cache.json', json_file='/old/base.json',
                                    eval_json_file='/old/eval.json', seed=1))
        self.checkpoint = self.root / 'model.pt'
        self.checkpoint.write_bytes(b'checkpoint bytes; native loading is substituted')
        self.output = self.root / 'evaluation'
        self.calls = []

    def launch(self, task, python, timeout, threads):
        self.assertNotIn('MLIR_RL_EXECUTION_CACHE_CONTEXT', os.environ)
        self.assertNotIn('MLIR_RL_EXECUTION_THREADS', os.environ)
        self.calls.append(copy.deepcopy(task))
        destination, spec = Path(task['out']), task['config']
        destination.mkdir(parents=True, exist_ok=True)
        if task['mode'] == 'checkpoint':
            result = dict(status='compatible')
        elif task['mode'] == 'prepare':
            fixtures = Path(spec['run'])
            fixtures.mkdir(parents=True, exist_ok=True)
            (fixtures / 'inputs.npz').write_bytes(b'inputs')
            (fixtures / 'prepared.mlir').write_text('prepared')
            write_json(fixtures / 'manifest.json', dict(inputs=[],
                source_sha256=digest(spec['source']), inputs_sha256=digest(fixtures / 'inputs.npz'),
                prepared_sha256=digest(fixtures / 'prepared.mlir')))
            result = dict(status='prepared')
        elif task['mode'] == 'schedule':
            (destination / 'scheduled.mlir').write_text('scheduled block')
            write_json(destination / 'schedule.json', [])
            write_json(destination / 'applied_actions.json', [])
            result = dict(status='scheduled', schedule_status='applied')
        else:
            (destination / 'outputs.npz').write_bytes(b'outputs')
            result = dict(status='measured', threads=threads,
                assigned_cpu_affinity=task['cpus'],
                openmp_placement=dict(assigned_cpus=task['cpus'], max_threads=threads,
                                      places=[[cpu] for cpu in task['cpus']]),
                latency={'median_ns': 20 if task['method'] == 'mlir_baseline' else 10},
                internal_latency={'median_ns': 9})
        write_json(destination / 'result.json', result)
        return result

    def run_evaluation(self, extra=(), memory_bytes=4 * 1024**3):
        argv = ['--manifest', str(self.manifest), '--checkpoint', str(self.checkpoint),
                '--config', str(self.config), '--output', str(self.output),
                '--trials', '1', '--repeats', '1', '--warmup', '0', *extra]
        with patch.object(evaluation, 'allocated_cpus', return_value=list(range(24))), \
                patch.object(evaluation, 'memory_budget', return_value=memory_bytes), \
                patch.object(evaluation, 'cpu_model', return_value='fixture CPU'), \
                patch.object(evaluation, 'source_fingerprint', side_effect=lambda impl: {'implementation': impl}), \
                patch.object(evaluation, 'execution_runtime_fingerprint', return_value={'runtime.py': 'a'}), \
                patch.object(evaluation, 'compiler_fingerprint', return_value={'libomp.so': 'b'}), \
                patch.object(evaluation.runtime, 'load_environment'), \
                patch.object(evaluation.runtime, 'launch', side_effect=self.launch), \
                patch.object(evaluation.runtime, 'compare', return_value={'passed': True}), \
                patch.object(evaluation, 'write_evaluation_schedules'), \
                patch.dict(os.environ, CONDA_ENV='/fixture',
                    MLIR_RL_EXECUTION_CACHE_CONTEXT='old context', MLIR_RL_EXECUTION_THREADS='1'):
            return evaluation.main(argv)

    def test_default_budget_is_twelve_and_baseline_candidate_share_physical_slot(self):
        self.assertEqual(self.run_evaluation(), 0)
        measured = [task for task in self.calls if task['mode'] == 'measure']
        self.assertEqual(len(measured), 2)
        self.assertEqual(measured[0]['cpus'], measured[1]['cpus'])
        self.assertEqual(len(measured[0]['cpus']), 12)
        self.assertTrue(all(task['config']['executor_implementation'] == 'rl_autoschedular_v6'
                            for task in measured))
        campaign = json.loads((self.output / 'campaign.json').read_text())
        self.assertEqual(campaign['resource_protocol'], RESOURCE_PROTOCOL)
        self.assertEqual(campaign['execution_threads'], 12)
        self.assertEqual(campaign['execution_runtime_sources'], {'runtime.py': 'a'})
        rows = json.loads((self.output / 'evaluations.json').read_text())
        self.assertEqual(rows[0]['category'], 'multi_operation_blocks')
        self.assertEqual(rows[0]['assigned_physical_cpus'], measured[0]['cpus'])
        generated = json.loads((self.output / 'checkpoints/model/policy_config.json').read_text())
        self.assertEqual(generated['execution_threads'], 12)
        for key in ('main_exec_data_file', 'json_file', 'eval_json_file'):
            self.assertEqual(generated[key], '')

    def test_explicit_one_thread_override_remains_available(self):
        self.assertEqual(self.run_evaluation(['--threads', '1']), 0)
        measured = [task for task in self.calls if task['mode'] == 'measure']
        self.assertTrue(all(len(task['cpus']) == 1 for task in measured))

    def test_schedule_only_reports_schedules_without_measured_speedups(self):
        self.assertEqual(self.run_evaluation(['--schedule-only']), 0)
        self.assertFalse(any(task['mode'] == 'measure' for task in self.calls))
        rows = json.loads((self.output / 'evaluations.json').read_text())
        self.assertEqual(rows[0]['status'], 'scheduled')
        self.assertIsNone(rows[0]['speedup'])

    def test_source_changes_are_rejected_before_a_cached_valid_row_or_any_writes(self):
        self.assertEqual(self.run_evaluation(), 0)
        before = (self.output / 'campaign.json').read_bytes()
        self.source.write_text('changed source')
        self.calls.clear()
        with self.assertRaisesRegex(ValueError, 'Source changed'):
            self.run_evaluation()
        self.assertEqual(self.calls, [])
        self.assertEqual((self.output / 'campaign.json').read_bytes(), before)

    def test_corrupted_fixture_is_rejected_before_cached_row_reuse(self):
        self.assertEqual(self.run_evaluation(), 0)
        fixture = next((self.output / 'fixtures').rglob('inputs.npz'))
        fixture.write_bytes(b'corrupted')
        self.calls.clear()
        with self.assertRaisesRegex(ValueError, 'artifact'):
            self.run_evaluation()
        self.assertEqual(self.calls, [])

    def test_corrupted_schedule_or_measured_output_cannot_reenter_a_valid_cached_row(self):
        self.assertEqual(self.run_evaluation(), 0)
        paths = [next((self.output / 'checkpoints').rglob('scheduled.mlir')),
                 next((self.output / 'checkpoints').rglob('outputs.npz'))]
        for path in paths:
            original = path.read_bytes()
            path.write_bytes(b'corrupted native artifact')
            self.calls.clear()
            with self.assertRaisesRegex(ValueError, 'artifact'):
                self.run_evaluation()
            self.assertEqual(self.calls, [])
            path.write_bytes(original)

    def test_unknown_output_and_changed_budget_are_preserved_and_rejected(self):
        self.output.mkdir()
        marker = self.output / 'old.txt'
        marker.write_text('preserve')
        with self.assertRaisesRegex(ValueError, 'provenance'):
            self.run_evaluation()
        self.assertEqual(marker.read_text(), 'preserve')

    def test_complete_unchanged_evaluation_reuses_only_checked_artifacts(self):
        self.assertEqual(self.run_evaluation(), 0)
        self.calls.clear()
        self.assertEqual(self.run_evaluation(), 0)
        self.assertEqual(self.calls, [])
        with self.assertRaisesRegex(ValueError, 'settings'):
            self.run_evaluation(['--threads', '1'])

    def test_changed_memory_admission_budget_rejects_cached_results_before_writes(self):
        self.assertEqual(self.run_evaluation(), 0)
        before = (self.output / 'campaign.json').read_bytes()
        self.calls.clear()
        with self.assertRaisesRegex(ValueError, 'settings'):
            self.run_evaluation(memory_bytes=8 * 1024**3)
        self.assertEqual(self.calls, [])
        self.assertEqual((self.output / 'campaign.json').read_bytes(), before)

    def test_auto_executor_tracks_both_v5_and_v6_policies(self):
        other_config, other_checkpoint = self.root / 'v5.json', self.root / 'v5.pt'
        write_json(other_config, dict(implementation='rl_autoschedular_v5', seed=2))
        other_checkpoint.write_bytes(b'v5 checkpoint')
        policies = self.root / 'policies.json'
        write_json(policies, [dict(label='v5', config=str(other_config), checkpoint=str(other_checkpoint)),
                             dict(label='v6', config=str(self.config), checkpoint=str(self.checkpoint))])
        argv = ['--manifest', str(self.manifest), '--checkpoint-manifest', str(policies),
                '--output', str(self.output), '--schedule-only']
        with patch.object(evaluation, 'allocated_cpus', return_value=list(range(24))), \
                patch.object(evaluation, 'memory_budget', return_value=4 * 1024**3), \
                patch.object(evaluation, 'cpu_model', return_value='fixture CPU'), \
                patch.object(evaluation, 'source_fingerprint', side_effect=lambda impl: {'implementation': impl}), \
                patch.object(evaluation, 'execution_runtime_fingerprint', return_value={}), \
                patch.object(evaluation, 'compiler_fingerprint', return_value={}), \
                patch.object(evaluation.runtime, 'load_environment'), \
                patch.object(evaluation.runtime, 'launch', side_effect=self.launch), \
                patch.object(evaluation, 'write_evaluation_schedules'), \
                patch.dict(os.environ, CONDA_ENV='/fixture'):
            self.assertEqual(evaluation.main(argv), 0)
        schedules = [task for task in self.calls if task['mode'] == 'schedule']
        self.assertEqual({task['config']['executor_implementation'] for task in schedules},
                         {'rl_autoschedular_v5', 'rl_autoschedular_v6'})

    def test_shared_fixtures_can_be_reused_when_checkpoint_workers_receive_other_slots(self):
        other_checkpoint = self.root / 'other.pt'
        other_checkpoint.write_bytes(b'other weights, same architecture/config')
        policies = self.root / 'policies.json'
        write_json(policies, [dict(label='a', config=str(self.config), checkpoint=str(self.checkpoint)),
                             dict(label='b', config=str(self.config), checkpoint=str(other_checkpoint))])
        admissions = []

        def assigned(items, function, cpus, **kwargs):
            slot = cpus[:12] if not admissions else cpus[12:24]
            admissions.append(slot)
            return [function(entry, slot) for entry in items]

        argv = ['--manifest', str(self.manifest), '--checkpoint-manifest', str(policies),
                '--output', str(self.output), '--schedule-only', '--workers', 'auto']
        with patch.object(evaluation, 'allocated_cpus', return_value=list(range(24))), \
                patch.object(evaluation, 'memory_budget', return_value=4 * 1024**3), \
                patch.object(evaluation, 'cpu_model', return_value='fixture CPU'), \
                patch.object(evaluation, 'source_fingerprint', return_value={}), \
                patch.object(evaluation, 'execution_runtime_fingerprint', return_value={}), \
                patch.object(evaluation, 'compiler_fingerprint', return_value={}), \
                patch.object(evaluation, 'parallel_map', side_effect=assigned), \
                patch.object(evaluation.runtime, 'load_environment'), \
                patch.object(evaluation.runtime, 'launch', side_effect=self.launch), \
                patch.object(evaluation, 'write_evaluation_schedules'), \
                patch.dict(os.environ, CONDA_ENV='/fixture'):
            self.assertEqual(evaluation.main(argv), 0)
        self.assertNotEqual(admissions[0], admissions[1])
        self.assertEqual(sum(task['mode'] == 'prepare' for task in self.calls), 1)


if __name__ == '__main__':
    unittest.main()
