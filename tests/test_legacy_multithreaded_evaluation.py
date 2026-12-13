"""Legacy evaluation adapters must preserve membership, never historical timings.

These tests use file fixtures and a mocked shared entry point; they never load a
policy, compile MLIR, execute a benchmark, or submit a job.
"""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class LegacyEvaluationContracts(unittest.TestCase):
    def setUp(self):
        from scripts.eval import legacy_evaluation
        self.legacy = legacy_evaluation
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.addCleanup(patch.stopall)
        patch.object(legacy_evaluation, 'ROOT', self.root).start()
        patch.dict(os.environ, {}, clear=True).start()
        self.inventory = self.root / 'inventory.csv'
        self.inventory.write_text('canonical inventory\n')
        self.entries = []
        for name, category, count in [('single', 'single_operations', 1),
                                      ('block', 'multi_operation_blocks', 2)]:
            source = self.root / 'data/ops_and_blocks' / (name + '.mlir')
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text('module {}')
            self.entries.append(dict(id=name + '__ops_and_blocks', benchmark=name + '.mlir',
                dataset='ops_and_blocks', category=category, operation_count=str(count),
                operation_types='["linalg.matmul"]', operation_type_counts='{"linalg.matmul": 1}',
                source=str(source), sha256=legacy_evaluation.digest(source),
                input_bytes=1, estimated_memory_bytes=1))
        patch.object(legacy_evaluation, 'inventory_entries', return_value=self.entries).start()
        self.old = self.root / 'results/original'
        self.models = self.old / 'models'
        self.models.mkdir(parents=True)
        for step in (50, 100, 150, 175):
            (self.models / f'model_{step}.pt').write_bytes(b'untouched checkpoint')
        self.baseline = self.root / 'old_baselines.json'
        self.baseline.write_text(json.dumps({'single': -1, 'block': 'not a timing'}))
        self.config = dict(implementation='rl_autoschedular_v6', results_dir=str(self.old),
            eval_json_file=str(self.baseline), benchmarks_folder_path=str(self.root / 'data/ops_and_blocks'),
            main_exec_data_file=str(self.old / 'old_cache.json'), execution_threads=1)
        self.config_path = self.root / 'config.json'
        self.config_path.write_text(json.dumps(self.config))

    def test_legacy_range_stride_last_and_numeric_checkpoint_selectors(self):
        chosen = self.legacy.select_checkpoints(self.config,
            environment={'EVAL_START': '50', 'EVAL_END': '175', 'EVAL_STRIDE': '100'})
        self.assertEqual([p.name for p in chosen], ['model_100.pt', 'model_175.pt'])
        last = self.legacy.select_checkpoints(self.config,
            environment={'EVAL_LAST_ONLY': '1'})
        self.assertEqual([p.name for p in last], ['model_175.pt'])
        self.assertEqual(self.legacy.select_checkpoints(self.config, checkpoint='150'),
                         [self.models / 'model_150.pt'])
        self.assertEqual(self.legacy.select_checkpoints(self.config,
            environment={'EVAL_DIR': str(self.models), 'EVAL_CHECKPOINT': '150'}),
            [self.models / 'model_150.pt'])

    def test_old_json_values_are_ignored_and_both_operation_categories_remain(self):
        manifest = self.legacy.build_evaluation_manifest(self.config, inventory=self.inventory)
        self.assertEqual({e['category'] for e in manifest['entries']},
                         {'single_operations', 'multi_operation_blocks'})
        self.assertEqual(len(manifest['entries']), 2)
        self.assertNotIn('root_exec_time', manifest['entries'][0])

    def test_unknown_old_membership_fails_instead_of_dropping_workloads(self):
        self.baseline.write_text('{"custom_missing_operation": 1}')
        with self.assertRaisesRegex(ValueError, 'Unknown|unsupported'):
            self.legacy.build_evaluation_manifest(self.config, inventory=self.inventory)

    def test_explicit_manifest_does_not_read_missing_old_baselines(self):
        self.config['eval_json_file'] = str(self.root / 'absent.json')
        explicit = self.root / 'heldout.json'
        explicit.write_text(json.dumps({'entries': [self.entries[1]], 'evaluation_scope': 'held_out'}))
        manifest = self.legacy.build_evaluation_manifest(self.config,
            manifest=explicit, inventory=self.inventory)
        self.assertEqual([e['id'] for e in manifest['entries']], ['block__ops_and_blocks'])

    def test_prepared_heldout_manifest_wins_over_training_source_folder(self):
        baseline = self.root / 'prepared/eval/baselines/train.json'
        self.config['eval_json_file'] = str(baseline)
        manifest = baseline.parent.parent / 'manifest.json'
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({'entries': [self.entries[1]], 'evaluation_scope': 'held_out'}))
        result = self.legacy.build_evaluation_manifest(self.config, inventory=self.inventory)
        self.assertEqual([e['id'] for e in result['entries']], ['block__ops_and_blocks'])

    def test_adapter_calls_shared_pipeline_with_twelve_threads_and_separate_outputs(self):
        output = self.root / 'results/checked/new'
        original = self.config_path.read_bytes(), self.baseline.read_bytes()
        with patch('scripts.eval.evaluate_benchmarks.main', return_value=0) as run:
            result = self.legacy.main([str(self.config_path), '--checkpoint', '150',
                '--inventory', str(self.inventory), '--output', str(output), '--workers', '2'])
        self.assertEqual(result, 0)
        argv = run.call_args.args[0]
        self.assertEqual(argv[argv.index('--threads') + 1], '12')
        self.assertEqual(argv[argv.index('--workers') + 1], '2')
        self.assertEqual(Path(argv[argv.index('--output') + 1]), output / 'evaluation')
        policies = json.loads(Path(argv[argv.index('--checkpoint-manifest') + 1]).read_text())
        staged = json.loads(Path(policies[0]['config']).read_text())
        self.assertEqual(staged['execution_threads'], 12)
        self.assertEqual(staged['main_exec_data_file'], '')
        self.assertEqual(original, (self.config_path.read_bytes(), self.baseline.read_bytes()))
        with patch('scripts.eval.evaluate_benchmarks.main') as run:
            with self.assertRaisesRegex(ValueError, 'fresh|exists'):
                self.legacy.main([str(self.config_path), '--checkpoint', '150',
                    '--inventory', str(self.inventory), '--output', str(output)])
            run.assert_not_called()

    def test_output_inside_original_results_and_eval_force_are_rejected(self):
        with patch('scripts.eval.evaluate_benchmarks.main') as run:
            with self.assertRaisesRegex(ValueError, 'original|protected'):
                self.legacy.main([str(self.config_path), '--checkpoint', '150',
                    '--inventory', str(self.inventory), '--output', str(self.old / 'new_eval')])
            with patch.dict(os.environ, EVAL_FORCE='1'), self.assertRaisesRegex(ValueError, 'EVAL_FORCE'):
                self.legacy.main([str(self.config_path), '--checkpoint', '150',
                    '--inventory', str(self.inventory), '--output', str(self.root / 'new_eval')])
            run.assert_not_called()

    def test_schedule_only_and_automatic_worker_count_are_forwarded(self):
        with patch('scripts.eval.evaluate_benchmarks.main', return_value=0) as run:
            self.legacy.main([str(self.config_path), '--checkpoint', '150',
                '--inventory', str(self.inventory), '--output', str(self.root / 'new_eval'),
                '--workers', 'auto', '--schedule-only'])
        argv = run.call_args.args[0]
        self.assertIn('--schedule-only', argv)
        self.assertEqual(argv[argv.index('--workers') + 1], 'auto')

    def test_dry_run_does_not_create_outputs_or_call_native_runner(self):
        output = self.root / 'dry_run_only'
        with patch('scripts.eval.evaluate_benchmarks.main') as run:
            self.assertEqual(self.legacy.main([str(self.config_path), '--checkpoint', '150',
                '--inventory', str(self.inventory), '--output', str(output), '--dry-run']), 0)
        self.assertFalse(output.exists())
        run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
