"""Preparation-only recovery contracts; no benchmark or compiler is invoked.

Written before implementation and intentionally not executed during setup.
"""
import json
from pathlib import Path
import tempfile
import unittest

from scripts.utils import prepare_execution_diagnostics as diagnostics
from scripts.utils.benchmark_data import digest, write_json
from scripts.utils.benchmark_inputs import INPUT_PROTOCOL


class ExecutionDiagnosticPreparation(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.repo = Path(self.temporary.name)
        self.source_run = self.repo / 'results/original'
        self.output = self.repo / 'results/diagnostics'
        self.entries = []
        for index, identity in enumerate(diagnostics.FAILED_IDS):
            stem, dataset = identity.rsplit('__', 1)
            source = self.repo / 'data' / dataset / (stem + '.mlir')
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text(f'// fixture {index}\nfunc.func @main(%x: tensor<2x2xf32>) '
                              '-> (tensor<2x2xf32>, i64) {}\n')
            self.entries.append(dict(id=identity, dataset=dataset, benchmark=source.name,
                operation_count='1' if index < 3 else '2', operation_types='["linalg.generic"]',
                operation_type_counts='{"linalg.generic": 1}' if index < 3 else '{"linalg.generic": 2}',
                category='single_operations' if index < 3 else 'multi_operation_blocks',
                split='train', source=str(source), sha256=digest(source), input_bytes=16,
                estimated_memory_bytes=256 * 1024**2 + 48))
        extra = self.repo / 'data/ops_and_blocks/unrelated.mlir'
        extra.write_text('unrelated payload; preserve')
        self.entries.append(dict(self.entries[0], id='unrelated__ops_and_blocks', dataset='ops_and_blocks',
                                 benchmark=extra.name, source=str(extra), sha256=digest(extra)))
        self.manifest = self.source_run / 'train/manifest.json'
        self.coverage = self.source_run / 'train/baselines/coverage.json'
        self.config = self.source_run / 'train/config.json'
        write_json(self.manifest, dict(schema_version=1, inventory_sha256='original', entries=self.entries))
        write_json(self.coverage, [dict(id=entry['id'], status='error', internal_ns=None,
                                       reason='original failure') for entry in self.entries[:-1]] +
                                 [dict(id=self.entries[-1]['id'], status='measured', internal_ns=100)])
        write_json(self.config, dict(implementation='rl_autoschedular_v6', seed=42,
            execution_threads=12, nb_iterations=1200, num_tile_sizes=7, order=[['T'], ['NT']],
            benchmark_timeout_seconds=300, benchmark_manifest=str(self.manifest),
            main_exec_data_file='', dask_node_count=0,
            json_file=str(self.source_run / 'train/baselines/train.json'),
            eval_json_file=str(self.source_run / 'eval/baselines/train.json'),
            results_dir=str(self.source_run / 'train/agent')))
        write_json(self.source_run / 'train/baselines/train.json',
                   {entry['id']: -1 if entry['id'] in diagnostics.FAILED_IDS else 100
                    for entry in self.entries})

    def prepare(self, **kwargs):
        return diagnostics.prepare_diagnostics(self.source_run, self.output, repo=self.repo, **kwargs)

    def previous_diagnostics(self):
        previous = self.repo / 'results/previous_diagnostics'
        config = json.loads(self.config.read_text())
        config['benchmark_input_protocol'] = INPUT_PROTOCOL
        write_json(previous / 'config.json', config)
        write_json(previous / 'manifest.json', dict(entries=self.entries[:-1]))
        remaining = set(diagnostics.FAILED_IDS[1:3])
        write_json(previous / 'baselines/coverage.json', [
            dict(id=entry['id'], status='error' if entry['id'] in remaining else 'measured',
                 internal_ns=None if entry['id'] in remaining else 100,
                 reason='Native deadline' if entry['id'] in remaining else None)
            for entry in self.entries[:-1]])
        return previous

    def test_retry_stages_only_remaining_failures_and_preserves_all_previous_results(self):
        previous = self.previous_diagnostics()
        before = {path: path.read_bytes() for path in previous.rglob('*') if path.is_file()}
        result = diagnostics.prepare_diagnostics(previous, self.output, repo=self.repo,
            source_is_diagnostics=True, execution_timeout=3600, timeout=3900)
        self.assertEqual(result['selected_ids'], list(diagnostics.FAILED_IDS[1:3]))
        self.assertEqual(set(result['skipped_measured_ids']),
                         set(diagnostics.FAILED_IDS) - set(diagnostics.FAILED_IDS[1:3]))
        self.assertEqual(result['source_diagnostics'], str(previous))
        self.assertEqual(result['workers'], 1)
        self.assertFalse(result['previous_timings_reused'])
        config = json.loads((self.output / 'config.json').read_text())
        self.assertEqual(config['execution_timeout_seconds'], 3600)
        self.assertEqual(config['benchmark_timeout_seconds'], 3900)
        self.assertEqual(config['execution_threads'], 12)
        self.assertEqual(config['seed'], 42)
        self.assertEqual(config['benchmark_input_protocol'], INPUT_PROTOCOL)
        self.assertEqual(config['profiling'], 'compilation')
        self.assertEqual(config['order'], [['T'], ['NT']])
        manifest = json.loads((self.output / 'manifest.json').read_text())
        self.assertEqual({entry['id'] for entry in manifest['entries']},
                         set(diagnostics.FAILED_IDS[1:3]))
        self.assertEqual(len(list((self.output / 'benchmarks').glob('*.mlir'))), 2)
        self.assertFalse((self.output / 'baselines/train.json').exists())
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)

    def test_retry_rejects_all_measured_cases_before_writing(self):
        previous = self.previous_diagnostics()
        coverage = previous / 'baselines/coverage.json'
        rows = json.loads(coverage.read_text())
        for row in rows:
            row.update(status='measured', internal_ns=100)
        write_json(coverage, rows)
        with self.assertRaisesRegex(ValueError, 'No failed'):
            diagnostics.prepare_diagnostics(previous, self.output, repo=self.repo,
                                            source_is_diagnostics=True)
        self.assertFalse(self.output.exists())

    def test_retry_rejects_inconsistent_measured_results_before_writing(self):
        previous = self.previous_diagnostics()
        coverage = previous / 'baselines/coverage.json'
        rows = json.loads(coverage.read_text())
        rows[0]['internal_ns'] = -1
        write_json(coverage, rows)
        with self.assertRaisesRegex(ValueError, 'positive|timing'):
            diagnostics.prepare_diagnostics(previous, self.output, repo=self.repo,
                                            source_is_diagnostics=True)
        self.assertFalse(self.output.exists())

    def test_retry_rejects_duplicate_coverage_before_writing(self):
        previous = self.previous_diagnostics()
        coverage = previous / 'baselines/coverage.json'
        rows = json.loads(coverage.read_text())
        write_json(coverage, rows + rows[:1])
        with self.assertRaisesRegex(ValueError, 'once|coverage'):
            diagnostics.prepare_diagnostics(previous, self.output, repo=self.repo,
                                            source_is_diagnostics=True)
        self.assertFalse(self.output.exists())

    def test_retry_preserves_its_input_and_thread_contract(self):
        for field, value in [('benchmark_input_protocol', 'legacy'), ('execution_threads', 1)]:
            with self.subTest(field=field):
                previous = self.previous_diagnostics()
                config_path = previous / 'config.json'
                config = json.loads(config_path.read_text())
                config[field] = value
                write_json(config_path, config)
                with self.assertRaisesRegex(ValueError, 'protocol|12'):
                    diagnostics.prepare_diagnostics(previous, self.output, repo=self.repo,
                                                    source_is_diagnostics=True)
                self.assertFalse(self.output.exists())

    def test_stages_exactly_six_failures_with_one_worker_and_preserves_original_run(self):
        before = {path: path.read_bytes() for path in self.source_run.rglob('*') if path.is_file()}
        sources = {Path(entry['source']): Path(entry['source']).read_bytes() for entry in self.entries}
        result = self.prepare()
        self.assertEqual(result['selected_ids'], list(diagnostics.FAILED_IDS))
        self.assertEqual(result['workers'], 1)
        config = json.loads((self.output / 'config.json').read_text())
        self.assertEqual(config['execution_threads'], 12)
        self.assertEqual(config['execution_timeout_seconds'], 900)
        self.assertEqual(config['benchmark_timeout_seconds'], 1200)
        self.assertEqual(config['benchmark_input_protocol'], INPUT_PROTOCOL)
        self.assertEqual(config['seed'], 42)
        self.assertEqual(config['order'], [['T'], ['NT']])
        self.assertEqual(config['num_tile_sizes'], 7)
        self.assertEqual(config['json_file'], str(self.output / 'baselines/train.json'))
        self.assertEqual(config['main_exec_data_file'], '')
        manifest = json.loads((self.output / 'manifest.json').read_text())
        self.assertEqual({entry['id'] for entry in manifest['entries']}, set(diagnostics.FAILED_IDS))
        self.assertEqual({entry['category'] for entry in manifest['entries']},
                         {'single_operations', 'multi_operation_blocks'})
        self.assertEqual(len(list((self.output / 'benchmarks').glob('*.mlir'))), 6)
        self.assertTrue(all(path.is_symlink() for path in (self.output / 'benchmarks').glob('*.mlir')))
        self.assertFalse((self.output / 'baselines/train.json').exists())
        command = result['baseline_command']
        self.assertEqual(command[command.index('--workers') + 1], '1')
        self.assertEqual(command[command.index('--timeout') + 1], '1200')
        self.assertNotIn('sbatch', command)
        self.assertEqual(result['sanity_command'][1], 'scripts/utils/check_execution.py')
        self.assertFalse(result['previous_timings_reused'])
        for path, content in {**before, **sources}.items():
            self.assertEqual(path.read_bytes(), content)

    def test_existing_output_is_preserved_and_rejected(self):
        self.output.mkdir(parents=True)
        marker = self.output / 'old.txt'
        marker.write_text('preserve')
        with self.assertRaisesRegex(FileExistsError, 'fresh'):
            self.prepare()
        self.assertEqual(marker.read_text(), 'preserve')

    def test_changed_source_is_rejected_before_any_output_is_written(self):
        Path(self.entries[0]['source']).write_text('changed payload')
        with self.assertRaisesRegex(ValueError, 'Source changed'):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_six_selected_rows_must_still_be_recorded_failures(self):
        coverage = json.loads(self.coverage.read_text())
        coverage[0].update(status='measured', internal_ns=100)
        write_json(self.coverage, coverage)
        with self.assertRaisesRegex(ValueError, 'failed'):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_invalid_timeout_relationship_is_rejected_before_writes(self):
        with self.assertRaisesRegex(ValueError, 'exceed'):
            self.prepare(execution_timeout=1200, timeout=900)
        self.assertFalse(self.output.exists())

    def test_output_cannot_be_created_under_the_dataset(self):
        self.output = self.repo / 'data/diagnostics'
        with self.assertRaisesRegex(ValueError, 'outside data'):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_output_guard_resolves_a_symlinked_dataset_root(self):
        alias = self.repo / 'alias_repo'
        alias.mkdir()
        (alias / 'data').symlink_to(self.repo / 'data', target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'outside data'):
            diagnostics.prepare_diagnostics(self.source_run, self.repo / 'data/diagnostics', repo=alias)
        self.assertFalse((self.repo / 'data/diagnostics').exists())


if __name__ == '__main__':
    unittest.main()
