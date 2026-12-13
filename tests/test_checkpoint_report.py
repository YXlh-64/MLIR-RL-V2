"""Synthetic campaign reports: paired coverage, provenance and visible failures."""
import csv
import importlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.utils.benchmark_data import digest, write_json


class CheckpointReportTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(Path('scripts/checkpoint/report.py').exists(),
                        'The checkpoint comparison report has not been implemented')
        self.report = importlib.import_module('scripts.checkpoint.report')
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.evaluation = self.root / 'evaluation'
        self.output = self.root / 'report'
        self.manifest = self.root / 'manifest.json'
        self.entries = [dict(id='add_a__dataset', benchmark='add_a.mlir', dataset='dataset',
                             operation_types='["linalg.add"]'),
                        dict(id='add_b__dataset', benchmark='add_b.mlir', dataset='dataset',
                             operation_types='["linalg.add"]'),
                        dict(id='matmul_a__dataset', benchmark='matmul_a.mlir', dataset='dataset',
                             operation_types='["linalg.matmul"]')]
        write_json(self.manifest, dict(inventory_sha256='inventory-digest',
                   evaluation_scope='in_sample', entries=self.entries))
        self.campaign = dict(manifest_sha256=digest(self.manifest), inventory_sha256='inventory-digest',
            measurement_protocol='seeded', timing_basis='host_latency_ns', cpu_model='same CPU',
            threads=1, warmup=5, repeats=5, trials=3,
            checkpoints=[dict(label='v5_1200'), dict(label='v6_500')])
        self.rows = [dict(checkpoint=label, benchmark=entry['id'], status='valid',
                         speedup=speedup, baseline_ns=100, candidate_ns=100 / speedup,
                         fixture_sha256='fixture-' + entry['id'], cpu_model='same CPU',
                         measurement_protocol='seeded', timing_basis='host_latency_ns', threads=1)
                     for label, speedup in [('v5_1200', 2.0), ('v6_500', 4.0)]
                     for entry in self.entries[:2]]
        self.save()

    def save(self):
        write_json(self.evaluation / 'campaign.json', self.campaign)
        # Deliberately accept nonfinite legacy input; reports must exclude it.
        (self.evaluation / 'evaluations.json').write_text(json.dumps(self.rows))

    def test_report_uses_paired_coverage_and_keeps_missing_operation_types(self):
        self.rows[3].update(status='incorrect', speedup=None)
        self.save()
        summary = self.report.build_report(self.evaluation, self.manifest, self.output)
        self.assertEqual(summary['global']['common_valid_benchmarks'], ['add_a__dataset'])
        add = summary['operation_types']['linalg.add']
        self.assertEqual(add['checkpoints']['v6_500']['common_geomean_speedup'], 4.0)
        self.assertEqual(add['checkpoints']['v6_500']['failed'], 1)
        missing = summary['operation_types']['linalg.matmul']
        self.assertEqual(missing['common_valid_benchmarks'], [])
        self.assertEqual(missing['checkpoints']['v6_500']['missing'], 1)
        self.assertIsNone(missing['checkpoints']['v6_500']['common_geomean_speedup'])
        with (self.output / 'per_benchmark_speedups.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 6)
        self.assertEqual(sum(r['status'] == 'missing' for r in rows), 2)
        self.assertIn('baseline_ns', rows[0])
        from matplotlib import image
        for name in ('operation_type_speedups.png', 'per_benchmark_speedups.png'):
            self.assertGreater(image.imread(self.output / name).shape[0], 100)
        self.assertEqual(json.loads((self.output / 'summary.json').read_text()), summary)

    def test_accepts_trial_measurements_produced_by_the_evaluator(self):
        from scripts.eval.evaluate_benchmarks import aggregate_trials
        for row in self.rows:
            trials = [dict(status='valid', speedup=row['speedup'],
                           baseline_ns=row['baseline_ns'], candidate_ns=row['candidate_ns'])
                      for _ in range(self.campaign['trials'])]
            row.update(aggregate_trials(trials, self.campaign['trials']))
        self.save()
        try:
            summary = self.report.build_report(self.evaluation, self.manifest, self.output)
        except ValueError as error:
            self.fail(f'Evaluator trial measurements must be accepted by the reporter: {error}')
        self.assertEqual(summary['global']['common_valid_benchmarks'],
                         ['add_a__dataset', 'add_b__dataset'])
        self.assertEqual(summary['operation_types']['linalg.add']['checkpoints']['v6_500']
                         ['common_geomean_speedup'], 4.0)
        self.assertTrue((self.output / 'operation_type_speedups.png').exists())

    def test_missing_entire_checkpoint_does_not_create_false_common_coverage(self):
        self.rows = self.rows[:2]
        self.save()
        summary = self.report.build_report(self.evaluation, self.manifest, self.output)
        self.assertEqual(summary['global']['common_valid_benchmarks'], [])
        self.assertIn('v6_500', summary['global']['checkpoints'])
        self.assertEqual(summary['global']['checkpoints']['v6_500']['missing'], 3)

    def test_nonfinite_speedups_are_excluded_and_report_json_stays_finite(self):
        self.rows[2]['speedup'] = float('nan')
        self.save()
        summary = self.report.build_report(self.evaluation, self.manifest, self.output)
        self.assertEqual(summary['global']['common_valid_benchmarks'], ['add_b__dataset'])
        self.assertNotIn('NaN', (self.output / 'summary.json').read_text())

    def test_boolean_and_string_speedups_are_invalid_measurements(self):
        for value in (True, '4.0'):
            with self.subTest(value=value):
                self.rows[2]['speedup'] = value
                self.save()
                summary = self.report.build_report(self.evaluation, self.manifest, self.output)
                self.assertEqual(summary['global']['common_valid_benchmarks'], ['add_b__dataset'])
                self.assertEqual(summary['global']['checkpoints']['v6_500']['valid'], 1)

    def test_rejects_different_fixture_hashes(self):
        self.rows[2]['fixture_sha256'] = 'another-fixture'
        self.save()
        with self.assertRaisesRegex(ValueError, 'fixture'):
            self.report.build_report(self.evaluation, self.manifest, self.output)

    def test_rejects_row_protocol_or_cpu_mismatch(self):
        for field, value in [('measurement_protocol', 'another'), ('cpu_model', 'other CPU'),
                             ('threads', 2)]:
            with self.subTest(field=field):
                self.rows[0][field] = value
                self.save()
                with self.assertRaisesRegex(ValueError, 'protocol|CPU|hardware'):
                    self.report.build_report(self.evaluation, self.manifest, self.output)
                self.rows[0][field] = self.campaign[field]

    def test_rejects_manifest_or_inventory_digest_mismatch(self):
        for field in ('manifest_sha256', 'inventory_sha256'):
            with self.subTest(field=field):
                original = self.campaign[field]
                self.campaign[field] = 'different'
                self.save()
                with self.assertRaisesRegex(ValueError, 'manifest|inventory'):
                    self.report.build_report(self.evaluation, self.manifest, self.output)
                self.campaign[field] = original

    def test_rejects_duplicate_rows(self):
        self.rows.append(self.rows[0].copy())
        self.save()
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.report.build_report(self.evaluation, self.manifest, self.output)


if __name__ == '__main__':
    unittest.main()
