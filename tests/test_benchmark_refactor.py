"""General benchmark entry points; no training campaigns or job submissions."""
import csv
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / 'experiments/01_performance_diagnosis/benchmark_inventory.csv'


class GeneralBenchmarkWorkflow(unittest.TestCase):
    def module(self, name):
        self.assertTrue((ROOT / (name.replace('.', '/') + '.py')).exists(), name)
        return importlib.import_module(name)

    def command(self, script, *arguments):
        return subprocess.run([sys.executable, str(ROOT / script), *map(str, arguments)],
                              cwd=ROOT, capture_output=True, text=True, timeout=60)

    def test_matmul_split_dry_run_uses_general_preparer_without_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'not_created'
            result = self.command('scripts/data/prepare_benchmarks.py',
                '--csv', 'experiments/02_matmul_study/matmul_benchmarks.csv',
                '--inventory', INVENTORY, '--operation', 'linalg.matmul',
                '--template', 'experiments/02_matmul_study/config.json',
                '--output', output, '--dry-run')
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('"train": 389', result.stdout)
            self.assertIn('"eval": 20', result.stdout)
            self.assertFalse(output.exists())

    def test_inventory_preserves_explicit_blocks_and_rejects_unsupported_categories(self):
        data = self.module('scripts.utils.benchmark_data')
        with INVENTORY.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        selected = [next(r for r in rows if r['category'] == category)
                    for category in ('single_operations', 'multi_operation_blocks')]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'inventory.csv'
            def save(values):
                with path.open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(selected[0]))
                    writer.writeheader()
                    writer.writerows(values)
            save(selected)
            self.assertEqual(len(data.inventory_entries(path)), 2)
            save([dict(selected[0], category='full_models')])
            with self.assertRaisesRegex(ValueError, 'unsupported|Unsupported'):
                data.inventory_entries(path)

    def test_shared_metrics_use_common_valid_cases_and_support_mixed_blocks(self):
        metrics = self.module('scripts.utils.benchmark_metrics')
        entries = [dict(id='a', operation_types=['linalg.matmul']),
                   dict(id='b', operation_types=['linalg.generic', 'linalg.matmul'])]
        rows = [dict(benchmark=name, checkpoint=label, status='valid', speedup=speedup)
                for name, label, speedup in [('a', 'old', 1.), ('b', 'old', 4.),
                                             ('a', 'new', 4.), ('b', 'new', 16.)]]
        summary = metrics.comparison_summary(rows)
        self.assertAlmostEqual(summary['checkpoints']['old']['common_geomean_speedup'], 2.)
        self.assertAlmostEqual(summary['checkpoints']['new']['common_geomean_speedup'], 8.)
        groups = metrics.operation_type_summary(rows, entries, ['old', 'new'])
        self.assertEqual(groups['linalg.matmul']['attempted_benchmarks'], 2)
        self.assertEqual(groups['linalg.generic']['attempted_benchmarks'], 1)
        rows[0]['speedup'] = True
        self.assertEqual(metrics.comparison_summary(rows)['common_valid_benchmarks'], ['b'])

    def test_missing_checkpoint_cannot_produce_an_unpaired_global_mean(self):
        metrics = self.module('scripts.utils.benchmark_metrics')
        rows = [dict(benchmark='a', checkpoint='old', status='valid', speedup=2.)]
        summary = metrics.comparison_summary(rows, labels=['old', 'new'])
        self.assertEqual(summary['common_valid_benchmarks'], [])
        self.assertIsNone(summary['checkpoints']['old']['common_geomean_speedup'])
        self.assertEqual(summary['checkpoints']['new']['attempted'], 0)

    def test_shared_runtime_and_executor_import_without_loading_policies(self):
        for name in ('scripts.utils.benchmark_runtime', 'scripts.train.benchmark_executor'):
            self.module(name)
        result = subprocess.run([sys.executable, '-c',
            'import sys; from scripts.utils import benchmark_runtime; '
            'from scripts.train import benchmark_executor; '
            'assert not any(n.startswith("rl_autoschedular_v") for n in sys.modules); '
            'assert "execution_profiling" not in sys.modules; '
            'assert "compilation_profiling" not in sys.modules'],
            cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_general_commands_expose_help_without_native_work(self):
        for script in ('scripts/baseline/measure_baselines.py', 'scripts/eval/evaluate_benchmarks.py',
                       'scripts/checkpoint/report.py'):
            with self.subTest(script=script):
                result = self.command(script, '--help')
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_one_report_command_merges_saved_campaigns_and_checks_protocols(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps(dict(inventory_sha256='inventory',
                evaluation_scope='held_out', entries=[dict(id='a', dataset='ops_and_blocks',
                benchmark='a.mlir', operation_types=['linalg.matmul'])])))
            base = dict(measurement_protocol='test', timing_basis='host_latency_ns',
                inventory_sha256='inventory', manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                cpu_model='test', threads=1, seed=42, warmup=5, repeats=5, trials=3,
                correctness_cases=3, rtol=1e-4, atol=1e-5, reference_level='original_mlir_equivalence',
                executor_implementation='rl_autoschedular_v5', preprocess='standard',
                runner_sha256='runner', backend_sha256='backend', executor_sources={}, compiler={}, workers=1)
            directories = []
            for label, speedup in (('old', 2.), ('new', 4.)):
                directory = root / label
                directory.mkdir()
                (directory / 'campaign.json').write_text(json.dumps(dict(base,
                    checkpoints=[dict(label=label)])))
                (directory / 'evaluations.json').write_text(json.dumps([dict(checkpoint=label,
                    benchmark='a', dataset='ops_and_blocks', status='valid', speedup=speedup,
                    operation_types=['linalg.matmul'], fixture_sha256='same_inputs')]))
                directories.append(directory)
            result = self.command('scripts/checkpoint/report.py', '--evaluations', *directories,
                                  '--manifest', manifest, '--output', root / 'report')
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            summary = json.loads((root / 'report/summary.json').read_text())
            self.assertEqual(set(summary['global']['checkpoints']), {'old', 'new'})
            self.assertTrue((root / 'report/per_benchmark_speedups.png').exists())
            result = self.command('scripts/checkpoint/report.py', '--evaluations', *directories,
                                  '--output', root / 'combined.json')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((root / 'combined.json').exists())
            changed = json.loads((directories[1] / 'campaign.json').read_text())
            changed['threads'] = 2
            (directories[1] / 'campaign.json').write_text(json.dumps(changed))
            result = self.command('scripts/checkpoint/report.py', '--evaluations', *directories,
                                  '--output', root / 'invalid.json')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('protocol', result.stderr.lower())
            self.assertFalse((root / 'invalid.json').exists())


if __name__ == '__main__':
    unittest.main()
