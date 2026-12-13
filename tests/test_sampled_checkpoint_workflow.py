"""Check the sampled comparison launcher without running compiler benchmarks."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import textwrap
import unittest


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / 'experiments/01_performance_diagnosis/compare_checkpoints.sbatch'


class SampledCheckpointWorkflow(unittest.TestCase):
    def run_launcher(self, *arguments, root=ROOT, **environment):
        return subprocess.run(
            ['bash', str(LAUNCHER), *arguments], cwd=ROOT, capture_output=True,
            text=True, timeout=30,
            env={**os.environ, 'SLURM_SUBMIT_DIR': str(root), **environment},
        )

    def test_dry_run_selects_24_operations_without_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'comparison'
            result = self.run_launcher('--output', str(output), '--dry-run')
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(sum(line.startswith('single_operations ') for line in result.stdout.splitlines()), 24)
            self.assertIn('execution_profiling.py run', result.stdout)
            self.assertIn('--checkpoint checkpoints/model_1000.pt', result.stdout)
            self.assertIn('--config config/v6/v6_current_features.json', result.stdout)
            for method in ('mlir_baseline', 'mlir_rl', 'torch_eager', 'torch_inductor', 'tensorflow_xla'):
                self.assertIn(method, result.stdout)
            self.assertIn('--threads 8', result.stdout)
            self.assertFalse(output.exists())

    def test_default_manifest_selects_only_requested_checkpoint(self):
        policies = json.loads((ROOT / 'config/v6/checkpoints_model_1000.json').read_text())
        self.assertEqual(len(policies), 1)
        self.assertEqual(policies[0]['checkpoint'], 'checkpoints/model_1000.pt')
        self.assertEqual(policies[0]['config'], 'config/v6/v6_current_features.json')
        self.assertEqual(policies[0]['implementation'], 'rl_autoschedular_v6')

    def test_unknown_options_are_rejected_before_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'comparison'
            result = self.run_launcher('--output', str(output), '--unknown')
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn('Unknown option', result.stderr)
            self.assertFalse(output.exists())

    def test_partial_evaluation_still_reports_and_preserves_failure_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'scripts/utils').mkdir(parents=True)
            (root / 'config/v6').mkdir(parents=True)
            (root / 'experiments/01_performance_diagnosis').mkdir(parents=True)
            (root / 'checkpoints').mkdir()
            (root / 'scripts/utils/environment.sh').write_text('true\n')
            (root / 'config/v6/checkpoints_model_1000.json').write_text(json.dumps([
                dict(checkpoint='checkpoints/model_1000.pt', config='config/v6/v6_current_features.json')]))
            (root / 'checkpoints/model_1000.pt').touch()
            (root / 'config/v6/v6_current_features.json').write_text('{}\n')
            (root / 'experiments/01_performance_diagnosis/sampled_benchmarks.csv').write_text(
                'dataset,benchmark,category\ndataset,a.mlir,single_operations\ndataset,b.mlir,single_operations\n')
            (root / 'experiments/01_performance_diagnosis/execution_profiling.py').write_text(textwrap.dedent('''
                import csv, json, sys
                from pathlib import Path
                output = Path(sys.argv[sys.argv.index('--output') + 1]) / 'single_operations'
                output.mkdir(parents=True)
                methods = ['mlir_baseline', 'mlir_rl', 'torch_eager', 'torch_inductor', 'tensorflow_xla']
                (output / 'campaign.json').write_text(json.dumps(dict(methods=methods, trials=3)))
                rows = [dict(dataset='dataset', benchmark=name, method=method,
                    valid_trials=0 if name == 'b.mlir' and method == 'tensorflow_xla' else 3,
                    median_validated_speedup=2 if name == 'a.mlir' else 8,
                    artifacts='artifacts/dataset/' + name[:-5])
                    for name in ('a.mlir', 'b.mlir') for method in methods]
                with (output / 'comparison.csv').open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                stage = output / 'artifacts/dataset/a/methods/mlir_rl'
                stage.mkdir(parents=True)
                (stage / 'result.json').write_text(json.dumps(dict(schedule_status='partial')))
                sys.exit(1)
            '''))
            result = self.run_launcher('--output', str(root / 'comparison'), root=root)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            markdown = root / 'comparison/single_operations/geometric_means.md'
            self.assertTrue(markdown.exists(), result.stdout + result.stderr)
            report = markdown.read_text()
            self.assertIn('| tensorflow_xla | 1/2 | 2.0000', report)
            self.assertIn('common valid benchmarks: 1/2', report)
            self.assertIn('dataset/a.mlir', report)
            self.assertIn('partial', report)


if __name__ == '__main__':
    unittest.main()
