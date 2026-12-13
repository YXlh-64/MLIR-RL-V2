"""Preparation and launcher checks; no Slurm submission or benchmark execution."""
import ast
import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = ROOT / 'experiments/02_matmul_study'


class PipelineTests(unittest.TestCase):
    def preparation(self):
        path = ROOT / 'scripts/data/prepare_benchmarks.py'
        self.assertTrue(path.exists(), 'MatMul preparation entry point is missing')
        spec = importlib.util.spec_from_file_location('matmul_prepare', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        original_prepare = module.prepare
        module.prepare = lambda *args, **kwargs: original_prepare(*args,
            inventory=ROOT / 'experiments/01_performance_diagnosis/benchmark_inventory.csv',
            operation='linalg.matmul', **kwargs)
        return module

    def test_preparation_preserves_split_and_policy_settings_and_can_repeat(self):
        prepare = self.preparation().prepare
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'prepared'
            prepare(EXPERIMENT / 'matmul_benchmarks.csv', output, EXPERIMENT / 'config.json')
            manifests = {split: json.loads((output / split / 'manifest.json').read_text())
                         for split in ('train', 'eval')}
            self.assertEqual([len(manifests[s]['entries']) for s in ('train', 'eval')], [389, 20])
            identities = {s: {e['id'] for e in manifests[s]['entries']} for s in manifests}
            self.assertTrue(identities['train'].isdisjoint(identities['eval']))
            contents = {s: {e['sha256'] for e in manifests[s]['entries']} for s in manifests}
            self.assertTrue(contents['train'].isdisjoint(contents['eval']))
            self.assertIn('held_out', manifests['eval']['evaluation_scope'])
            cfg = json.loads((output / 'train/config.json').read_text())
            original = json.loads((ROOT / 'config/v6/v6_current_features.json').read_text())
            changed = {'benchmarks_folder_path', 'results_dir', 'json_file', 'eval_json_file',
                       'benchmark_manifest', 'single_operations_manifest', 'tags'}
            self.assertEqual({k: v for k, v in cfg.items() if k not in changed},
                             {k: v for k, v in original.items() if k not in changed})
            self.assertEqual(Path(cfg['eval_json_file']), output / 'eval/baselines/train.json')
            for split, manifest in manifests.items():
                for entry in manifest['entries']:
                    self.assertEqual(entry['split'], split)
                    link = output / split / 'benchmarks' / (entry['id'] + '.mlir')
                    self.assertTrue(link.is_symlink())
                    self.assertEqual(link.resolve(), Path(entry['source']))
            self.assertFalse(Path(cfg['json_file']).exists(), 'Preparation fabricated timing data')
            saved = (output / 'train/manifest.json').read_bytes()
            prepare(EXPERIMENT / 'matmul_benchmarks.csv', output, EXPERIMENT / 'config.json')
            self.assertEqual((output / 'train/manifest.json').read_bytes(), saved)

    def test_dry_run_creates_no_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'not_created'
            summary = self.preparation().prepare(EXPERIMENT / 'matmul_benchmarks.csv',
                output, EXPERIMENT / 'config.json', dry_run=True)
            self.assertEqual(summary['counts'], {'train': 389, 'eval': 20})
            self.assertFalse(output.exists())

    def test_rejects_leakage_and_invalid_splits_before_writing(self):
        with (EXPERIMENT / 'matmul_benchmarks.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        first = next(dict(r) for r in rows if r['benchmark'] == 'matmul_1024_1024_128.mlir'
                     and r['dataset'] == 'mlir_rl_v1_paper')
        second = dict(first, dataset='ops_and_blocks', split='eval')
        first['split'] = 'train'
        prepare = self.preparation().prepare
        for invalid, message in (([first, second], 'overlap'),
                                 ([dict(first, split='test'), second], 'split')):
            with self.subTest(message=message), tempfile.TemporaryDirectory() as temporary:
                selection = Path(temporary) / 'selection.csv'
                with selection.open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(first))
                    writer.writeheader()
                    writer.writerows(invalid)
                output = Path(temporary) / 'not_created'
                with self.assertRaisesRegex(ValueError, message):
                    prepare(selection, output, EXPERIMENT / 'config.json')
                self.assertFalse(output.exists())

    def test_launcher_gpu_option_preserves_slurm_visibility_and_cpu_default(self):
        for options, device, visible in ((['--gpu'], 'cuda', '3'), ([], 'cpu', '')):
            with self.subTest(device=device):
                result = subprocess.run(['bash', 'scripts/train/train.sh',
                    'config/v6/v6_current_features.json', *options, '--dry-run'], cwd=ROOT,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES='3', BASH_ENV='/dev/null'),
                    text=True, capture_output=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f'Policy device: {device}\n', result.stdout)
                self.assertIn(f'CUDA_VISIBLE_DEVICES: {visible}\n', result.stdout)

    def test_driver_debug_log_stays_with_the_experiment_logs(self):
        tree = ast.parse((ROOT / 'scripts/train/train.py').read_text())
        call = next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute) and node.func.attr == 'basicConfig')
        filename = next(keyword.value for keyword in call.keywords if keyword.arg == 'filename')
        log_dir = EXPERIMENT / 'results/train/agent/logs'
        namespace = dict(os=os, FileLogger=lambda: SimpleNamespace(logs_dir=str(log_dir)))
        with patch.dict(os.environ, SLURM_JOB_ID='12345', SLURM_JOB_NAME='matmul-train'):
            actual = eval(compile(ast.Expression(filename), '<logging filename>', 'eval'), namespace)
        self.assertEqual(Path(actual), log_dir / 'matmul-train_12345.debug')


if __name__ == '__main__':
    unittest.main()
