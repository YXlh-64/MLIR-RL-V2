"""Full-program staging and delegation contracts; no native execution."""
import contextlib
import csv
import importlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts.utils.benchmark_data import digest


class FullModelLauncher(unittest.TestCase):
    def setUp(self):
        try:
            self.module = importlib.import_module('scripts.eval.full_models')
        except ModuleNotFoundError:
            self.fail('The full-program launcher is not implemented')
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / 'data/full_models/model.mlir'
        self.source.parent.mkdir(parents=True)
        self.source.write_text('module {\nfunc.func @network(%arg0: tensor<2x3xf32>, '
            '%arg1: tensor<i64>) -> tensor<2x3xf32> {\n'
            '%w = arith.constant dense<1.0> : tensor<2x3xf32>\n'
            'return %arg0 : tensor<2x3xf32>\n}\n}')
        self.inventory = self.root / 'inventory.csv'
        self.write_inventory()
        self.config = self.root / 'config.json'
        self.config.write_text(json.dumps(dict(implementation='rl_autoschedular_v6',
            results_dir=str(self.root / 'agent'), nb_iterations=1200)))
        self.checkpoint = self.root / 'model_1200.pt'
        self.output = self.root / 'full_models/model_1200'

    def write_inventory(self, duplicate=False):
        row = dict(dataset='full_models', benchmark='model.mlir', operation_count='2',
            operation_types='["linalg.matmul", "linalg.generic"]', category='full_models')
        with self.inventory.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
            writer.writerow(row if duplicate else dict(row, benchmark='absent.mlir',
                category='multi_operation_blocks'))

    def arguments(self):
        return ['--inventory', str(self.inventory), '--config', str(self.config),
            '--checkpoint', str(self.checkpoint), '--output', str(self.output)]

    def manifest(self):
        return self.module.build_manifest(self.inventory, repo=self.root)

    def test_manifest_keeps_whole_program_and_real_constants(self):
        manifest = self.manifest()
        self.assertEqual(len(manifest['entries']), 1)
        row = manifest['entries'][0]
        self.assertEqual(row['category'], 'full_models')
        self.assertEqual(row['source'], str(self.source))
        self.assertEqual(row['sha256'], digest(self.source))
        self.assertEqual(row['input_bytes'], 32)
        self.assertEqual(row['operation_count'], '2')
        self.assertGreaterEqual(row['estimated_memory_bytes'], 16 * 1024**3)
        self.assertFalse(row['missing_weights'])
        self.assertIn('not independently held out', manifest['evaluation_scope'])
        self.assertIn('dense<1.0>', self.source.read_text())

    def test_stream_scan_counts_cross_chunk_tokens_once(self):
        result = self.module.scan_source(self.source, chunk_bytes=13)
        self.assertEqual(result['sha256'], digest(self.source))
        self.assertEqual(result['static_tensor_syntax_bytes'], 4 * 24 + 8)
        self.assertEqual(result['largest_static_tensor_bytes'], 24)

    def test_missing_weights_are_retained_for_explicit_runtime_failure(self):
        self.source.write_text(self.source.read_text().replace('dense<1.0>',
            'dense_resource<__elided__>'))
        row = self.manifest()['entries'][0]
        self.assertTrue(row['missing_weights'])
        self.assertIn('__elided__', self.source.read_text())

    def test_duplicate_or_unsafe_inventory_rows_are_rejected(self):
        self.write_inventory(duplicate=True)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.manifest()
        self.inventory.write_text(self.inventory.read_text().replace('model.mlir', '../model.mlir'))
        with self.assertRaisesRegex(ValueError, 'Invalid'):
            self.manifest()

    def test_dry_run_needs_no_checkpoint_and_writes_nothing(self):
        with patch.object(self.module, 'ROOT', self.root), \
                patch('scripts.eval.evaluate_benchmarks.main') as evaluate, \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(self.module.main(self.arguments() + ['--dry-run']), 0)
        evaluate.assert_not_called()
        self.assertIn('checkpoint_present', output.getvalue())
        self.assertFalse(self.output.exists())

    def test_missing_checkpoint_fails_before_writing(self):
        with patch.object(self.module, 'ROOT', self.root), \
                self.assertRaisesRegex(ValueError, 'Checkpoint'):
            self.module.main(self.arguments())
        self.assertFalse(self.output.exists())

    def test_execution_delegates_to_shared_paired_evaluator_and_saves_geomean(self):
        self.checkpoint.write_bytes(b'weights loading belongs to the shared worker')
        def evaluate(argv):
            destination = Path(argv[argv.index('--output') + 1])
            destination.mkdir(parents=True)
            (destination / 'summary.json').write_text(json.dumps(dict(checkpoints={
                'model_1200': dict(attempted=1, valid=1, failed=0, common_geomean_speedup=1.25)})))
            return 0
        with patch.object(self.module, 'ROOT', self.root), \
                patch.object(self.module, 'memory_budget', return_value=376 * 1024**3), \
                patch('scripts.eval.evaluate_benchmarks.main', side_effect=evaluate) as shared, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.module.main(self.arguments()), 0)
        argv = shared.call_args.args[0]
        self.assertEqual(argv[argv.index('--workers') + 1], '1')
        self.assertEqual(argv[argv.index('--threads') + 1], '12')
        self.assertEqual(argv[argv.index('--max-source-mib') + 1], '16384')
        self.assertEqual(argv[argv.index('--timeout') + 1], '10800')
        self.assertEqual(json.loads((self.output / 'manifest.json').read_text())['entries'][0]['source'],
                         str(self.source))
        self.assertIn('1.250000x', (self.output / 'geometric_mean.md').read_text())

    def test_changed_manifest_is_not_overwritten(self):
        self.checkpoint.write_bytes(b'checkpoint')
        self.output.mkdir(parents=True)
        saved = self.output / 'manifest.json'
        saved.write_text('{"previous": true}')
        with patch.object(self.module, 'ROOT', self.root), \
                patch.object(self.module, 'memory_budget', return_value=376 * 1024**3), \
                self.assertRaisesRegex(ValueError, 'Existing manifest'):
            self.module.main(self.arguments())
        self.assertEqual(json.loads(saved.read_text()), {'previous': True})

    def test_insufficient_ram_fails_before_native_execution(self):
        self.checkpoint.write_bytes(b'checkpoint')
        with patch.object(self.module, 'ROOT', self.root), \
                patch.object(self.module, 'memory_budget', return_value=1024**3), \
                patch('scripts.eval.evaluate_benchmarks.main') as shared, \
                self.assertRaisesRegex(ValueError, 'RAM'):
            self.module.main(self.arguments())
        shared.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_explicit_memory_cap_cannot_exceed_the_real_allocation(self):
        self.checkpoint.write_bytes(b'checkpoint')
        with patch.object(self.module, 'ROOT', self.root), \
                patch.object(self.module, 'memory_budget', side_effect=[24 * 1024**3, 376 * 1024**3]), \
                patch('scripts.eval.evaluate_benchmarks.main') as shared, \
                self.assertRaisesRegex(ValueError, 'actual allocation'):
            self.module.main(self.arguments() + ['--memory-gib', '384'])
        shared.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_shell_uses_bound_cpu_step_and_serial_cpu_only_parent(self):
        script = self.root / 'scripts/eval/full_models.sh'
        script.parent.mkdir(parents=True)
        original = Path(__file__).resolve().parents[1] / 'scripts/eval/full_models.sh'
        script.write_text(original.read_text())
        environment = self.root / 'scripts/utils/environment.sh'
        environment.parent.mkdir()
        environment.write_text('export PATH="$STUB_BIN:$PATH"\n')
        binaries = self.root / 'bin'
        binaries.mkdir()
        python = binaries / 'python'
        python.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$ARGV_LOG"\n'
                          'printf "%s,%s,%s" "$OMP_NUM_THREADS" "$MKL_NUM_THREADS" '
                          '"$CUDA_VISIBLE_DEVICES" > "$ENV_LOG"\n')
        python.chmod(0o755)
        srun = binaries / 'srun'
        srun.write_text('#!/bin/bash\nprintf "%s" "$1" > "$STEP_LOG"\nshift\nexec "$@"\n')
        srun.chmod(0o755)
        env = {key: value for key, value in os.environ.items() if not key.startswith('SLURM_')}
        env.update(SLURM_JOB_ID='fixture', SLURM_SUBMIT_DIR=str(self.root), STUB_BIN=str(binaries),
            ARGV_LOG=str(self.root / 'argv'), ENV_LOG=str(self.root / 'env'), STEP_LOG=str(self.root / 'step'))
        result = subprocess.run(['bash', str(script), '--dry-run'], env=env,
            capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.root / 'step').read_text(), '--cpu-bind=cores')
        self.assertEqual((self.root / 'env').read_text(), '1,1,')
        self.assertEqual((self.root / 'argv').read_text().splitlines(),
                         ['scripts/eval/full_models.py', '--dry-run'])


if __name__ == '__main__':
    unittest.main()
