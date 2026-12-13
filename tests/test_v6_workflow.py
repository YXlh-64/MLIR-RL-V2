"""Global V6 split and configuration contracts; execute only when requested."""
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
V6_CONFIG = ROOT / 'config/v6/v6_training.json'


class V6WorkflowContracts(unittest.TestCase):
    def module(self):
        return importlib.import_module('scripts.data.prepare_v6')

    def test_preparation_defaults_are_global_v6_paths(self):
        module = self.module()
        self.assertEqual(module.DEFAULT_TEMPLATE, V6_CONFIG)
        self.assertEqual(module.DEFAULT_RUN_ROOT, ROOT / 'results/v6_training')

    def entries(self):
        return [dict(dataset='ops_and_blocks', benchmark=f'case_{i}.mlir',
                     category=category, operation_types='["linalg.generic"]',
                     case_key=f'{category}_{i}')
                for category in ('single_operations', 'multi_operation_blocks') for i in range(10)]

    def test_split_is_reproducible_and_retains_both_categories(self):
        module = self.module()
        entries = self.entries()
        assigned = module.assign_splits(entries, {}, seed=42, eval_ratio=.2)
        self.assertEqual(assigned, module.assign_splits(list(reversed(entries)), {}, seed=42, eval_ratio=.2))
        for category in ('single_operations', 'multi_operation_blocks'):
            self.assertEqual(sum(assigned[e['case_key']] == 'eval' for e in entries
                                 if e['category'] == category), 2)

    def test_existing_membership_propagates_to_content_duplicates(self):
        module = self.module()
        entries = self.entries()
        original = entries[0]
        duplicate = dict(original, dataset='mlir_rl_v1_paper', benchmark='duplicate.mlir')
        pinned = {(original['dataset'], original['benchmark']): 'eval'}
        assigned = module.assign_splits(entries + [duplicate], pinned, seed=42, eval_ratio=.2)
        self.assertEqual(assigned[duplicate['case_key']], 'eval')

    def test_conflicting_existing_membership_is_rejected(self):
        module = self.module()
        entries = self.entries()
        duplicate = dict(entries[0], dataset='mlir_rl_v1_paper', benchmark='duplicate.mlir')
        pinned = {(entries[0]['dataset'], entries[0]['benchmark']): 'train',
                  (duplicate['dataset'], duplicate['benchmark']): 'eval'}
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            module.assign_splits(entries + [duplicate], pinned, seed=42, eval_ratio=.2)

    def test_only_workflow_controls_change_from_current_v6(self):
        reference = json.loads((ROOT / 'config/v6/v6_current_features.json').read_text())
        campaign = json.loads(V6_CONFIG.read_text())
        overrides = {'nb_iterations', 'execution_threads', 'benchmark_manifest',
                     'single_operations_manifest', 'benchmarks_folder_path', 'results_dir',
                     'json_file', 'eval_json_file', 'tags', 'training_diagnostics',
                     'diagnostics_decisions_per_iteration', 'require_execution_sanity',
                     'execution_sanity_result', 'execution_timeout_seconds',
                     'benchmark_timeout_seconds', 'benchmark_input_protocol', 'execution_backend',
                     'dask_benchmark_workers', 'dask_benchmark_min_workers',
                     'dask_benchmark_cpus_per_worker',
                     'dask_benchmark_memory_gib', 'dask_benchmark_partition', 'dask_benchmark_qos',
                     'dask_benchmark_constraint', 'dask_benchmark_walltime',
                     'dask_benchmark_startup_timeout_seconds'}
        self.assertEqual({k: v for k, v in reference.items() if k not in overrides},
                         {k: v for k, v in campaign.items() if k not in overrides})
        self.assertEqual(campaign['nb_iterations'], 1200)
        self.assertEqual(campaign['execution_threads'], 12)
        self.assertEqual(campaign['execution_backend'], 'dask')
        self.assertEqual(campaign['dask_benchmark_workers'], 4)
        self.assertEqual(campaign.get('dask_benchmark_min_workers'), 1)
        self.assertEqual(campaign['dask_benchmark_cpus_per_worker'], 24)
        self.assertEqual(campaign['dask_benchmark_memory_gib'], 160)
        self.assertEqual(campaign['dask_node_count'], 0)
        self.assertEqual(campaign['main_exec_data_file'], '')

    def test_checked_evaluation_can_select_v6_without_native_execution(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            config = directory / 'config.json'
            config.write_text(json.dumps({'implementation': 'rl_autoschedular_v6'}))
            manifest = directory / 'manifest.json'
            manifest.write_text(json.dumps({'entries': []}))
            (directory / 'model.pt').write_bytes(b'dry-run fixture; no checkpoint loading')
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/eval/evaluate_benchmarks.py'),
                '--manifest', str(manifest), '--config', str(config),
                '--checkpoint', str(directory / 'model.pt'), '--output', str(directory / 'output'),
                '--executor-implementation', 'rl_autoschedular_v6', '--threads', '1',
                '--memory-gib', '16', '--dry-run'],
                cwd=ROOT, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('MLIR executor: rl_autoschedular_v6', result.stdout)
            self.assertFalse((directory / 'output').exists())


class V6PreparationLauncher(unittest.TestCase):
    def launch(self, *, slurm=False, bound=False, extra=(), run_root=None):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'scripts/data').mkdir(parents=True)
            (root / 'scripts/utils').mkdir(parents=True)
            (root / 'bin').mkdir()
            script = root / 'scripts/data/prepare_v6.sh'
            script.write_text((ROOT / 'scripts/data/prepare_v6.sh').read_text())
            (root / 'scripts/utils/environment.sh').write_text('export PATH="$STUB_BIN:$PATH"\n')
            python = root / 'bin/python'
            python.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$ARGV_LOG"\n')
            python.chmod(0o755)
            step = root / 'bin/srun'
            step.write_text('#!/bin/bash\nprintf "%s\\n" "$1" > "$STEP_LOG"\nshift\nexec "$@"\n')
            step.chmod(0o755)
            env = {key: value for key, value in os.environ.items()
                   if not key.startswith('SLURM_')}
            env.update(STUB_BIN=str(root / 'bin'), ARGV_LOG=str(root / 'argv'),
                       STEP_LOG=str(root / 'step'))
            env.pop('RUN_ROOT', None)
            env.pop('V6_CONFIG', None)
            if run_root is not None:
                env['RUN_ROOT'] = run_root
            if slurm:
                env.update(SLURM_JOB_ID='fixture', SLURM_SUBMIT_DIR=str(root))
                if bound:
                    env['SLURM_STEP_ID'] = '0'
            result = subprocess.run(['bash', str(script), *extra], cwd=root,
                                    env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual((root / 'argv').read_text().splitlines(), [
                'scripts/data/prepare_benchmarks.py',
                '--csv', 'config/v6/v6_training_benchmarks.csv',
                '--inventory', 'experiments/01_performance_diagnosis/benchmark_inventory.csv',
                '--output', run_root or 'results/v6_training',
                '--template', 'config/v6/v6_training.json',
                '--category', 'single_operations', 'multi_operation_blocks', *extra])
            if slurm and not bound:
                self.assertEqual((root / 'step').read_text().strip(), '--cpu-bind=cores')
            else:
                self.assertFalse((root / 'step').exists())

    def test_default_preparation_uses_csv_membership_and_one_canonical_directory(self):
        self.launch()

    def test_slurm_preparation_binds_once_and_forwards_generic_csv_options(self):
        self.launch(slurm=True, extra=('--csv', 'custom selection.csv', '--dry-run'),
                    run_root='custom run')

    def test_already_bound_preparation_does_not_start_a_nested_slurm_step(self):
        self.launch(slurm=True, bound=True)


if __name__ == '__main__':
    unittest.main()
