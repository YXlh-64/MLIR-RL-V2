"""Contracts for the single-node, all-single-operation workflow (no training)."""
import importlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
from types import SimpleNamespace
from scripts.utils import benchmark_data, benchmark_resources, benchmark_metrics
workflow = SimpleNamespace(**{name: getattr(module, name)
    for module in (benchmark_data, benchmark_resources, benchmark_metrics)
    for name in dir(module) if not name.startswith('_')})


class WorkflowContracts(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(workflow, 'single-operation workflow has not been implemented')

    def test_inventory_preserves_all_rows_and_preprocessing_names(self):
        entries = workflow.inventory_entries(
            ROOT / 'experiments/01_performance_diagnosis/benchmark_inventory.csv', ROOT, categories=['single_operations'])
        self.assertEqual(len(entries), 2602)
        self.assertEqual(len({e['id'] for e in entries}), len(entries))
        self.assertEqual(len({e['sha256'] for e in entries}), 1383)
        for e in entries:
            if e['benchmark'].startswith('conv_2d_'):
                self.assertTrue(e['id'].startswith('conv_2d_'))
            self.assertGreater(e['estimated_memory_bytes'], e['input_bytes'])

    def test_prepare_does_not_generate_fictitious_baselines(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = workflow.prepare_dataset(
                ROOT / 'experiments/01_performance_diagnosis/benchmark_inventory.csv',
                Path(tmp), ROOT / 'config/v6/v6_current_features.json', ROOT, categories=['single_operations'])
            self.assertEqual(result['inventory_rows'], 2602)
            cfg = json.loads((Path(tmp) / 'config.json').read_text())
            self.assertEqual(cfg['implementation'], 'rl_autoschedular_v6')
            self.assertEqual(cfg['dask_node_count'], 0)
            self.assertFalse(Path(cfg['json_file']).exists())
            self.assertEqual(len(list((Path(tmp) / 'benchmarks').glob('*.mlir'))), 2602)
            self.assertTrue(all(p.is_symlink() for p in (Path(tmp) / 'benchmarks').glob('*.mlir')))

    def test_scheduler_uses_disjoint_slots_and_memory_budget(self):
        active = set()
        memory = 0
        peak = 0
        lock = threading.Lock()
        def work(item, cpus):
            nonlocal memory, peak
            with lock:
                self.assertFalse(active.intersection(cpus))
                active.update(cpus)
                memory += item
                peak = max(peak, memory)
            time.sleep(.01)
            with lock:
                memory -= item
                active.difference_update(cpus)
            return item * 2
        result = workflow.parallel_map([6, 6, 2, 2], work, list(range(4)),
            threads=1, memory_bytes=10, estimate=lambda x: x)
        self.assertEqual(result, [12, 12, 4, 4])
        self.assertLessEqual(peak, 10)

    def test_oversize_workload_is_reported(self):
        result = workflow.parallel_map([11], lambda *_: self.fail('must not launch'),
            [0], memory_bytes=10, estimate=lambda x: x)
        self.assertEqual(result[0]['status'], 'resource_limit')

    def test_scheduler_reports_waiting_jobs_before_they_finish(self):
        reports = []
        result = workflow.parallel_map([1], lambda *_: time.sleep(.06) or 7,
            [min(os.sched_getaffinity(0))], progress=lambda *args: reports.append(args),
            heartbeat_seconds=.01)
        self.assertEqual(result, [7])
        self.assertTrue(any(done == 0 and active == 1 for done, _, active, _, _ in reports))
        self.assertEqual(reports[-1][:2], (1, 1))

    def test_comparison_uses_common_valid_coverage_and_keeps_failures(self):
        rows = [dict(benchmark='a', checkpoint='old', status='valid', speedup=2.),
                dict(benchmark='a', checkpoint='new', status='valid', speedup=4.),
                dict(benchmark='b', checkpoint='old', status='error', speedup=None),
                dict(benchmark='b', checkpoint='new', status='valid', speedup=8.)]
        summary = workflow.comparison_summary(rows)
        self.assertEqual(summary['common_valid_benchmarks'], ['a'])
        self.assertEqual(summary['checkpoints']['old']['failed'], 1)
        self.assertEqual(summary['checkpoints']['new']['common_geomean_speedup'], 4.)

    def test_training_rejects_comparison_baselines(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'base.json'
            p.write_text(json.dumps({'a': 10}))
            workflow.write_json(Path(str(p) + '.metadata.json'),
                                {'measurement_protocol': workflow.COMPARISON_PROTOCOL})
            with self.assertRaisesRegex(ValueError, 'protocol'):
                workflow.validate_training_baseline(p, {'entries': [{'id': 'a'}]})

    def test_agent_source_fingerprints_cover_the_standalone_clone(self):
        old = workflow.source_fingerprint('rl_autoschedular_v5')
        new = workflow.source_fingerprint('rl_autoschedular_v6')
        self.assertTrue(set(old).issubset(new))
        self.assertIn('actions/tiling.py', new)
        self.assertIn('execution.py', new)
        self.assertIn('utils/config.py', new)

    def test_evaluation_resource_report_keeps_large_rows_visible(self):
        entries = [dict(id='small', input_bytes=1), dict(id='large', input_bytes=2**40)]
        result = workflow.evaluation_resources(entries, 3, 120 * 1024**3)
        self.assertEqual(result['above_memory_budget'], ['large'])
        self.assertEqual(result['estimated_input_fixture_bytes'], 3 * (1 + 2**40))


class CloneContracts(unittest.TestCase):
    def test_v6_is_standalone_and_retains_the_compiler_execution_contract(self):
        import ast
        source = ROOT / 'rl_autoschedular/rl_autoschedular_v5'
        if not source.exists():
            source = ROOT / 'rl_autoschedular/archived/rl_autoschedular_v5'
        target = ROOT / 'rl_autoschedular/rl_autoschedular_v6'
        self.assertTrue(target.is_dir(), 'V6 source copy is missing')
        for name in ('transforms.py',
                     'trajectory.py', 'distributed.py', 'state.py'):
            self.assertEqual(source.joinpath(name).read_bytes(),
                target.joinpath(name).read_bytes().replace(b'rl_autoschedular_v6', b'rl_autoschedular_v5'),
                str(name))
        # Rollout logging differs intentionally; PPO/value update mathematics
        # remain identical to the reference agent.
        def updates(path):
            tree = ast.parse(path.read_text().replace('rl_autoschedular_v6', 'rl_autoschedular_v5'))
            return {node.name: ast.dump(node, include_attributes=False) for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name in ('ppo_update', 'value_update')}
        self.assertEqual(updates(source / 'ppo.py'), updates(target / 'ppo.py'))
        # Execution isolation intentionally differs. Keep the actual compiler
        # pipeline and the tensor-input/tensor-output/timing ABI unchanged.
        old_execution = ast.parse(source.joinpath('execution.py').read_text())
        new_execution = ast.parse(target.joinpath('execution.py').read_text())
        def pipeline(tree):
            return next(ast.literal_eval(node.value) for node in tree.body
                        if isinstance(node, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == '_EXEC_PASS_PIPELINE'
                                for t in node.targets))
        self.assertEqual(pipeline(old_execution), pipeline(new_execution))
        def abi_methods(tree):
            execution = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Execution')
            return {n.name: ast.dump(n, include_attributes=False) for n in execution.body
                    if isinstance(n, ast.FunctionDef)
                    and n.name in ('_convert_to_args', 'free_pointer')}
        self.assertEqual(abi_methods(old_execution), abi_methods(new_execution))
        for file in target.rglob('*.py'):
            for node in ast.walk(ast.parse(file.read_text())):
                if isinstance(node, ast.ImportFrom):
                    names = [node.module or '']
                elif isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                else:
                    continue
                self.assertFalse(any(name.startswith('rl_autoschedular_')
                                     and not name.startswith('rl_autoschedular_v6')
                                     for name in names), str(file))


class ScriptContracts(unittest.TestCase):
    def test_independent_v6_profiles_keep_current_features_and_use_fresh_outputs(self):
        for name in ('v6_single_operations.json', 'v6_current_features.json'):
            with self.subTest(profile=name):
                path = ROOT / 'config/v6' / name
                self.assertTrue(path.exists(), 'The current-feature-only profile is missing')
                config = json.loads(path.read_text())
                self.assertIn('current_operation_features', config['tags'])
                self.assertIn('independent_tiling', config['tags'])
                self.assertNotIn('autoregressive_tiling', config['tags'])
                self.assertNotIn('tile_decoder_hidden_size', config)
                self.assertNotIn('tile_token_embedding_size', config)
                self.assertEqual(config['results_dir'],
                                 'results/single_operations_v6_current_features/agent')

    def test_preparation_defaults_protect_existing_autoregressive_results(self):
        import subprocess
        import sys
        result = subprocess.run([sys.executable, 'scripts/data/prepare_benchmarks.py',
                                 '--inventory', str(ROOT / 'experiments/01_performance_diagnosis/benchmark_inventory.csv'),
                                 '--category', 'single_operations', '--template', 'config/v6/v6_current_features.json',
                                 '--output', 'results/single_operations_v6_current_features', '--dry-run'], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('results/single_operations_v6_current_features', result.stdout)

    def test_launchers_have_safe_dry_run_and_explicit_configuration(self):
        import subprocess
        train = ROOT / 'scripts/train/train.sh'
        self.assertIn('--dry-run', train.read_text())
        result = subprocess.run(['bash', str(train), 'config/v6/v6_single_operations.json', '--dry-run'],
                                capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('no training', result.stdout.lower())
        for name in ('run.sh', 'baseline/measure_baselines.py', 'eval/evaluate_benchmarks.py'):
            self.assertTrue((ROOT / 'scripts' / name).is_file())

    def test_preparation_cli_exists_and_dry_run_has_no_side_effects(self):
        import subprocess
        script = ROOT / 'scripts/data/prepare_benchmarks.py'
        self.assertTrue(script.exists(), 'Preparation entry point is missing')
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'not_created'
            r = subprocess.run([__import__('sys').executable, str(script), '--inventory', str(ROOT / 'experiments/01_performance_diagnosis/benchmark_inventory.csv'),
                '--template', str(ROOT / 'config/v6/v6_current_features.json'), '--category', 'single_operations', '--output', str(out), '--dry-run'],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertFalse(out.exists())
            self.assertIn('2602', r.stdout)

    def test_experiment_accepts_explicit_standalone_implementation(self):
        import sys
        sys.path.insert(0, str(ROOT / 'experiments/01_performance_diagnosis'))
        import execution_profiling as diagnosis
        self.assertTrue(callable(getattr(diagnosis, 'agent_module', None)),
                        'Diagnosis still hardcodes V5 imports')
        with self.assertRaises(ValueError):
            diagnosis.agent_module({'implementation': '../unsafe'}, 'model')

    def test_training_resource_dispatch_does_not_change_agent_source(self):
        try:
            adapter = importlib.import_module('scripts.train.benchmark_executor')
        except ModuleNotFoundError:
            adapter = None
        self.assertIsNotNone(adapter, 'Single-node execution resource adapter is missing')
        self.assertTrue(callable(adapter.install_dispatch))

    def test_checkpoint_comparison_does_not_hide_failed_trials(self):
        try:
            evaluation = importlib.import_module('scripts.eval.evaluate_benchmarks')
        except ModuleNotFoundError:
            evaluation = None
        self.assertIsNotNone(evaluation, 'Single-operation evaluator is missing')
        good = dict(status='valid', speedup=2., baseline_ns=10., candidate_ns=5.)
        result = evaluation.aggregate_trials([good, dict(status='incorrect', speedup=None)], 2)
        self.assertNotEqual(result['status'], 'valid')
        self.assertIsNone(result['speedup'])

    def test_diagnosis_restores_inputs_and_excludes_warmups(self):
        import sys
        from unittest.mock import patch
        import numpy as np
        sys.path.insert(0, str(ROOT / 'experiments/01_performance_diagnosis'))
        import execution_profiling as diagnosis
        from scripts.utils import benchmark_backends as backends
        resets = []
        class Runner:
            def __init__(self, *_):
                self.current = None
            def reset(self, arrays):
                self.input = arrays[0].copy()
                resets.append(float(self.input[0]))
            def call(self):
                self.input += 1
                self.current = [self.input.copy()]
                return self.current
            def snapshot(self):
                return self.current
            def release(self, _):
                self.current = None
            def artifacts(self):
                return {}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            np.savez(p / 'inputs.npz', case_0_a0=np.ones(1))
            config = dict(run=tmp, inputs=[dict(name='a0')], correctness_cases=1,
                          warmup=2, repeats=3, perf=False, profile_repeats=0,
                          profile_seconds=0, threads=1)
            progress = diagnosis.Progress(p)
            with patch.object(backends, 'FrameworkRunner', Runner):
                diagnosis.measure(config, 'torch_eager', p, progress)
            self.assertEqual(resets, [1.] * 7)  # first + correctness + 2 warmups + 3 samples
            self.assertEqual(len(progress.result['latency']['samples_ns']), 3)


if __name__ == '__main__':
    unittest.main()
