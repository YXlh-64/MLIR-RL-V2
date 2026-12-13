"""Focused checks for the experiment's oracle semantics and paired ratios."""
import importlib.util
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('matmul_oracles', Path(__file__).with_name('oracle_benchmarks.py'))
oracle = importlib.util.module_from_spec(spec)
if Path(spec.origin).exists():
    spec.loader.exec_module(oracle)


def source(dtype='f32', extra=''):
    return f'''module {{
      func.func private @nanoTime() -> i64 attributes {{llvm.emit_c_interface}}
      func.func @main(%a: tensor<2x3x{dtype}>, %b: tensor<3x4x{dtype}>,
                      %c: tensor<2x4x{dtype}>) -> (tensor<2x4x{dtype}>, i64) {{
        %t = call @nanoTime() : () -> i64
        %r = linalg.matmul ins(%a, %b : tensor<2x3x{dtype}>, tensor<3x4x{dtype}>)
             outs(%c : tensor<2x4x{dtype}>) -> tensor<2x4x{dtype}>
        {extra}
        %u = call @nanoTime() : () -> i64
        %delta = arith.subi %u, %t : i64
        return %r, %delta : tensor<2x4x{dtype}>, i64
      }}
    }}'''


class SemanticsTests(unittest.TestCase):
    def test_dimensions_precision_and_nonzero_accumulator(self):
        for dtype, expected in [('f32', 'float32'), ('f64', 'float64')]:
            value = oracle.matmul_spec(source(dtype))
            self.assertEqual((value['M'], value['N'], value['K']), (2, 4, 3))
            self.assertEqual(value['dtype'], expected)
            self.assertEqual(value['beta'], 1)
            self.assertEqual(value['layout'], 'row_major')
            self.assertEqual(value['strides_elements'], [[3, 1], [4, 1], [4, 1]])

    def test_rejects_computation_beyond_standalone_matmul(self):
        with self.assertRaises(ValueError):
            oracle.matmul_spec(source(extra='%x = arith.addf %r, %c : tensor<2x4xf32>'))

    def test_rejects_integer_precision(self):
        with self.assertRaises(ValueError):
            oracle.matmul_spec(source('i32'))


class RatiosTests(unittest.TestCase):
    def trial(self, baseline, rl, blis, openblas):
        return dict(status='valid', baseline_ns=baseline,
                    latencies_ns=dict(mlir_rl=rl, blis=blis, openblas=openblas))

    def test_each_method_uses_same_paired_baseline(self):
        result = oracle.aggregate([self.trial(100, 20, 10, 25), self.trial(300, 30, 20, 50),
                                   self.trial(200, 25, 40, 20)], 3)
        self.assertEqual(result['rl_speedup'], 8)
        self.assertEqual(result['blis_speedup'], 10)
        self.assertEqual(result['openblas_speedup'], 6)

    def test_direct_comparison_uses_paired_trials_instead_of_quotient_of_medians(self):
        result = oracle.aggregate([self.trial(100, 20, 10, 25), self.trial(300, 30, 20, 50),
                                   self.trial(200, 25, 40, 20)], 3)
        self.assertEqual(result['blis_over_rl_speedup'], 1.5)
        self.assertNotEqual(result['blis_over_rl_speedup'], result['blis_speedup'] / result['rl_speedup'])

    def test_failed_or_missing_trial_never_becomes_a_speedup(self):
        for trials in ([self.trial(100, 20, 10, 25)],
                       [self.trial(100, 20, 10, 25), dict(status='incorrect')]):
            result = oracle.aggregate(trials, 2)
            self.assertEqual(result['status'], 'failed_trials')
            self.assertTrue(all(result[f'{m}_speedup'] is None for m in ('rl', 'blis', 'openblas')))

    def test_nonpositive_and_nonfinite_timings_are_invalid(self):
        for value in (0, float('nan'), float('inf'), -1):
            result = oracle.aggregate([self.trial(100, 20, value, 25)], 1)
            self.assertEqual(result['status'], 'failed_trials')

    def test_selected_methods_do_not_require_openblas_timings(self):
        trial = dict(status='valid', baseline_ns=120,
                     latencies_ns=dict(mlir_rl=30, blis=10))
        result = oracle.aggregate([trial], 1, methods=('mlir_rl', 'blis'))
        self.assertEqual(result['status'], 'valid')
        self.assertEqual(result['rl_speedup'], 4)
        self.assertEqual(result['blis_speedup'], 12)
        self.assertNotIn('openblas_speedup', result)

    def test_selected_method_failure_is_still_invalid(self):
        result = oracle.aggregate([dict(status='valid', baseline_ns=120,
            latencies_ns=dict(mlir_rl=30))], 1, methods=('mlir_rl', 'blis'))
        self.assertEqual(result['status'], 'failed_trials')
        self.assertIsNone(result['blis_speedup'])

    def test_summary_compares_blis_and_rl_on_common_valid_cases(self):
        rows = [dict(benchmark='a', status='valid', rl_speedup=4, blis_speedup=12,
                     blis_over_rl_speedup=3, rl_over_blis_speedup=1/3),
                dict(benchmark='b', status='valid', rl_speedup=16, blis_speedup=8,
                     blis_over_rl_speedup=.5, rl_over_blis_speedup=2),
                dict(benchmark='failed', status='failed_trials', rl_speedup=None, blis_speedup=None)]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            oracle.write_results(output, rows, 3, methods=('mlir_rl', 'blis'))
            summary = json.loads((output / 'summary.json').read_text())
            self.assertEqual(summary['common_valid_benchmarks'], 2)
            self.assertFalse(summary['complete'])
            self.assertAlmostEqual(summary['geometric_speedups']['rl'], 8)
            self.assertAlmostEqual(summary['geometric_speedups']['blis'], (12 * 8) ** .5)
            self.assertAlmostEqual(summary['geometric_blis_over_rl_speedup'], (3 * .5) ** .5)
            self.assertAlmostEqual(summary['geometric_rl_over_blis_speedup'], 1 / (3 * .5) ** .5)
            self.assertNotIn('openblas', summary['geometric_speedups'])
            text = (output / 'geometric_speedups.md').read_text()
            self.assertIn('2/3', text)
            self.assertIn('BLIS over MLIR RL', text)
            self.assertNotIn('openblas', (output / 'oracle_speedups.csv').read_text().lower())


class ResourceTests(unittest.TestCase):
    def test_slot_uses_requested_number_of_allocated_physical_cores(self):
        with patch.object(oracle, 'allocated_cpus', return_value=list(range(0, 48, 2))):
            self.assertEqual(oracle.measurement_slot(12), list(range(0, 24, 2)))

    def test_slot_rejects_insufficient_cores(self):
        with patch.object(oracle, 'allocated_cpus', return_value=[1, 3]):
            with self.assertRaisesRegex(ValueError, 'physical cores'):
                oracle.measurement_slot(12)


class PreflightTests(unittest.TestCase):
    def saved_campaign(self, root, *, schedule_only=True, threads=12):
        evaluation = root / 'evaluation'
        fixture = evaluation / 'fixtures/case'
        schedule = evaluation / 'checkpoints/policy/case/schedule'
        fixture.mkdir(parents=True)
        schedule.mkdir(parents=True)
        code = source()
        original = root / 'case.mlir'
        original.write_text(code)
        (fixture / 'prepared.mlir').write_text(code)
        (fixture / 'inputs.npz').write_bytes(b'fixture placeholder; hashes only in preflight')
        (schedule / 'scheduled.mlir').write_text(code)
        oracle.write_json(schedule / 'result.json', dict(status='scheduled', schedule_status='applied'))
        checkpoint = root / 'model.pt'
        checkpoint.write_bytes(b'checkpoint placeholder; hashes only in preflight')
        semantics = oracle.matmul_spec(code)
        entry = dict(id='case', source=str(original), sha256=oracle.digest(original),
                     split='eval', M=2, N=4, K=3)
        manifest = root / 'manifest.json'
        oracle.write_json(manifest, dict(entries=[entry]))
        protocol = dict(threads=threads, seed=42, warmup=2, repeats=3,
                        correctness_cases=3, rtol=1e-4, atol=1e-5)
        config = dict(protocol, source_sha256=entry['sha256'], inputs=semantics['inputs'],
                      inputs_sha256=oracle.digest(fixture / 'inputs.npz'),
                      prepared_sha256=oracle.digest(fixture / 'prepared.mlir'))
        oracle.write_json(fixture / 'manifest.json', config)
        campaign = dict(protocol, workers=1, mode='schedule_only' if schedule_only else 'paired_evaluation',
                        timing_basis=None if schedule_only else 'host_latency_ns',
                        manifest_sha256=oracle.digest(manifest),
                        checkpoints=[dict(label='policy', checkpoint=str(checkpoint), sha256=oracle.digest(checkpoint))])
        oracle.write_json(evaluation / 'campaign.json', campaign)
        record = dict(benchmark='case', status='scheduled' if schedule_only else 'valid',
                      fixture_sha256=config['inputs_sha256'])
        if not schedule_only:
            record['speedup'] = 2
        oracle.write_json(evaluation / 'evaluations.json', [record])
        return evaluation, manifest

    def modern_campaign(self, root):
        from scripts.eval.evaluate_benchmarks import record_artifacts
        evaluation, manifest = self.saved_campaign(root)
        campaign = json.loads((evaluation / 'campaign.json').read_text())
        policy = campaign['checkpoints'][0]
        config = root / 'config.json'
        oracle.write_json(config, dict(implementation='rl_autoschedular_v6'))
        policy.update(config=str(config), config_sha256=oracle.digest(config),
                      implementation='rl_autoschedular_v6', executor_implementation='rl_autoschedular_v6')
        campaign.update(schema_version=2, executor_implementation='auto')
        oracle.write_json(evaluation / 'campaign.json', campaign)
        fixture = evaluation / 'fixtures' / ('rl_autoschedular_v6_' + policy['config_sha256'][:16]) / 'case'
        fixture.parent.mkdir()
        (evaluation / 'fixtures/case').rename(fixture)
        campaign_id = hashlib.sha256(json.dumps(campaign, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        schedule_result = evaluation / 'checkpoints/policy/case/schedule/result.json'
        record_artifacts(schedule_result, campaign_id, {}, dependencies=list(fixture.iterdir()))
        return evaluation, manifest, fixture

    def test_current_campaign_uses_namespaced_fixture_and_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluation, manifest, fixture = self.modern_campaign(Path(directory))
            _, cases = oracle.preflight(evaluation, manifest)
            self.assertEqual(cases[0]['baseline'], str(fixture / 'prepared.mlir'))

    def test_current_campaign_rejects_modified_frozen_schedule(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluation, manifest, _ = self.modern_campaign(Path(directory))
            (evaluation / 'checkpoints/policy/case/schedule/scheduled.mlir').write_text(source() + '\n')
            with self.assertRaisesRegex(ValueError, 'Saved artifact changed'):
                oracle.preflight(evaluation, manifest)

    def test_schedule_only_accepts_applied_schedule_without_prior_speedup(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluation, manifest = self.saved_campaign(Path(directory))
            campaign, cases = oracle.preflight(evaluation, manifest)
            self.assertEqual(campaign['threads'], 12)
            self.assertEqual(cases[0]['prior_rl_status'], 'scheduled')
            self.assertIsNone(cases[0]['prior_rl_speedup'])

    def test_existing_checked_single_thread_campaign_remains_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluation, manifest = self.saved_campaign(Path(directory), schedule_only=False, threads=1)
            _, cases = oracle.preflight(evaluation, manifest)
            self.assertEqual(cases[0]['prior_rl_speedup'], 2)

    def test_schedule_only_does_not_accept_partial_schedule(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluation, manifest = self.saved_campaign(Path(directory))
            oracle.write_json(evaluation / 'checkpoints/policy/case/schedule/result.json',
                              dict(status='scheduled', schedule_status='partial'))
            with self.assertRaisesRegex(ValueError, 'not fully applied'):
                oracle.preflight(evaluation, manifest)

    def test_scheduled_record_is_not_prior_numerical_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluation, manifest = self.saved_campaign(Path(directory), schedule_only=False)
            records = json.loads((evaluation / 'evaluations.json').read_text())
            records[0]['status'] = 'scheduled'
            oracle.write_json(evaluation / 'evaluations.json', records)
            with self.assertRaisesRegex(ValueError, 'held-out evaluation'):
                oracle.preflight(evaluation, manifest)


class CampaignTests(unittest.TestCase):
    def test_two_method_campaign_uses_twelve_cores_and_still_rejects_reference_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            evaluation, manifest, _ = PreflightTests().modern_campaign(root)
            campaign = json.loads((evaluation / 'campaign.json').read_text())
            campaign.update(cpu_model='test CPU', compiler={}, measurement_protocol='test protocol', trials=1,
                            executor_sources=dict(rl_autoschedular_v6={'execution.py': 'test digest'}))
            oracle.write_json(evaluation / 'campaign.json', campaign)
            campaign_id = hashlib.sha256(json.dumps(campaign, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            proof = evaluation / 'checkpoints/policy/case/schedule/result.provenance.json'
            saved_proof = json.loads(proof.read_text())
            saved_proof['campaign_sha256'] = campaign_id
            oracle.write_json(proof, saved_proof)
            payload = json.loads(manifest.read_text())
            payload['entries'][0].update(benchmark='case.mlir', dataset='test')
            oracle.write_json(manifest, payload)
            campaign['manifest_sha256'] = oracle.digest(manifest)
            oracle.write_json(evaluation / 'campaign.json', campaign)
            campaign_id = hashlib.sha256(json.dumps(campaign, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            saved_proof['campaign_sha256'] = campaign_id
            oracle.write_json(proof, saved_proof)
            output = root / 'oracle'
            argv = ['oracle_benchmarks.py', '--evaluation', str(evaluation), '--manifest', str(manifest),
                    '--output', str(output), '--methods', 'mlir_rl', 'blis', '--timeout', '1800',
                    '--blis', str(root / 'model.pt'), '--openblas', str(root / 'absent_openblas.so')]
            launched = []

            def launch(task, python, timeout, threads):
                launched.append((task, timeout, threads))
                return dict(status='measured', latency=dict(median_ns=100 if task['method'] == 'mlir_baseline' else 10),
                            independent_reference=dict(passed=False))

            with patch.object(sys, 'argv', argv), patch.object(oracle, 'cpu_model', return_value='test CPU'), \
                    patch.object(oracle, 'compiler_fingerprint', return_value={}), \
                    patch.object(oracle, 'source_fingerprint', return_value={'execution.py': 'test digest'}) as fingerprint, \
                    patch.object(oracle, 'allocated_cpus', return_value=list(range(0, 24, 2))), \
                    patch.object(oracle.runtime, 'load_environment'), \
                    patch.object(oracle.runtime, 'launch', side_effect=launch), \
                    patch.object(oracle.runtime, 'compare', return_value=dict(passed=True)) as compare:
                self.assertEqual(oracle.main(), 1)
            self.assertEqual({call[0]['method'] for call in launched}, {'mlir_baseline', 'mlir_rl', 'blis'})
            self.assertTrue(all(task['cpus'] == list(range(0, 24, 2)) and task['config']['threads'] == 12
                                and threads == 12 and timeout == 1800 for task, timeout, threads in launched))
            fingerprint.assert_called_once_with('rl_autoschedular_v6')
            self.assertEqual(compare.call_count, 2)
            summary = json.loads((output / 'summary.json').read_text())
            self.assertEqual(summary['common_valid_benchmarks'], 0)
            self.assertIsNone(summary['geometric_speedups']['rl'])
            self.assertNotIn('openblas', json.loads((output / 'campaign.json').read_text())['libraries'])


class LibraryTests(unittest.TestCase):
    def test_shared_timing_harness_checks_reference_and_resets_accumulator(self):
        import numpy as np
        path = Path(sys.prefix) / 'lib/libopenblas.so.0'
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            semantics = oracle.matmul_spec(source())
            arrays = [np.full(shape, .25, dtype='float32') for shape in ((2,3),(3,4),(2,4))]
            np.savez(run / 'inputs.npz', **{f'case_0_a{i}':a for i,a in enumerate(arrays)})
            config = dict(run=str(run), matmul=semantics, libraries=dict(openblas=str(path)),
                          inputs=semantics['inputs'], correctness_cases=1, threads=1,
                          warmup=2, repeats=3, perf=False, profile_seconds=0, profile_repeats=0,
                          rtol=1e-4, atol=1e-5)
            progress = oracle.runtime.Progress(run)
            oracle.measure(config, 'openblas', run, progress)
            self.assertEqual(progress.result['status'], 'measured')
            self.assertTrue(progress.result['independent_reference']['passed'])
            self.assertEqual(progress.result['call_counts']['measured'], 3)
            with np.load(run / 'outputs.npz') as outputs:
                np.testing.assert_allclose(outputs['case_0_out_0'], arrays[0] @ arrays[1] + arrays[2])

    def test_real_gemm_precision_accumulation_and_reset(self):
        import numpy as np
        for method, path in [('openblas', Path(sys.prefix) / 'lib/libopenblas.so.0'),
                             ('blis', Path(__file__).parent / 'deps/blis/lib/libblis.so')]:
            if not path.exists():
                self.skipTest(f'{method} is not installed; run build_oracles.sh')
            for dtype in ('f32', 'f64'):
                semantics = oracle.matmul_spec(source(dtype))
                rng = np.random.default_rng(5)
                arrays = [rng.normal(size=shape).astype(semantics['dtype']) for shape in ((2,3),(3,4),(2,4))]
                originals = [a.copy() for a in arrays]
                expected = arrays[0] @ arrays[1] + arrays[2]
                with tempfile.TemporaryDirectory() as directory:
                    config = dict(matmul=semantics, threads=1, libraries={method:str(path)},
                                  blis_metadata=str(Path(__file__).parent / 'deps/blis/lib/blis_metadata.so'))
                    runner = oracle.LibraryRunner(config, method, directory, None)
                    for _ in range(2):
                        runner.reset(arrays)
                        runner.call()
                        np.testing.assert_allclose(runner.snapshot()[0], expected, rtol=1e-5, atol=1e-6)
                        self.assertEqual(runner.snapshot()[0].dtype, arrays[0].dtype)
                    for before, after in zip(originals, arrays):
                        np.testing.assert_array_equal(before, after)


if __name__ == '__main__':
    unittest.main()
