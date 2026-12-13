"""Checks for schedule interpretation and evidence boundaries."""
import importlib.util
import csv
from pathlib import Path
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('comparison', HERE / 'compare_schedules.py')
comparison = importlib.util.module_from_spec(spec)
if spec.loader and spec.origin and Path(spec.origin).exists():
    spec.loader.exec_module(comparison)


class ScheduleComparisonTests(unittest.TestCase):
    def test_tiles_follow_the_current_interchanged_axes(self):
        self.assertTrue(hasattr(comparison, 'decode_actions'), 'schedule decoder is missing')
        actions = [dict(actual='I(0,2,1)', parameters=[0, 2, 1], status='applied'),
                   dict(actual='T(0,4,8)', parameters=[0, 4, 8], status='applied'),
                   dict(actual='V(True)', parameters=None, status='applied',
                        extras=dict(vectorized=True))]
        decoded = comparison.decode_actions(actions, (1, 1000, 768))
        self.assertEqual(decoded['order'], ['M', 'K', 'N'])
        self.assertEqual(decoded['tiles'], [dict(M=0, N=8, K=4)])
        self.assertEqual(decoded['vector_shape'], dict(M=1, N=8, K=4))
        self.assertEqual(decoded['hierarchy'], 'K/4 > N/8 > V[M=1,N=8,K=4]')

    def test_two_tile_levels_and_later_interchange_keep_their_own_axes(self):
        self.assertTrue(hasattr(comparison, 'decode_actions'), 'schedule decoder is missing')
        actions = [dict(actual='T(64,16,64)', parameters=[64, 16, 64], status='applied'),
                   dict(actual='I(0,2,1)', parameters=[0, 2, 1], status='applied'),
                   dict(actual='T(4,4,8)', parameters=[4, 4, 8], status='applied')]
        decoded = comparison.decode_actions(actions, (128, 32, 128))
        self.assertEqual(decoded['tiles'], [dict(M=64, N=16, K=64), dict(M=4, N=8, K=4)])
        self.assertTrue(decoded['hierarchy'].startswith('M/64 > N/16 > K/64 > M/4 > K/4 > N/8'))

    def test_failed_action_is_not_a_successful_schedule(self):
        self.assertTrue(hasattr(comparison, 'decode_actions'), 'schedule decoder is missing')
        with self.assertRaises(ValueError):
            comparison.decode_actions([dict(actual='V(False)', status='failed', parameters=None)], (4, 4, 4))

    def test_blis_configuration_does_not_establish_an_execution_path(self):
        self.assertTrue(hasattr(comparison, 'blis_schedule'), 'BLIS decoder is missing')
        with self.assertRaises(ValueError):
            comparison.blis_schedule(dict(M=128, N=32, K=128), dict(events=[], context=dict(MR=6, NR=16)))

    def test_var1n_cache_parameters_are_mapped_to_the_axes_it_actually_blocks(self):
        trace = dict(context=dict(sup=dict(MC=144, NC=8160, KC=512, MR=6, NR=16)), events=[
            dict(symbol='bli_gemmsup_ref_var1n', kind='sup_driver', pack_a=0, pack_b=0),
            dict(symbol='bli_packm_sup', kind='pack_sup', pack=0, buffer_type=262144, m=16, k=512, panel=6),
            dict(symbol='bli_packm_sup', kind='pack_sup', pack=0, buffer_type=0, m=144, k=512, panel=16),
            dict(symbol='bli_sgemmsup_rv_haswell_asm_6x16n', kind='sup_kernel', m=6,n=144,k=512)])
        result = comparison.blis_schedule(dict(M=16,N=1024,K=1024), trace)
        self.assertEqual(result['cache_caps'], dict(M=8160,N=144,K=512))
        self.assertEqual(result['panels'], dict(M=[16],N=[144],K=[512]))
        self.assertTrue(result['hierarchy'].startswith('M/8160 > K/512 > N/144 > M/6 > N/16'))
        self.assertFalse(result['packing'])

    def test_var2m_uses_observed_panels_instead_of_native_context_defaults(self):
        trace = dict(context=dict(sup=dict(MC=144, NC=8160, KC=512, MR=6, NR=16)), events=[
            dict(symbol='bli_gemmsup_ref_var2m', kind='sup_driver', pack_a=0, pack_b=0),
            dict(symbol='bli_packm_sup', kind='pack_sup', pack=0, buffer_type=262144, m=32, k=128, panel=16),
            dict(symbol='bli_packm_sup', kind='pack_sup', pack=0, buffer_type=0, m=128, k=128, panel=6),
            dict(symbol='bli_sgemmsup_rv_haswell_asm_6x16m', kind='sup_kernel', m=128,n=16,k=128)])
        result = comparison.blis_schedule(dict(M=128,N=32,K=128), trace)
        self.assertEqual(result['panels'], dict(M=[128],N=[32],K=[128]))
        self.assertEqual(result['register_tile'], dict(M=6,N=16))

    def test_saved_campaign_contains_every_schedule_and_retains_failed_case(self):
        self.assertTrue(hasattr(comparison, 'collect'), 'campaign collector is missing')
        output = HERE / 'results/schedule_comparison/model_1000'
        if not (output / 'blis_trace.json').exists():
            self.skipTest('Full trace has not been captured')
        rows, _, _ = comparison.collect(Path('experiments/02_matmul_study/results/oracles/model_1000'), output / 'blis_trace.json')
        self.assertEqual(len(rows), 20)
        self.assertEqual(sum(r['included'] for r in rows), 19)
        failed = next(r for r in rows if r['benchmark'] == 'vgg16_matmul_0.mlir')
        self.assertIsNone(failed['rl_speedup'])
        self.assertEqual(failed['rl_sequence'], 'I(0,2,1) → T(0,4,8) → V(True)')
        gpt = next(r for r in rows if r['benchmark'] == 'gpt2_matmul_1.mlir')
        self.assertEqual(gpt['blis_variant'], 'var1n')
        self.assertEqual(gpt['outcome'], 'RL faster')

    def test_generated_deliverables_include_all_cases_and_only_png_figures(self):
        self.assertTrue(hasattr(comparison, 'generate'), 'report generator is missing')
        output = HERE / 'results/schedule_comparison/model_1000'
        if not (output / 'blis_trace.json').exists():
            self.skipTest('Full trace has not been captured')
        rows, metadata, _ = comparison.collect(HERE / 'results/oracles/model_1000', output/'blis_trace.json')
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            comparison.generate(folder,rows,metadata)
            with (folder/'schedules.csv').open() as stream:
                saved = list(csv.DictReader(stream))
            self.assertEqual(len(saved),20)
            failed = next(r for r in saved if r['status'] != 'valid')
            self.assertEqual(failed['rl_speedup'], '')
            self.assertEqual(failed['blis_speedup'], '')
            self.assertEqual((folder/'COMPARISONS.md').read_text().count('## '),20)
            self.assertEqual(sorted(p.suffix for p in (folder/'figures').iterdir()),['.png']*3)
            self.assertIn('Geometric means',(folder/'REPORT.md').read_text())

    def test_scalar_fma_or_register_moves_do_not_establish_packed_vector_width(self):
        self.assertTrue(hasattr(comparison, 'assembly_summary'), 'assembly inspection is missing')
        result = comparison.assembly_summary('0: vmovups %zmm0, (%rax)\n1: vfmadd213ss %xmm1, %xmm2, %xmm0\n2: vfmadd231ps %ymm1, %ymm2, %ymm0')
        self.assertEqual(result['packed_fma_widths'], [256])

    @unittest.skipUnless(Path('/usr/libexec/gdb').is_file(), 'HPC GDB unavailable')
    def test_live_trace_reads_saved_gat_dimensions_and_packing_flags(self):
        self.assertTrue(hasattr(comparison, 'run_traces'), 'BLIS tracer is missing')
        folder = HERE / 'results/oracles/model_1000'
        if not (folder / 'campaign.json').exists():
            self.skipTest('Saved oracle campaign unavailable')
        rows, campaign, _ = comparison.load_results(folder)
        rows = [r for r in rows if r['benchmark'] in ('gat_matmul_2.mlir', 'vit_b_16_matmul_1.mlir')]
        for row in rows:
            identity = f"{Path(row['benchmark']).stem}__{row['dataset']}"
            row['baseline_outputs'] = str(folder / 'benchmarks' / identity / 'trial_1/mlir_baseline/outputs.npz')
        with tempfile.TemporaryDirectory() as temp:
            result = comparison.run_traces(rows, campaign, Path(temp)/'trace.json', Path('/usr/libexec/gdb'))
        case = result['cases']['gat_matmul_2__ops_and_blocks']
        self.assertTrue(case['correctness']['passed'])
        kernel = next(e for e in case['events'] if e['symbol'] == 'bli_sgemmsup_rv_haswell_asm_6x16m')
        self.assertEqual((kernel['m'], kernel['n'], kernel['k']), (128, 16, 128))
        self.assertEqual((kernel['rs_c'], kernel['cs_c']), (32, 1))
        self.assertTrue(all(e['pack'] == 0 for e in case['events'] if e['kind'] == 'pack_sup'))
        vector = result['cases']['vit_b_16_matmul_1__ops_and_blocks']
        self.assertEqual([e['fused_k'] for e in vector['events'] if e['kind'] == 'axpyf'], [5, 3])
        tail = next(e for e in vector['events'] if e['kind'] == 'axpyv')
        self.assertEqual(tail['m'],1000)


if __name__ == '__main__':
    unittest.main()
