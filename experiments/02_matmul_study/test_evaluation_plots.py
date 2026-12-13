"""Check the evaluation-only latency and paired checkpoint/oracle gap plots."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

path = Path(__file__).with_name('plot_evaluation.py')
spec = importlib.util.spec_from_file_location('matmul_evaluation_plots', path)
plots = importlib.util.module_from_spec(spec)
if path.exists():
    spec.loader.exec_module(plots)


def saved_campaign(folder, *, failure=False, openblas=False):
    methods = ['mlir_rl', 'blis', *(['openblas'] if openblas else [])]
    campaign = dict(methods=methods, timing_basis='host_latency_ns', threads=12, workers=1,
                    trials=3, warmup=5, repeats=10, cases=[dict(id='case', inputs_sha256='fixture',
                    source_sha256='source', scheduled_sha256='scheduled')])
    (folder / 'campaign.json').write_text(json.dumps(campaign))
    trials = []
    for baseline, checkpoint, blis in [(100, 20, 10), (300, 30, 20), (200, 25, 40)]:
        trial = dict(status='valid', baseline_ns=baseline,
                     latencies_ns=dict(mlir_rl=checkpoint, blis=blis, **({'openblas': 50} if openblas else {})),
                     output_checks={m:dict(passed=True) for m in methods},
                     independent_reference={m:dict(passed=True) for m in methods if m != 'mlir_rl'},
                     worker_status={m:'measured' for m in ['mlir_baseline', *methods]})
        trials.append(trial)
    if failure:
        trials[0]['independent_reference']['blis']['passed'] = False
    record = dict(benchmark='case.mlir', dataset='test', M=2, N=4, K=3, dtype='float32',
                  fixture_sha256='fixture', layout='row_major', status='valid', trials=trials)
    output = folder / 'benchmarks/case/evaluation.json'
    output.parent.mkdir(parents=True)
    output.write_text(json.dumps(record))
    return campaign


class EvaluationPlotsTests(unittest.TestCase):
    def test_schedule_tool_compatibility_retains_legacy_measurements(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            saved_campaign(folder)
            rows, campaign, raw_digest = plots.load_schedule_results(folder)
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]['included'])
        self.assertEqual(rows[0]['rl_speedup'], 8)
        self.assertEqual(rows[0]['blis_speedup'], 10)
        self.assertEqual(rows[0]['source_sha256'], 'source')
        self.assertEqual(rows[0]['scheduled_sha256'], 'scheduled')
        self.assertEqual(len(raw_digest), 64)
        self.assertAlmostEqual(plots.geomean([2, 8]), 4)

    def test_gap_uses_median_of_paired_oracle_over_checkpoint_latencies(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            saved_campaign(folder)
            rows, campaign = plots.load_results(folder)
        self.assertEqual(campaign['threads'], 12)
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]['oracle_over_checkpoint'], 2 / 3)
        self.assertNotEqual(rows[0]['oracle_over_checkpoint'], rows[0]['oracle_ns'] / rows[0]['checkpoint_ns'])
        self.assertEqual(rows[0]['ratio_min'], .5)
        self.assertEqual(rows[0]['ratio_max'], 1.6)
        self.assertEqual(rows[0]['valid_trials'], 3)

    def test_reference_failure_cannot_enter_plots_as_valid(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            saved_campaign(folder, failure=True)
            with self.assertRaisesRegex(ValueError, 'correctness'):
                plots.load_results(folder)

    def test_supports_an_additional_recorded_oracle(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            saved_campaign(folder, openblas=True)
            rows, _ = plots.load_results(folder)
        self.assertEqual({row['oracle'] for row in rows}, {'blis', 'openblas'})

    def test_two_figures_use_one_axes_and_include_all_twenty_benchmarks(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            campaign = saved_campaign(folder)
            original, _ = plots.load_results(folder)
        rows = [dict(original[0], id=f'case_{i}', benchmark=f'case_{i}.mlir') for i in range(20)]
        figures = list(plots.make_figures(rows, campaign))
        self.assertEqual([name for name, _ in figures],
                         ['checkpoint_vs_oracle_latency.png', 'checkpoint_vs_oracle_gap.png'])
        for _, figure in figures:
            self.assertEqual(len(figure.axes), 1)
        self.assertEqual(len(figures[0][1].axes[0].patches), 40)
        self.assertEqual(len(figures[1][1].axes[0].patches), 21)
        self.assertEqual(figures[0][1].axes[0].get_xscale(), 'log')
        self.assertIn('Geometric mean', [label.get_text() for label in figures[1][1].axes[0].get_yticklabels()])
        import matplotlib.pyplot as plt
        for _, figure in figures:
            plt.close(figure)

    def test_latency_series_labels_and_values_make_faster_direction_explicit(self):
        rows = [dict(id='gin_matmul_3', benchmark='gin_matmul_3.mlir', status='valid',
                     oracle='blis', checkpoint_ns=41605.5, oracle_ns=35924393,
                     oracle_over_checkpoint=873.6476896887159)]
        figures = list(plots.make_figures(rows, dict(threads=12)))
        import matplotlib.pyplot as plt
        try:
            axes = figures[0][1].axes[0]
            self.assertEqual([container.get_label() for container in axes.containers],
                             ['MLIR RL checkpoint', 'BLIS'])
            self.assertAlmostEqual(axes.containers[0][0].get_width(), .0416055)
            self.assertAlmostEqual(axes.containers[1][0].get_width(), 35.924393)
            self.assertIn('shorter is faster', axes.get_title().lower())
            self.assertEqual({text.get_text() for text in axes.texts},
                             {'0.04161 ms', '35.92 ms'})
        finally:
            for _, figure in figures:
                plt.close(figure)


if __name__ == '__main__':
    unittest.main()
