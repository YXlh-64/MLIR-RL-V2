"""One-axis grouped plots and complete, comparable speedup summaries."""
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'experiments/01_performance_diagnosis/plot_speedups.py'
SPEC = importlib.util.spec_from_file_location('diagnosis_plots', SCRIPT)
plots = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plots)


class DiagnosisPlotsTests(unittest.TestCase):
    def test_all_groups_share_one_logarithmic_axis_and_keep_actual_speedups(self):
        self.assertTrue(hasattr(plots, 'plot_grouped'), 'One-axis grouped plotting is missing')
        small = dict(zip((m for m, _, _ in plots.METHODS), [1, 2, 0.5, 3, 0.2]))
        large = {m: value * 200 for m, value in small.items()}
        large['mlir_baseline'] = 1
        figure = plots.plot_grouped([('small', small), ('large', large)],
                                   title='Test', threads=8, trials=3)
        self.addCleanup(plots.plt.close, figure)
        self.assertEqual(len(figure.axes), 1)
        axis = figure.axes[0]
        self.assertEqual(axis.get_xscale(), 'log')
        self.assertLess(axis.get_xlim()[0], 0.2)
        self.assertGreater(axis.get_xlim()[1], 600)
        self.assertEqual([label.get_text() for label in axis.get_yticklabels()], ['small', 'large'])
        self.assertEqual([bar.get_x() for bar in axis.patches], [1] * 10)
        for bar, expected in zip(axis.patches, list(small.values()) + list(large.values())):
            self.assertAlmostEqual(bar.get_x() + bar.get_width(), expected)
        self.assertIn('logarithmic', ' '.join(t.get_text() for t in figure.texts).lower())

    def test_unavailable_results_have_no_bar_and_small_values_keep_numeric_labels(self):
        self.assertTrue(hasattr(plots, 'plot_grouped'), 'One-axis grouped plotting is missing')
        values = dict(zip((m for m, _, _ in plots.METHODS), [1, None, 0.001, None, 0.5]))
        figure = plots.plot_grouped([('case', values)], title='Test', threads=8, trials=3)
        self.addCleanup(plots.plt.close, figure)
        axis = figure.axes[0]
        self.assertEqual(len(axis.patches), 3)
        for bar, expected in zip(axis.patches, [1, 0.001, 0.5]):
            self.assertAlmostEqual(bar.get_x() + bar.get_width(), expected)
        labels = [t.get_text() for t in axis.texts]
        self.assertEqual(labels.count('N/A'), 2)
        self.assertIn('0.001×', labels)

    def test_geometric_means_use_the_common_valid_benchmarks(self):
        self.assertTrue(hasattr(plots, 'geometric_means'), 'Common-set summary is missing')
        keys = [('dataset', name) for name in ('a', 'b', 'c', 'failed')]
        values = {(key, method): speedup for key, speedup in zip(keys, [2, 8, 32, 10000])
                  for method, _, _ in plots.METHODS}
        values[keys[-1], 'tensorflow_xla'] = None
        summary = plots.geometric_means(values, keys)
        self.assertEqual(summary['selected'], 4)
        self.assertEqual(summary['common_valid'], 3)
        for mean in summary['means'].values():
            self.assertTrue(math.isclose(mean, 8))

    def test_multiline_footer_does_not_overlap_axis_tick_labels(self):
        values = {method: 1 for method, _, _ in plots.METHODS}
        self.assertTrue(hasattr(plots, 'plot_grouped'), 'One-axis grouped plotting is missing')
        figure = plots.plot_grouped([(str(i), values) for i in range(6)],
            title='Test', threads=8, trials=3,
            note='Common validated benchmarks.\nCheckpoint model_1000.\nThree recorded fallbacks.')
        self.addCleanup(plots.plt.close, figure)
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        footer_top = figure.texts[-1].get_window_extent(renderer).y1
        ticks_bottom = min(label.get_window_extent(renderer).y0
                           for axis in figure.axes[-2:] for label in axis.get_xticklabels())
        self.assertLess(footer_top, ticks_bottom)

    def test_cli_overwrites_selected_category_plots_as_png_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            category = root / 'input/single_operations'
            category.mkdir(parents=True)
            samples = root / 'samples.csv'
            with samples.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=['dataset', 'benchmark', 'category', 'operation_types'])
                writer.writeheader()
                writer.writerow(dict(dataset='dataset', benchmark='small.mlir', category='single_operations',
                                     operation_types='["linalg.add"]'))
                writer.writerow(dict(dataset='dataset', benchmark='large.mlir', category='single_operations',
                                     operation_types='["linalg.matmul"]'))
            rows = [dict(dataset='dataset', benchmark=name, method=method, threads=8,
                         valid_trials=3, correctness='passed', median_validated_speedup=speedup,
                         artifacts='artifacts/dataset/' + name[:-5])
                    for name, speedup in [('small.mlir', 1), ('large.mlir', 1000)]
                    for method, _, _ in plots.METHODS]
            with (category / 'comparison.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            (category / 'campaign.json').write_text(json.dumps(dict(trials=3)))
            stage = category / 'artifacts/dataset/small/methods/mlir_rl'
            stage.mkdir(parents=True)
            (stage / 'result.json').write_text(json.dumps(dict(schedule_status='partial')))
            output = root / 'figures'
            output.mkdir()
            from PIL import Image
            stems = ('speedups_single_operations', 'speedups_by_operation_type')
            for stem in stems:
                Image.new('RGB', (1, 1)).save(output / (stem + '.png'))
            result = subprocess.run([sys.executable, str(SCRIPT), '--category', 'single_operations',
                '--input', str(root / 'input'), '--output', str(output), '--samples', str(samples)],
                cwd=ROOT, capture_output=True, text=True, timeout=60,
                env={**os.environ, 'MPLCONFIGDIR': str(root / 'mpl-cache')})
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            for stem in stems:
                with Image.open(output / (stem + '.png')) as picture:
                    self.assertGreater(picture.width, 500)
                    picture.verify()
            self.assertFalse(list(output.glob('*.pdf')))
            self.assertEqual({path.stem for path in output.glob('*.png')}, set(stems))
            markdown = (output / 'geometric_means_single_operations.md').read_text()
            self.assertIn('31.6228×', markdown)
            self.assertIn('2/2', markdown)
            self.assertIn('Partial RL schedule: `dataset/small.mlir`', markdown)
            self.assertFalse((output / 'speedups_full_models.png').exists())


if __name__ == '__main__':
    unittest.main()
