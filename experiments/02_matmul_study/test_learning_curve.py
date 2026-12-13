"""Checks for resumed, variable-length training-log interpretation."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('learning', HERE/'plot_learning.py')
learning = importlib.util.module_from_spec(spec)
if Path(spec.origin).is_file():
    spec.loader.exec_module(learning)


class LearningCurveTests(unittest.TestCase):
    def test_completed_iterations_exclude_abandoned_collection_and_preserve_resume(self):
        self.assertTrue(hasattr(learning, 'read_iterations'), 'training-log parser missing')
        with tempfile.TemporaryDirectory() as temporary:
            first, resumed = Path(temporary)/'first.out', Path(temporary)/'resumed.out'
            first.write_text('- Main Loop 1/3\nUpdated 353 attributes in 1ms\nIteration 1 complete: ok\n'
                             '- Main Loop 2/3\nCollecting 64 benchmarks\n')
            resumed.write_text('- Main Loop 2/3\nUpdated 320 attributes in 1ms\nIteration 2 complete: ok\n'
                               '- Main Loop 3/3\nUpdated 321 attributes in 1ms\nIteration 3 complete: ok\n')
            records = learning.read_iterations([first,resumed],4,64)
        self.assertEqual([r['iteration'] for r in records],[1,2,3])
        self.assertEqual([r['transitions'] for r in records],[353,320,321])
        self.assertEqual([r['updates'] for r in records],[20,20,20])  # loader drop_last=True
        self.assertEqual(records[1]['session'],'resumed.out')

    def test_aggregation_uses_variable_transition_counts_and_geometric_speedup(self):
        self.assertTrue(hasattr(learning, 'aggregate'), 'metric aggregation missing')
        records = [dict(iteration=1,transitions=3,updates=2),dict(iteration=2,transitions=4,updates=2)]
        metrics = dict(speedup=[1,9,4,16],reward=[0,0,2,0,1,0,3],
                       entropy_loss=[-2,-4,-.1,-.3],value_loss=[2,4,1,3],approx_kl=[0,.2,0,0],clip_frac=[.1,.3,0,0])
        rows = learning.aggregate(records,metrics,2)
        self.assertAlmostEqual(rows[0]['speedup'],3)
        self.assertAlmostEqual(rows[1]['speedup'],8)
        self.assertEqual(rows[0]['return'],1)
        self.assertEqual(rows[1]['return'],2)
        self.assertAlmostEqual(rows[1]['entropy'],.2)

    def test_unmatched_or_nonfinite_metrics_are_rejected(self):
        self.assertTrue(hasattr(learning, 'aggregate'), 'metric aggregation missing')
        with self.assertRaises(ValueError):
            learning.aggregate([dict(iteration=1,transitions=1,updates=1)],dict(speedup=[1]),2)
        metrics = dict(speedup=[float('nan')],reward=[0],entropy_loss=[0],
                       value_loss=[0],approx_kl=[0],clip_frac=[0])
        with self.assertRaises(ValueError):
            learning.aggregate([dict(iteration=1,transitions=1,updates=1)],metrics,1)


if __name__ == '__main__':
    unittest.main()
