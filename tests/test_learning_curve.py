"""Check resumed training lineage and the dashboard-compatible return metric."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

path = Path(__file__).resolve().parents[1] / 'scripts/plots/plot_learning_curve.py'
spec = importlib.util.spec_from_file_location('learning_curve', path)
curve = importlib.util.module_from_spec(spec)
if path.exists():
    spec.loader.exec_module(curve)


def record(iteration, value):
    return dict(iteration=iteration, outcomes=dict(cumulative_rewards=dict(mean=value),
                rewards=dict(mean=999)), global_ignored={}, **{'global': {}})


def write_records(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row) + '\n' for row in records))


class LearningCurveTests(unittest.TestCase):
    def make_run(self, root):
        agent = root / 'train/agent'
        archive = agent / 'attempt_gpu'
        write_records(archive / 'diagnostics/iterations.jsonl', [record(i, -i) for i in range(1, 71)])
        write_records(agent / 'diagnostics/iterations.jsonl', [record(i, i) for i in range(51, 56)])
        checkpoint = archive / 'model_50.pt'
        checkpoint.write_bytes(b'preserved checkpoint')
        receipt = dict(checkpoint=str(agent / 'models/model_50.pt'), preserved_checkpoint=str(checkpoint),
                       checkpoint_step=50, resume_start_iteration=51, previous_attempt_archive=str(archive),
                       checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
        (root / 'cpu_resume.json').write_text(json.dumps(receipt))
        return agent, receipt

    def test_resume_discards_abandoned_gpu_iterations_and_retains_penalized_returns(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_run(root)
            rows, metadata = curve.load_history(root)
        self.assertEqual([row['iteration'] for row in rows], list(range(1, 56)))
        self.assertEqual(rows[49]['return_mean'], -50)
        self.assertEqual(rows[50]['return_mean'], 51)
        self.assertEqual(metadata['resume_iteration'], 51)
        self.assertEqual(metadata['segments'][0]['last_iteration'], 50)

    def test_duplicate_and_missing_iterations_are_rejected(self):
        for iterations in ([1, 2, 2], [1, 3]):
            with self.subTest(iterations=iterations), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                write_records(root / 'train/agent/diagnostics/iterations.jsonl', [record(i, i) for i in iterations])
                with self.assertRaisesRegex(ValueError, 'contiguous'):
                    curve.load_history(root)

    def test_only_an_incomplete_final_jsonl_record_is_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'train/agent/diagnostics/iterations.jsonl'
            write_records(source, [record(1, -3)])
            with source.open('a') as stream:
                stream.write('{"iteration":')
            rows, _ = curve.load_history(root)
            self.assertEqual(len(rows), 1)
            source.write_text('{broken}\n' + json.dumps(record(1, -3)) + '\n')
            with self.assertRaises(ValueError):
                curve.load_history(root)

    def test_checkpoint_hash_and_resume_step_are_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, receipt = self.make_run(root)
            Path(receipt['preserved_checkpoint']).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'checkpoint'):
                curve.load_history(root)

    def test_trailing_mean_uses_partial_initial_window(self):
        self.assertEqual(curve.trailing_mean([2, 4, 9, -1], 3), [2, 3, 5, 4])
        with self.assertRaises(ValueError):
            curve.trailing_mean([1], 0)


if __name__ == '__main__':
    unittest.main()
