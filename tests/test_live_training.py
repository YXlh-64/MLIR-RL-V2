"""Read existing training logs without importing agents or launching training."""

import json
from pathlib import Path
import tempfile
import unittest

try:
    from dashboard import live_training
except ImportError:
    live_training = None


def rollout(iteration=51, mean_speedup=2.5):
    return {
        'iteration': iteration,
        'outcomes': {
            'benchmarks': 4, 'valid_execution_results': 2,
            'execution_failures_or_unavailable': 1, 'invalid_execution_results': 1,
            'fresh_measurements': 1, 'cached_execution_results': 1,
            'valid_speedups': {'mean': mean_speedup, 'minimum': 2., 'maximum': 3.},
            'fresh_speedups': {'mean': 3.},
            'cumulative_rewards': {'mean': -4.},
        },
        'global': {
            'decision_count': 4,
            'action_type_entropy_nats': {'mean': .4},
            'selected_parameter_entropy_nats': {'mean': .7},
            'action_types': {
                'TP': {'legal_count': 2, 'selection_frequency': .25,
                       'mean_policy_probability_when_legal': .2},
                'T': {'legal_count': 4, 'selection_frequency': .75,
                      'mean_policy_probability_when_legal': .8},
            },
        },
    }


class ScalarSink:
    def __init__(self):
        self.points = []

    def add_scalar(self, tag, value, step):
        self.points.append((tag, step, value))

    def flush(self):
        pass

    def close(self):
        pass


class LiveTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.agent = self.root / 'agent'
        self.agent.mkdir()
        self.output = self.root / 'tensorboard'
        self.sinks = {}

    def exporter(self):
        self.assertIsNotNone(live_training, 'live TensorBoard adapter is missing')

        def factory(path):
            sink = ScalarSink()
            self.sinks.setdefault(path.name, []).append(sink)
            return sink

        exporter = live_training.TrainingLogExporter(self.agent, self.output, factory)
        self.addCleanup(exporter.close)
        return exporter

    def write_rollout(self, record, root=None, newline=True):
        path = (root or self.agent) / 'diagnostics/iterations.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a') as stream:
            stream.write(json.dumps(record) + ('\n' if newline else ''))
        return path

    def points(self, run='current'):
        return [point for sink in self.sinks.get(run, []) for point in sink.points]

    def test_exports_rollout_metrics_and_separates_masking_from_probability(self):
        path = self.write_rollout(rollout())
        before = path.read_bytes()
        exporter = self.exporter()
        exporter.poll()
        points = self.points()
        for point in [
            ('rollout/valid_speedup_mean', 51, 2.5),
            ('rollout/return_mean', 51, -4.),
            ('rollout/execution_failure_fraction', 51, .25),
            ('rollout/invalid_execution_fraction', 51, .25),
            ('policy/action_type_entropy_nats', 51, .4),
            ('actions/TP/probability_when_legal', 51, .2),
            ('actions/TP/legal_fraction', 51, .5),
            ('actions/TP/selection_frequency', 51, .25),
        ]:
            self.assertIn(point, points)
        self.assertEqual(path.read_bytes(), before)

    def test_unavailable_or_nonfinite_means_are_not_zero_filled(self):
        record = rollout(mean_speedup=None)
        record['outcomes']['fresh_speedups']['mean'] = float('nan')
        self.write_rollout(record)
        self.exporter().poll()
        tags = [point[0] for point in self.points()]
        self.assertNotIn('rollout/valid_speedup_mean', tags)
        self.assertNotIn('rollout/fresh_speedup_mean', tags)
        self.assertIn('rollout/execution_failure_fraction', tags)

    def test_waits_for_complete_json_and_scalar_lines(self):
        path = self.write_rollout(rollout(), newline=False)
        scalar = self.agent / 'logs/train_ppo/policy_loss'
        scalar.parent.mkdir(parents=True)
        scalar.write_text('0.25')
        exporter = self.exporter()
        self.assertEqual(exporter.poll(), 0)
        with path.open('a') as stream:
            stream.write('\n')
        with scalar.open('a') as stream:
            stream.write('\n')
        self.assertGreater(exporter.poll(), 0)
        self.assertIn(('ppo/policy_loss', 1, .25), self.points())
        self.assertEqual(exporter.poll(), 0)

    def test_restart_resumes_offsets_without_duplicate_events(self):
        self.write_rollout(rollout())
        first = self.exporter()
        first.poll()
        previous = list(self.points())
        first.close()
        second = self.exporter()
        self.assertEqual(second.poll(), 0)
        self.assertEqual(self.points(), previous)
        self.write_rollout(rollout(iteration=52))
        second.poll()
        self.assertEqual(sum(tag == 'rollout/valid_speedup_mean' for tag, _, _ in self.points()), 2)

    def test_ppo_uses_minibatch_indices_and_labels_gradient_norm(self):
        root = self.agent / 'logs/train_ppo'
        root.mkdir(parents=True)
        (root / 'policy_loss').write_text('0.2\nnan\n0.1\n')
        (root / 'clip_factor').write_text('1.7\n')
        self.exporter().poll()
        self.assertIn(('ppo/policy_loss', 1, .2), self.points())
        self.assertIn(('ppo/policy_loss', 3, .1), self.points())
        self.assertIn(('ppo/preclip_gradient_norm', 1, 1.7), self.points())
        self.assertNotIn('ppo/clip_factor', [point[0] for point in self.points()])

    def test_archived_attempt_is_separate_from_overlapping_current_steps(self):
        archive = self.agent / 'attempt_gpu_19750346'
        self.write_rollout(rollout(iteration=51, mean_speedup=9.), archive)
        self.write_rollout(rollout(iteration=51, mean_speedup=2.))
        (archive / 'ppo_metrics').mkdir()
        (archive / 'ppo_metrics/policy_loss').write_text('.3\n')
        self.exporter().poll()
        self.assertIn(('rollout/valid_speedup_mean', 51, 9.), self.points(archive.name))
        self.assertIn(('rollout/valid_speedup_mean', 51, 2.), self.points())
        self.assertIn(('ppo/policy_loss', 1, .3), self.points(archive.name))

    def test_source_replacement_is_rejected_instead_of_merging_attempts(self):
        path = self.write_rollout(rollout())
        exporter = self.exporter()
        exporter.poll()
        replacement = path.with_suffix('.new')
        replacement.write_text(json.dumps(rollout(iteration=1)) + '\n')
        replacement.replace(path)
        with self.assertRaisesRegex(RuntimeError, 'replaced|truncated'):
            exporter.poll()

    def test_one_monitor_per_logdir_and_no_output_under_source(self):
        self.assertIsNotNone(live_training, 'live TensorBoard adapter is missing')
        exporter = self.exporter()
        with self.assertRaisesRegex(RuntimeError, 'already'):
            live_training.TrainingLogExporter(self.agent, self.output, ScalarSink)
        exporter.close()
        with self.assertRaisesRegex(ValueError, 'source|run directory'):
            live_training.TrainingLogExporter(self.agent, self.agent / 'tensorboard', ScalarSink)


if __name__ == '__main__':
    unittest.main()
