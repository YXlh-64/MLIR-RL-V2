"""Diagnostic contracts. Prepared for manual execution; no benchmark execution."""

import importlib.util
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.distributions import Categorical


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'multithreaded_diagnostics',
    ROOT / 'rl_autoschedular/rl_autoschedular_v6/diagnostics.py',
)
diagnostics = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnostics)


def state(name='matmul', family='matmul'):
    return SimpleNamespace(
        bench_name=name, operation_tag='op0', step_count=0,
        operation_features=SimpleNamespace(
            operation_type=SimpleNamespace(value=family),
            operation_name='linalg.' + family,
        ),
    )


def decision(selected='T', probabilities=None, legal=None):
    return dict(
        action_symbols=['NT', 'T', 'TP', 'TPF'],
        selected_action=selected,
        policy_type_probabilities=probabilities or [0.0, 0.75, 0.25, 0.0],
        behavior_type_probabilities=probabilities or [0.0, 0.75, 0.25, 0.0],
        legal_action_types=legal or [False, True, True, False],
        action_type_entropy_nats=0.5623351446188083,
        selected_parameter_entropy_nats=math.log(2),
        sampled_action_index=[1, 0, 1], epsilon=None, greedy=False,
    )


class DiagnosticAggregationTests(unittest.TestCase):
    def test_masked_tp_is_distinguished_from_low_probability(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = diagnostics.TrainingDiagnostics(tmp, 50, decision_limit=1)
            report.record_decision(state(), 'T([4, 4])', decision())
            report.record_decision(
                state(), 'T([4, 4])',
                decision(probabilities=[0., 1., 0., 0.],
                         legal=[False, True, False, False]),
            )
            report.flush()
            saved = json.loads((Path(tmp) / 'iterations.jsonl').read_text())
            tp = saved['global']['action_types']['TP']
            self.assertEqual(tp['legal_count'], 1)
            self.assertEqual(tp['masked_count'], 1)
            self.assertEqual(tp['selected_count'], 0)
            self.assertEqual(tp['mean_policy_probability_when_legal'], 0.25)
            self.assertAlmostEqual(tp['action_type_entropy_when_legal_nats']['mean'],
                                   0.5623351446188083)
            self.assertEqual(saved['global']['decision_count'], 2)
            self.assertEqual(saved['families']['matmul']['decision_count'], 2)
            records = (Path(tmp) / 'decisions.jsonl').read_text().splitlines()
            self.assertEqual(len(records), 1)

    def test_failure_fallback_speedup_is_excluded_from_measurements(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = diagnostics.TrainingDiagnostics(tmp, 1, decision_limit=0)
            report.record_outcome('failed', [-5., -20.], 1., None, True)
            report.record_outcome('cached', [math.log10(2)], 2., 10, False)
            report.flush()
            saved = json.loads((Path(tmp) / 'iterations.jsonl').read_text())
            outcomes = saved['outcomes']
            self.assertEqual(outcomes['execution_failures_or_unavailable'], 1)
            self.assertEqual(outcomes['valid_execution_results'], 1)
            self.assertEqual(outcomes['fresh_measurements'], 0)
            self.assertEqual(outcomes['cached_execution_results'], 1)
            self.assertEqual(outcomes['valid_speedups']['mean'], 2.)
            self.assertEqual(outcomes['visible_transform_penalty_entries_lower_bound'], 1)
            self.assertFalse((Path(tmp) / 'decisions.jsonl').exists())

    def test_disabled_configuration_does_not_create_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / 'config.json'
            cfg_path.write_text(json.dumps({'training_diagnostics': False}))
            with patch.dict(os.environ, {'CONFIG_FILE_PATH': str(cfg_path)}):
                report = diagnostics.TrainingDiagnostics.from_config(
                    SimpleNamespace(results_dir=tmp), 1)
            self.assertIsNone(report)
            self.assertFalse((Path(tmp) / 'diagnostics').exists())

    def test_constructed_tpf_downgrade_and_exact_worker_failure_are_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = diagnostics.TrainingDiagnostics(tmp, 1, decision_limit=0)
            report.record_decision(
                state(), SimpleNamespace(symbol='TP'),
                decision(selected='TPF', probabilities=[0., .2, .3, .5],
                         legal=[False, True, True, True]),
            )
            report.record_outcome('matmul', [0.], 2., 10, True, dict(
                status='measured', artifacts='/worker/result.json',
                transformations=[dict(status='vectorization_fallback'),
                                 dict(status='apply_exception')],
            ))
            report.flush()
            saved = json.loads((Path(tmp) / 'iterations.jsonl').read_text())
            self.assertEqual(saved['global']['action_types']['TPF']['selected_count'], 1)
            self.assertEqual(saved['global']['constructed_action_counts']['TP'], 1)
            counts = saved['outcomes']['transformation_status_counts']
            self.assertEqual(counts['apply_exception'], 1)
            self.assertEqual(counts['vectorization_fallback'], 1)
            self.assertEqual(saved['outcomes']['fresh_speedups']['mean'], 2.)
            self.assertEqual(saved['worker_evidence'][0]['benchmark'], 'matmul')
            self.assertEqual(saved['worker_evidence'][0]['artifacts'], '/worker/result.json')


class DiagnosticSnapshotTests(unittest.TestCase):
    def test_snapshot_detaches_without_drawing_random_numbers(self):
        logits = torch.tensor([[0., math.log(3), -torch.inf]], requires_grad=True)
        distribution = Categorical(logits=logits)
        total_entropy = distribution.entropy() + math.log(2)
        rng = torch.random.get_rng_state().clone()
        records = diagnostics.sampling_snapshot(
            distribution, torch.tensor([[1, 0]]), total_entropy,
            ['NT', 'T', 'TP'], torch.tensor([[True, True, False]]),
            epsilon=0.2, greedy=False,
        )
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertEqual(records[0]['legal_action_types'], [True, True, False])
        self.assertAlmostEqual(records[0]['policy_type_probabilities'][1], .75)
        self.assertAlmostEqual(records[0]['behavior_type_probabilities'][1], .7)
        self.assertAlmostEqual(records[0]['selected_parameter_entropy_nats'], math.log(2), places=6)
        json.dumps(records, allow_nan=False)


@unittest.skipUnless(os.environ.get('LLVM_BUILD_PATH'), 'MLIR environment not sourced')
class ModelObserverTests(unittest.TestCase):
    def test_observer_does_not_change_samples_likelihood_entropy_or_rng(self):
        from rl_autoschedular_v6.env import Env
        from rl_autoschedular_v6.model import HiearchyModel
        from rl_autoschedular_v6.observation import Observation
        from test_v6_current_features import make_benchmark

        obs = Observation.from_state(Env().reset([make_benchmark()], 0))
        model = HiearchyModel()
        torch.manual_seed(1701)
        before = torch.random.get_rng_state().clone()
        plain = model.sample(obs, eps=.2)
        after = torch.random.get_rng_state().clone()
        torch.random.set_rng_state(before)
        captured = []
        observed = model.sample(obs, eps=.2, observer=captured.extend)
        for expected, actual in zip(plain, observed):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), after))
        self.assertEqual(len(captured), 1)
        json.dumps(captured, allow_nan=False)

    def test_transformation_diagnostics_preserve_failures_and_vectorization_fallbacks(self):
        from rl_autoschedular_v6.env import Env

        class RecordedAction:
            symbol = 'V'
            operation_tag = 'op0'
            parameters = None
            sub_actions = []

            def __init__(self, behavior):
                self.behavior = behavior
                self.extras = {'vectorized': True}

            def __str__(self):
                return 'V(' + str(self.extras['vectorized']) + ')'

            def apply(self, _module):
                if self.behavior == 'error':
                    raise ValueError('intentional transformation failure')
                self.extras['vectorized'] = False

        env = Env()
        env.benchmark_data = SimpleNamespace(code='module {}', bench_name='diagnostic')
        fallback, failure, skipped = [RecordedAction(kind)
                                      for kind in ['fallback', 'error', 'skip']]
        with patch('rl_autoschedular_v6.env.diagnostics_enabled', return_value=True):
            _module, rewards = env._Env__apply_sequence([[fallback, failure, skipped]])
        self.assertEqual(rewards, [0., -5., 0.])
        records = env.transformation_diagnostics
        self.assertEqual([r['status'] for r in records],
                         ['vectorization_fallback', 'apply_exception', 'skipped_after_failure'])
        self.assertEqual(records[1]['error_type'], 'ValueError')
        self.assertFalse(records[0]['vectorized_after'])


if __name__ == '__main__':
    unittest.main()
