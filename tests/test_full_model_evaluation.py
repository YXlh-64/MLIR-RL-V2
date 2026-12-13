"""Full-model limits exercise the shared evaluator with native workers replaced."""
from contextlib import redirect_stderr
import io
import json
import unittest

import test_multithreaded_evaluation as fixtures
from scripts.eval import evaluate_benchmarks as evaluation
from scripts.utils.benchmark_data import write_json
from scripts.utils.benchmark_resources import evaluation_resources


class FullModelEvaluation(unittest.TestCase):
    setUp = fixtures.EvaluationContracts.setUp
    launch = fixtures.EvaluationContracts.launch
    run_evaluation = fixtures.EvaluationContracts.run_evaluation

    def full_model(self, estimated_bytes):
        self.entries[0].update(category='full_models', dataset='full_models',
                               estimated_memory_bytes=estimated_bytes)
        write_json(self.manifest, dict(entries=self.entries, inventory_sha256='inventory',
                                      evaluation_scope='whole original programs'))

    def test_operation_and_block_admission_is_unchanged_by_default(self):
        for category in ('single_operations', 'multi_operation_blocks'):
            entry = dict(self.entries[0], category=category, estimated_memory_bytes=99 * 1024**3)
            expected = evaluation_resources([entry], 3, 4 * 1024**3)
            self.assertEqual(evaluation.working_set_estimate(entry, 3),
                             expected['largest_estimated_working_set_bytes'])

    def test_full_model_manifest_estimate_and_explicit_floor_are_both_respected(self):
        entry = dict(self.entries[0], category='full_models', estimated_memory_bytes=2 * 1024**3)
        self.assertEqual(evaluation.working_set_estimate(entry, 3), 2 * 1024**3)
        self.assertEqual(evaluation.working_set_estimate(entry, 3, 3), 3 * 1024**3)
        entry['input_bytes'] = 1024**3
        self.assertEqual(evaluation.working_set_estimate(entry, 3, 3),
                         8 * 1024**3 + 512 * 1024**2)

    def test_source_limit_and_memory_floor_reach_workers_and_campaign_provenance(self):
        self.full_model(2 * 1024**3)
        self.assertEqual(self.run_evaluation(['--max-source-mib', '768',
                                              '--minimum-memory-gib', '3']), 0)
        self.assertTrue(all(task['config']['max_source_mib'] == 768 for task in self.calls))
        campaign = json.loads((self.output / 'campaign.json').read_text())
        self.assertEqual(campaign['max_source_mib'], 768)
        self.assertEqual(campaign['minimum_memory_gib'], 3)
        self.assertEqual(campaign['resource_estimates']['largest_estimated_working_set_bytes'],
                         3 * 1024**3)
        self.assertEqual(campaign['resource_estimates']['above_memory_budget'], [])
        rows = json.loads((self.output / 'evaluations.json').read_text())
        self.assertEqual(rows[0]['category'], 'full_models')
        self.assertEqual(rows[0]['status'], 'valid')

    def test_oversized_full_model_is_reported_without_preparing_or_executing_it(self):
        self.full_model(6 * 1024**3)
        self.assertEqual(self.run_evaluation(memory_bytes=4 * 1024**3), 1)
        self.assertEqual([task['mode'] for task in self.calls], ['checkpoint'])
        rows = json.loads((self.output / 'evaluations.json').read_text())
        self.assertEqual(rows[0]['status'], 'resource_limit')
        campaign = json.loads((self.output / 'campaign.json').read_text())
        self.assertEqual(campaign['resource_estimates']['above_memory_budget'], ['block'])

    def test_changed_full_model_limits_cannot_reuse_existing_campaign(self):
        self.full_model(2 * 1024**3)
        self.assertEqual(self.run_evaluation(), 0)
        before = (self.output / 'campaign.json').read_bytes()
        for option in (['--max-source-mib', '768'], ['--minimum-memory-gib', '3']):
            self.calls.clear()
            with self.assertRaisesRegex(ValueError, 'settings'):
                self.run_evaluation(option)
            self.assertEqual(self.calls, [])
            self.assertEqual((self.output / 'campaign.json').read_bytes(), before)

    def test_explicit_floor_controls_real_admission_as_well_as_reporting(self):
        self.full_model(2 * 1024**3)
        self.assertEqual(self.run_evaluation(['--minimum-memory-gib', '6'],
                                              memory_bytes=4 * 1024**3), 1)
        self.assertEqual([task['mode'] for task in self.calls], ['checkpoint'])
        rows = json.loads((self.output / 'evaluations.json').read_text())
        self.assertEqual(rows[0]['status'], 'resource_limit')
        self.assertEqual(rows[0]['estimated_bytes'], 6 * 1024**3)

    def test_nonpositive_or_nonfinite_limits_fail_before_any_worker(self):
        for flag in ('--max-source-mib', '--minimum-memory-gib'):
            for value in ('0', '-1', 'nan', 'inf'):
                with self.subTest(flag=flag, value=value), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as error:
                        self.run_evaluation([flag, value])
                    self.assertEqual(error.exception.code, 2)
                self.assertEqual(self.calls, [])
                self.assertFalse(self.output.exists())


if __name__ == '__main__':
    unittest.main()
