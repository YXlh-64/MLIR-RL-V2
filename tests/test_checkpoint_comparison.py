"""Pure coverage and geometric-mean contracts for paired checkpoint reports."""
import importlib
import math
import unittest

try:
    comparison = importlib.import_module('scripts.utils.benchmark_metrics')
except ModuleNotFoundError:
    comparison = None


def entry(identity, operation='linalg.add', **metadata):
    return dict(id=identity, operation_types=[operation], **metadata)


def row(identity, checkpoint, speedup, status='valid', **metadata):
    return dict(benchmark=identity, checkpoint=checkpoint, speedup=speedup,
                status=status, **metadata)


class OperationTypeSummaryTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(comparison, 'checkpoint comparison aggregation is not implemented')

    def summarize(self, rows, entries, labels=('v5', 'v6')):
        return comparison.operation_type_summary(rows, entries, labels)

    def test_geometric_means_use_paired_rows_and_keep_checkpoint_order(self):
        rows = [row('b', 'v5', 8), row('a', 'v5', 2),
                row('a', 'v6', 1), row('b', 'v6', 2)]
        result = self.summarize(rows, [entry('a'), entry('b')])['linalg.add']
        self.assertEqual(result['attempted_benchmarks'], 2)
        self.assertEqual(result['common_valid_benchmarks'], ['a', 'b'])
        self.assertEqual(list(result['checkpoints']), ['v5', 'v6'])
        self.assertEqual(result['checkpoints']['v5'], dict(
            attempted=2, valid=2, failed=0, missing=0,
            common_geomean_speedup=4., common_regressions=0))
        self.assertAlmostEqual(result['checkpoints']['v6']['common_geomean_speedup'],
                               math.sqrt(2))

    def test_failure_excludes_benchmark_from_both_geometric_means(self):
        rows = [row('a', 'v5', .5), row('b', 'v5', 1., 'execution_failed'),
                row('a', 'v6', 2), row('b', 'v6', 100)]
        result = self.summarize(rows, [entry('a'), entry('b')])['linalg.add']
        self.assertEqual(result['common_valid_benchmarks'], ['a'])
        self.assertEqual(result['checkpoints']['v5']['failed'], 1)
        self.assertEqual(result['checkpoints']['v5']['common_regressions'], 1)
        self.assertEqual(result['checkpoints']['v6']['common_geomean_speedup'], 2.)

    def test_manifest_keeps_types_with_only_failures_or_missing_rows(self):
        entries = [entry('a'), entry('m', 'linalg.matmul'), entry('p', 'linalg.pooling')]
        rows = [row('a', 'v5', 2), row('a', 'v6', 3),
                row('m', 'v5', None, 'incompatible')]
        result = self.summarize(rows, entries)
        self.assertEqual(list(result), ['linalg.add', 'linalg.matmul', 'linalg.pooling'])
        self.assertEqual(result['linalg.matmul']['checkpoints']['v5'], dict(
            attempted=1, valid=0, failed=1, missing=0,
            common_geomean_speedup=None, common_regressions=0))
        self.assertEqual(result['linalg.matmul']['checkpoints']['v6']['missing'], 1)
        for summary in result['linalg.pooling']['checkpoints'].values():
            self.assertEqual(summary, dict(attempted=0, valid=0, failed=0, missing=1,
                                          common_geomean_speedup=None, common_regressions=0))

    def test_wholly_absent_checkpoint_prevents_unpaired_summary(self):
        result = self.summarize([row('a', 'v5', 2)], [entry('a')])['linalg.add']
        self.assertEqual(result['common_valid_benchmarks'], [])
        self.assertIsNone(result['checkpoints']['v5']['common_geomean_speedup'])
        self.assertEqual(result['checkpoints']['v6']['missing'], 1)

    def test_invalid_speedups_are_failed_even_with_valid_status(self):
        for speedup in (0, -1, math.nan, math.inf, -math.inf, None, '2', True):
            with self.subTest(speedup=speedup):
                result = self.summarize([row('a', 'v5', speedup), row('a', 'v6', 2)],
                                        [entry('a')])['linalg.add']
                self.assertEqual(result['common_valid_benchmarks'], [])
                self.assertEqual(result['checkpoints']['v5']['failed'], 1)

    def test_operation_types_accept_json_text_or_list(self):
        entries = [dict(id='a', operation_types='["linalg.add"]')]
        result = self.summarize([row('a', 'v5', 1, operation_types=['linalg.add'])], entries)
        self.assertIn('linalg.add', result)

    def test_duplicate_checkpoint_benchmark_rows_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate.*record'):
            self.summarize([row('a', 'v5', 1), row('a', 'v5', 2)], [entry('a')])

    def test_unknown_benchmark_or_checkpoint_is_rejected(self):
        for record in (row('unknown', 'v5', 1), row('a', 'unknown', 1)):
            with self.subTest(record=record), self.assertRaisesRegex(ValueError, 'Unknown'):
                self.summarize([record], [entry('a')])

    def test_invalid_manifest_operation_types_are_rejected(self):
        for value in (None, 'linalg.add', 'not json', '[]', [],
                      [''], [1], {}):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'operation_types'):
                self.summarize([], [dict(id='a', operation_types=value)])

    def test_duplicate_manifest_ids_or_labels_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate.*benchmark'):
            self.summarize([], [entry('a'), entry('a')])
        with self.assertRaisesRegex(ValueError, 'Duplicate.*checkpoint'):
            self.summarize([], [entry('a')], labels=['v5', 'v5'])

    def test_row_operation_type_must_match_manifest(self):
        with self.assertRaisesRegex(ValueError, 'operation_types'):
            self.summarize([row('a', 'v5', 1, operation_types='["linalg.matmul"]')],
                           [entry('a')])

    def test_row_dataset_and_original_name_must_match_manifest_when_present(self):
        entries = [entry('a', dataset='paper', benchmark='a.mlir')]
        for metadata in (dict(dataset='other'), dict(original_benchmark='other.mlir')):
            with self.subTest(metadata=metadata), self.assertRaisesRegex(ValueError, 'metadata'):
                self.summarize([row('a', 'v5', 1, **metadata)], entries)
        result = self.summarize([row('a', 'v5', 1, dataset='paper', original_benchmark='a.mlir')],
                                entries)
        self.assertEqual(result['linalg.add']['checkpoints']['v5']['valid'], 1)

    def test_empty_rows_and_empty_manifest_return_empty_summary(self):
        self.assertEqual(self.summarize([], []), {})


if __name__ == '__main__':
    unittest.main()
