"""Deterministic input-domain contracts; prepared for manual execution only."""
import json
from pathlib import Path
import unittest

import numpy as np

from scripts.utils import benchmark_inputs as inputs


ROOT = Path(__file__).resolve().parents[1]
MATMUL = '''module {
  func.func @main(%a: tensor<2x3xf32>, %b: tensor<3x2xf32>, %c: tensor<2x2xf32>)
      -> (tensor<2x2xf32>, i64) {
    %r = linalg.matmul ins(%a, %b : tensor<2x3xf32>, tensor<3x2xf32>)
      outs(%c : tensor<2x2xf32>) -> tensor<2x2xf32>
    return %r : tensor<2x2xf32>
  }
}'''


class BenchmarkInputTests(unittest.TestCase):
    def test_readonly_data_varies_but_reduction_destinations_stay_zero(self):
        specs = inputs.analyze_inputs(MATMUL)
        self.assertEqual([s['role'] for s in specs], ['readonly', 'readonly', 'output'])
        arrays = inputs.make_inputs(specs, seed=42)
        self.assertTrue(np.all(arrays[0] > 0))
        self.assertGreater(np.unique(arrays[0]).size, 1)
        self.assertTrue(np.all(arrays[1] > 0))
        self.assertTrue(np.array_equal(arrays[2], np.zeros((2, 2), dtype=np.float32)))

    def test_fixtures_are_deterministic_per_seed_case_and_argument(self):
        specs = inputs.analyze_inputs(MATMUL)
        a = inputs.make_inputs(specs, seed=42, case=0)
        b = inputs.make_inputs(specs, seed=42, case=0)
        c = inputs.make_inputs(specs, seed=42, case=1)
        self.assertTrue(all(np.array_equal(x, y) for x, y in zip(a, b)))
        self.assertFalse(np.array_equal(a[0], c[0]))
        self.assertFalse(np.array_equal(a[0].reshape(-1), a[1].reshape(-1)))

    def test_metadata_remains_json_serializable_and_records_synthetic_provenance(self):
        specs = inputs.analyze_inputs(MATMUL)
        self.assertEqual(json.loads(json.dumps(specs)), specs)
        self.assertEqual(specs[0]['name'], 'a0')
        self.assertEqual(specs[0]['ssa_name'], '%a')
        self.assertEqual(specs[0]['shape'], [2, 3])
        self.assertEqual(specs[0]['dtype'], 'float32')
        self.assertIn('synthetic', specs[0]['provenance']['kind'])

    def test_a_value_used_for_reading_and_as_destination_preserves_zero_initialization(self):
        code = MATMUL.replace('ins(%a, %b', 'ins(%c, %b')
        specs = inputs.analyze_inputs(code)
        self.assertEqual(specs[2]['role'], 'readwrite')
        self.assertEqual(specs[2]['initializer'], 'zeros')
        self.assertFalse(inputs.make_inputs(specs)[2].any())

    def test_output_through_a_cast_is_still_zero_initialized(self):
        code = MATMUL.replace('%r = linalg.matmul',
            '%view = tensor.cast %c : tensor<2x2xf32> to tensor<2x2xf32>\n    %r = linalg.matmul')
        code = code.replace('outs(%c', 'outs(%view')
        specs = inputs.analyze_inputs(code)
        self.assertEqual(specs[2]['role'], 'output')
        self.assertFalse(inputs.make_inputs(specs)[2].any())

    def test_integer_and_boolean_inputs_keep_the_previous_zero_protocol(self):
        code = MATMUL.replace('2x3xf32', '2x3xi64').replace('3x2xf32', '3x2xi1')
        arrays = inputs.make_inputs(inputs.analyze_inputs(code))
        self.assertEqual(arrays[0].dtype, np.dtype('int64'))
        self.assertEqual(arrays[1].dtype, np.dtype('bool'))
        self.assertFalse(arrays[0].any())
        self.assertFalse(arrays[1].any())

    def test_known_epsilon_uses_original_scalar_constant_without_changing_destinations(self):
        code = (ROOT / 'data/ops_and_blocks/llama3_2_1b_block_2.mlir').read_text()
        specs = inputs.analyze_inputs(code, 'llama3_2_1b_block_2__ops_and_blocks')
        scalar = next(s for s in specs if s['ssa_name'] == '%arg_2_in_1')
        self.assertEqual(scalar['initializer'], 'constant')
        self.assertEqual(scalar['value'], 9.99999974e-6)
        self.assertEqual(scalar['provenance']['source_line'], 28)
        self.assertEqual(scalar['provenance']['source_operation'], 'operation_12')
        arrays = inputs.make_inputs(specs)
        self.assertEqual(arrays[3].shape, ())
        self.assertEqual(arrays[3].item(), np.float32(9.99999974e-6).item())
        self.assertTrue(all(not a.any() for a, s in zip(arrays, specs) if s['role'] != 'readonly'))

    def test_changed_known_normalization_signature_is_rejected(self):
        code = (ROOT / 'data/ops_and_blocks/llama3_2_1b_block_2.mlir').read_text()
        for changed in (code.replace('%arg_2_in_1', '%changed_scalar'),
                        code.replace('operation_12', 'operation_999'),
                        code.replace('arith.addf %in, %in_543', 'arith.mulf %in, %in_543')):
            with self.subTest(changed=changed[:30]), self.assertRaises(inputs.InputProtocolError):
                inputs.analyze_inputs(changed, 'llama3_2_1b_block_2.mlir')

    def test_external_normalization_boundaries_are_positive_not_claimed_as_original_activations(self):
        for block in (337, 512):
            name = f'llama3_2_1b_block_{block}.mlir'
            specs = inputs.analyze_inputs((ROOT / 'data/ops_and_blocks' / name).read_text(), name)
            self.assertEqual(specs[0]['initializer'], 'positive_uniform')
            self.assertIn('synthetic', specs[0]['provenance']['kind'])
            self.assertTrue(np.all(np.sqrt(inputs.make_inputs(specs)[0]) > 0))

    def test_dynamic_or_unsupported_argument_types_are_rejected(self):
        for code in (MATMUL.replace('2x3xf32', '?x3xf32'),
                     MATMUL.replace('2x3xf32', '2x3xcomplex<f32>')):
            with self.assertRaises(inputs.InputProtocolError):
                inputs.analyze_inputs(code)

    def test_fill_is_in_place_and_rejects_shape_or_dtype_changes(self):
        spec = inputs.analyze_inputs(MATMUL)[0]
        array = np.empty((2, 3), dtype=np.float32)
        inputs.fill_input(array, spec, seed=42)
        self.assertTrue(np.all(array > 0))
        for invalid in (np.empty((3, 2), dtype=np.float32), np.empty((2, 3), dtype=np.float64)):
            with self.assertRaises(inputs.InputProtocolError):
                inputs.fill_input(invalid, spec)

    def test_non_contiguous_or_readonly_arrays_are_not_silently_copied(self):
        spec = inputs.analyze_inputs(MATMUL)[0]
        transposed = np.empty((3, 2), dtype=np.float32).T
        readonly = np.empty((2, 3), dtype=np.float32)
        readonly.flags.writeable = False
        for invalid in (transposed, readonly):
            with self.assertRaises(inputs.InputProtocolError):
                inputs.fill_input(invalid, spec)

    def test_output_spec_cannot_request_nonzero_initialization(self):
        spec = dict(inputs.analyze_inputs(MATMUL)[2], initializer='positive_uniform')
        with self.assertRaises(inputs.InputProtocolError):
            inputs.fill_input(np.empty((2, 2), dtype=np.float32), spec)

    def test_missing_dtype_or_unknown_role_is_not_silently_accepted(self):
        original = inputs.analyze_inputs(MATMUL)[0]
        for changed in (dict(original, dtype=None), dict(original, role='unknown')):
            with self.assertRaises(inputs.InputProtocolError):
                inputs.fill_input(np.empty((2, 3), dtype=np.float32), changed)


if __name__ == '__main__':
    unittest.main()
