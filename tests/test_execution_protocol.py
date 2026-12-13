"""Input and timeout protocol contracts; manual-run tests, no native execution."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.utils import benchmark_data as data
from scripts.utils.benchmark_cache import build_cache_context, cache_prefix
from scripts.utils.benchmark_inputs import INPUT_PROTOCOL


class ExecutionProtocol(unittest.TestCase):
    def test_legacy_input_protocol_remains_explicitly_distinct(self):
        self.assertEqual(data.training_measurement_protocol({}), data.TRAINING_PROTOCOL)
        self.assertNotEqual(data.training_measurement_protocol(
            {'benchmark_input_protocol': INPUT_PROTOCOL}), data.TRAINING_PROTOCOL)
        with self.assertRaises(ValueError):
            data.training_measurement_protocol({'benchmark_input_protocol': 'unknown'})

    def test_inner_and_outer_timeout_are_configured_and_validated_together(self):
        self.assertEqual(data.execution_limits({}), (300, 600))
        self.assertEqual(data.execution_limits(dict(execution_timeout_seconds=900,
            benchmark_timeout_seconds=1200)), (900, 1200))
        for config in (dict(execution_timeout_seconds=0),
                       dict(execution_timeout_seconds=True),
                       dict(execution_timeout_seconds=900, benchmark_timeout_seconds=900)):
            with self.subTest(config=config), self.assertRaises(ValueError):
                data.execution_limits(config)

    def metadata(self):
        return dict(measurement_protocol=data.training_measurement_protocol(
            {'benchmark_input_protocol': INPUT_PROTOCOL}), resource_protocol=data.RESOURCE_PROTOCOL,
            cpu_model='fixture', inventory_sha256='inventory', manifest_sha256='manifest',
            implementation='rl_autoschedular_v6', execution_threads=12,
            agent_sources={}, compiler={}, execution_runtime_sources={},
            input_protocol=INPUT_PROTOCOL, input_seed=42)

    def test_input_seed_and_protocol_are_part_of_the_execution_cache_identity(self):
        metadata = self.metadata()
        original = cache_prefix(build_cache_context(metadata, 12))
        for field, value in (('input_seed', 43), ('manifest_sha256', 'another manifest')):
            changed = copy.deepcopy(metadata)
            changed[field] = value
            self.assertNotEqual(original, cache_prefix(build_cache_context(changed, 12)))

    def test_new_input_protocol_cannot_omit_seed_or_recipe_identity(self):
        for field in ('input_protocol', 'input_seed'):
            metadata = self.metadata()
            metadata.pop(field)
            with self.subTest(field=field), self.assertRaises(ValueError):
                build_cache_context(metadata, 12)


class BaselineInputIdentity(unittest.TestCase):
    def test_training_rejects_baselines_measured_with_other_inputs_or_seed(self):
        from scripts.utils import benchmark_resources as resources
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'case.mlir'
            source.write_text('fixture source')
            manifest = dict(inventory_sha256='inventory', entries=[dict(
                id='case', source=str(source), sha256=data.digest(source))])
            values = root / 'train.json'
            values.write_text('{"case": 1}')
            metadata = ExecutionProtocol().metadata()
            metadata.update(preprocess='standard')
            sidecar = Path(str(values) + '.metadata.json')
            with patch.object(resources, 'cpu_model', return_value='fixture'), \
                    patch.object(resources, 'source_fingerprint', return_value={}), \
                    patch.object(resources, 'execution_runtime_fingerprint', return_value={}), \
                    patch.object(resources, 'compiler_fingerprint', return_value={}):
                sidecar.write_text(json.dumps(metadata))
                resources.validate_training_baseline(values, manifest, expected_threads=12,
                    expected_input_protocol=INPUT_PROTOCOL, expected_input_seed=42)
                with patch.object(resources, 'cpu_model', return_value='GPU driver CPU'):
                    with self.assertRaisesRegex(ValueError, 'CPU model'):
                        resources.validate_training_baseline(values, manifest, expected_threads=12,
                            expected_input_protocol=INPUT_PROTOCOL, expected_input_seed=42)
                    resources.validate_training_baseline(values, manifest, expected_threads=12,
                        expected_input_protocol=INPUT_PROTOCOL, expected_input_seed=42,
                        check_cpu_model=False)
                with self.assertRaisesRegex(ValueError, 'manifest'):
                    resources.validate_training_baseline(values, manifest, expected_threads=12,
                        expected_input_protocol=INPUT_PROTOCOL, expected_input_seed=42,
                        expected_manifest_sha256='different manifest')
                with self.assertRaisesRegex(ValueError, 'seed'):
                    resources.validate_training_baseline(values, manifest, expected_threads=12,
                        expected_input_protocol=INPUT_PROTOCOL, expected_input_seed=43)
                metadata.update(measurement_protocol=data.TRAINING_PROTOCOL, input_protocol=None)
                sidecar.write_text(json.dumps(metadata))
                with self.assertRaisesRegex(ValueError, 'protocol'):
                    resources.validate_training_baseline(values, manifest, expected_threads=12,
                        expected_input_protocol=INPUT_PROTOCOL, expected_input_seed=42)


class PairedInputFixtures(unittest.TestCase):
    def test_paired_evaluation_uses_the_shared_roles_and_reproducible_fixture(self):
        import numpy as np
        from scripts.utils import benchmark_runtime as runtime
        code = '''module {
          func.func @main(%x: tensor<4xf32>, %out: tensor<4xf32>) -> tensor<4xf32> {
            %0 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>,
                affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]}
                ins(%x : tensor<4xf32>) outs(%out : tensor<4xf32>) {
              ^bb0(%a: f32, %b: f32):
                linalg.yield %a : f32
            } -> tensor<4xf32>
            return %0 : tensor<4xf32>
          }
        }'''
        config = dict(name='fixture', seed=42, benchmark_input_protocol=INPUT_PROTOCOL,
                      inputs=[dict(name=f'a{i}', shape=[4], dtype='float32') for i in range(2)])
        arrays, recipe = runtime.input_case(config, code, 0)
        again, _ = runtime.input_case(config, code, 0)
        self.assertTrue(np.all(arrays[0] > 0))
        np.testing.assert_array_equal(arrays[1], np.zeros(4, dtype=np.float32))
        np.testing.assert_array_equal(arrays[0], again[0])
        self.assertEqual(len(recipe), 2)
        config['inputs'][0]['shape'] = [5]
        with self.assertRaisesRegex(ValueError, 'signature'):
            runtime.input_case(config, code, 0)


class NativeFailureArtifacts(unittest.TestCase):
    def test_outer_crash_can_recover_the_last_native_stage_without_a_worker_return(self):
        from scripts.utils import benchmark_runtime as runtime
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            native = root / 'jit/execution_000002'
            native.mkdir(parents=True)
            (native / 'result.json').write_text(json.dumps(dict(execution_metadata=dict(
                active_phase='invoke_2', phase_timings_ns={'jit': 123}, assigned_cpus=[4, 5]))))
            progress = runtime.native_failure_progress(root)
            self.assertEqual(progress['active_phase'], 'invoke_2')
            self.assertEqual(progress['assigned_cpus'], [4, 5])
            self.assertTrue(progress['diagnostics_path'].endswith('execution_000002/result.json'))
            (native / 'result.json').write_text('partial JSON')
            self.assertIn('diagnostic_error', runtime.native_failure_progress(root))


if __name__ == '__main__':
    unittest.main()
