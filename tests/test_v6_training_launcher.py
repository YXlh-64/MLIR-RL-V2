"""Canonical launch preflight contracts; never launch training in these tests."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class V6TrainingPreflightContracts(unittest.TestCase):
    def setUp(self):
        from scripts.train import preflight
        self.preflight = preflight
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.addCleanup(patch.stopall)
        patch.dict(os.environ, {}, clear=True).start()
        patch.object(preflight, 'ROOT', self.root).start()
        for name in preflight.SANITY_SOURCES:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('source fingerprint fixture')
        self.manifest = self.root / 'train/manifest.json'
        self.manifest.parent.mkdir(parents=True)
        self.manifest.write_text('{"entries": []}')
        self.path = self.root / 'train/config.json'
        self.config = dict(implementation='rl_autoschedular_v6', execution_threads=12,
            require_execution_sanity=True, nb_iterations=75, main_exec_data_file='',
            benchmark_manifest=str(self.manifest), json_file='unused baseline',
            results_dir=str(self.root / 'train/agent'))
        self.path.write_text(json.dumps(self.config))
        self.sanity = self.root / 'sanity'
        self.sanity.mkdir()
        patch.object(preflight, 'cpu_model', return_value='fixture CPU').start()
        patch.object(preflight, 'source_fingerprint', return_value={'agent': 'source'}).start()
        patch.object(preflight, 'compiler_fingerprint', return_value={'libomp': 'binary'}).start()
        patch.object(preflight, 'execution_runtime_fingerprint', return_value={'runtime': 'source'}).start()
        patch.object(preflight, 'allocated_cpus', return_value=list(range(96))).start()
        self.baselines = patch.object(preflight, 'validate_training_baseline', return_value={}).start()
        self.save_sanity()

    def save_sanity(self, **overrides):
        expected = dict(status='verified', execution_threads=12, cpu_model='fixture CPU',
            resource_protocol=self.preflight.RESOURCE_PROTOCOL,
            configuration_sha256=self.preflight.digest(self.path),
            manifest_sha256=self.preflight.digest(self.manifest),
            execution_runtime_sources={'runtime': 'source'}, agent_sources={'agent': 'source'},
            compiler={'libomp': 'binary'}, sanity_sources={name: self.preflight.digest(self.root / name)
                                                         for name in self.preflight.SANITY_SOURCES})
        expected.update(overrides)
        (self.sanity / 'result.json').write_text(json.dumps(expected))

    def validate(self, **kwargs):
        return self.preflight.validate_start(self.path, 'rl_autoschedular_v6', self.sanity, **kwargs)

    def test_matching_sanity_and_configurable_iteration_budget_are_accepted(self):
        result = self.validate(canonical=True)
        self.assertEqual(result['nb_iterations'], 75)
        self.baselines.assert_called_once_with('unused baseline', {'entries': []}, expected_threads=12,
            expected_input_protocol=None, expected_input_seed=None,
            expected_manifest_sha256=self.preflight.digest(self.manifest), check_cpu_model=True)

    def test_dask_driver_uses_worker_cpu_evidence_with_only_four_local_cpus(self):
        self.config.update(execution_backend='dask', dask_benchmark_workers=2)
        self.path.write_text(json.dumps(self.config))
        self.save_sanity(cpu_model='benchmark worker CPU')
        self.baselines.return_value = {'cpu_model': 'benchmark worker CPU'}
        with patch.object(self.preflight, 'allocated_cpus', return_value=list(range(4))) as cpus, \
                patch.object(self.preflight, 'cpu_model', return_value='different GPU host CPU') as host:
            self.assertEqual(self.validate(canonical=True)['execution_backend'], 'dask')
        cpus.assert_not_called()
        host.assert_not_called()
        self.assertFalse(self.baselines.call_args.kwargs['check_cpu_model'])
        self.assertEqual(self.baselines.call_args.kwargs['expected_threads'], 12)

    def test_remote_driver_still_requires_valid_baselines_and_matching_sanity_cpu(self):
        self.config.update(execution_backend='dask', dask_benchmark_workers=2)
        self.path.write_text(json.dumps(self.config))
        self.save_sanity(cpu_model='another worker CPU')
        self.baselines.return_value = {'cpu_model': 'benchmark worker CPU'}
        with self.assertRaisesRegex(RuntimeError, 'cpu_model'):
            self.validate(canonical=True)
        self.baselines.side_effect = ValueError('Baseline compiler changed')
        with self.assertRaisesRegex(ValueError, 'compiler'):
            self.validate(canonical=True)

    def test_local_backend_still_requires_twelve_allocated_physical_cores(self):
        self.config['execution_backend'] = 'local'
        self.path.write_text(json.dumps(self.config))
        self.save_sanity()
        with patch.object(self.preflight, 'allocated_cpus', return_value=list(range(4))), \
                self.assertRaisesRegex(ValueError, '12 physical cores'):
            self.validate(canonical=True)
        self.baselines.assert_not_called()

    def test_unknown_backend_and_missing_remote_hardware_metadata_are_rejected(self):
        self.config['execution_backend'] = 'unknown'
        self.path.write_text(json.dumps(self.config))
        with self.assertRaisesRegex(ValueError, 'execution_backend'):
            self.validate(canonical=True)
        self.config['execution_backend'] = 'dask'
        self.path.write_text(json.dumps(self.config))
        self.save_sanity()
        with self.assertRaisesRegex(ValueError, 'CPU model'):
            self.validate(canonical=True)

    def test_zero_dask_workers_does_not_silently_fall_back_to_local_execution(self):
        self.config.update(execution_backend='dask', dask_benchmark_workers=0)
        self.path.write_text(json.dumps(self.config))
        with self.assertRaisesRegex(ValueError, 'dask_benchmark_workers'):
            self.validate(canonical=True)
        self.baselines.assert_not_called()

    def test_dask_minimum_rejects_invalid_counts_before_resource_validation(self):
        self.baselines.return_value = {'cpu_model': 'fixture CPU'}
        for minimum in (0, True, 1.5, '1.5', 5):
            with self.subTest(minimum=minimum):
                self.config.update(execution_backend='dask', dask_benchmark_workers=4,
                                   dask_benchmark_min_workers=minimum)
                self.path.write_text(json.dumps(self.config))
                self.save_sanity()
                self.baselines.reset_mock()
                with self.assertRaisesRegex(ValueError, 'dask_benchmark_min_workers'):
                    self.validate(canonical=True)
                self.baselines.assert_not_called()

    def test_dask_minimum_accepts_default_and_counts_up_to_target(self):
        self.baselines.return_value = {'cpu_model': 'fixture CPU'}
        for minimum in (None, 1, 2, 4):
            with self.subTest(minimum=minimum):
                self.config.update(execution_backend='dask', dask_benchmark_workers=4)
                self.config.pop('dask_benchmark_min_workers', None)
                if minimum is not None:
                    self.config['dask_benchmark_min_workers'] = minimum
                self.path.write_text(json.dumps(self.config))
                self.save_sanity()
                self.assertEqual(self.validate(canonical=True)['dask_benchmark_workers'], 4)

    def test_stale_resource_compiler_and_configuration_evidence_are_rejected(self):
        for key, value in [('execution_threads', 1), ('cpu_model', 'another CPU'),
                           ('compiler', {'libomp': 'changed'}), ('configuration_sha256', 'old')]:
            with self.subTest(key=key):
                self.save_sanity(**{key: value})
                with self.assertRaisesRegex(RuntimeError, 'sanity|Sanity'):
                    self.validate(canonical=True)

    def test_force_new_and_existing_checkpoints_cannot_bypass_fresh_start(self):
        with patch.dict(os.environ, FORCE_NEW='1'), self.assertRaisesRegex(ValueError, 'FORCE_NEW'):
            self.validate(canonical=True)
        models = Path(self.config['results_dir']) / 'models'
        models.mkdir(parents=True)
        checkpoint = models / 'model_50.pt'
        checkpoint.write_bytes(b'previous experiment')
        with self.assertRaisesRegex(ValueError, 'resume|checkpoint'):
            self.validate(canonical=True)
        self.assertEqual(checkpoint.read_bytes(), b'previous experiment')
        self.assertEqual(self.validate(canonical=True, resume=str(models.parent))['nb_iterations'], 75)

    def test_legacy_explicit_configs_do_not_inherit_canonical_sanity_requirements(self):
        self.config.pop('require_execution_sanity')
        self.config['implementation'] = 'rl_autoschedular_v5'
        self.path.write_text(json.dumps(self.config))
        result = self.preflight.validate_start(self.path, 'rl_autoschedular_v5', self.root / 'absent')
        self.assertEqual(result['implementation'], 'rl_autoschedular_v5')
        self.baselines.assert_not_called()

    def test_training_handoff_replaces_preflight_to_preserve_signal_delivery(self):
        os.environ['CUDA_VISIBLE_DEVICES'] = '0'
        with patch.object(self.preflight.os, 'execv') as replace, \
                patch.object(self.preflight.subprocess, 'run') as supervise:
            self.preflight.run_training()
        replace.assert_called_once_with(self.preflight.sys.executable,
            [self.preflight.sys.executable, str(self.root / 'scripts/train/train.py')])
        supervise.assert_not_called()
        self.assertEqual(os.environ['MLIR_RL_POLICY_DEVICE'], 'cpu')
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')

    def test_entrypoint_sets_config_and_implementation_before_handoff(self):
        with patch.object(self.preflight, 'run_training') as handoff:
            self.preflight.main(['--config', str(self.path), '--implementation', 'rl_autoschedular_v6',
                                 '--sanity-output', str(self.sanity), '--canonical'])
        self.assertEqual(os.environ['CONFIG_FILE_PATH'], str(self.path))
        self.assertEqual(os.environ['AUTOSCHEDULER_IMPL'], 'rl_autoschedular_v6')
        handoff.assert_called_once_with(gpu=True)

    def test_explicit_cpu_override_and_legacy_defaults_do_not_request_cuda(self):
        with patch.object(self.preflight, 'run_training') as handoff:
            self.preflight.main(['--config', str(self.path), '--implementation', 'rl_autoschedular_v6',
                '--sanity-output', str(self.sanity), '--canonical', '--cpu'])
        handoff.assert_called_once_with(gpu=False)
        self.config.pop('require_execution_sanity')
        self.config['implementation'] = 'rl_autoschedular_v5'
        self.path.write_text(json.dumps(self.config))
        with patch.object(self.preflight, 'run_training') as handoff:
            self.preflight.main(['--config', str(self.path), '--implementation', 'rl_autoschedular_v5',
                '--sanity-output', str(self.root / 'absent')])
        handoff.assert_called_once_with(gpu=False)

    def test_unavailable_requested_cuda_cannot_fall_back_or_launch_training(self):
        failure = self.preflight.subprocess.CalledProcessError(1, 'CUDA availability probe')
        with patch.object(self.preflight.subprocess, 'run', side_effect=failure) as probe, \
                patch.object(self.preflight.os, 'execv') as handoff:
            with self.assertRaises(self.preflight.subprocess.CalledProcessError):
                self.preflight.run_training(gpu=True)
        probe.assert_called_once()
        handoff.assert_not_called()
        self.assertEqual(os.environ['MLIR_RL_POLICY_DEVICE'], 'cuda')

    def test_conflicting_gpu_and_cpu_flags_are_rejected_before_handoff(self):
        with patch.object(self.preflight, 'run_training') as handoff:
            with self.assertRaises(SystemExit):
                self.preflight.main(['--config', str(self.path), '--implementation', 'rl_autoschedular_v6',
                    '--sanity-output', str(self.sanity), '--gpu', '--cpu'])
        handoff.assert_not_called()


if __name__ == '__main__':
    unittest.main()
