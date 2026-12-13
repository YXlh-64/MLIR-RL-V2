"""Actual policy placement checks with fake devices; no Torch/CUDA imports."""
import ast
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ENTRY_POINT = Path(__file__).resolve().parents[1] / 'scripts/train/train.py'


class Device:
    def __init__(self, name):
        self.name = name
        self.type = name.split(':')[0]

    def __str__(self):
        return self.name


class Model:
    def __init__(self, *devices):
        self.devices = devices

    def parameters(self):
        return iter(SimpleNamespace(device=Device(name)) for name in self.devices)


class TrainingDeviceContracts(unittest.TestCase):
    def setUp(self):
        tree = ast.parse(ENTRY_POINT.read_text())
        helpers = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                   and node.name in ('_validate_policy_device', '_training_device_metadata')]
        torch = SimpleNamespace(__version__='fixture torch', cuda=SimpleNamespace(
            get_device_name=lambda device: 'fixture A100'))
        self.ns = dict(os=os, torch=torch)
        exec(compile(ast.Module(body=helpers, type_ignores=[]), str(ENTRY_POINT), 'exec'), self.ns)

    def helper(self, name):
        self.assertIn(name, self.ns, f'Missing actual-device guard: {name}')
        return self.ns[name]

    def test_requested_cuda_rejects_cpu_fallback_before_model_construction(self):
        with patch.dict(os.environ, MLIR_RL_POLICY_DEVICE='cuda'):
            with self.assertRaisesRegex(RuntimeError, 'cuda|CUDA'):
                self.helper('_validate_policy_device')(Device('cpu'))

    def test_cuda_policy_requires_every_parameter_on_cuda(self):
        with patch.dict(os.environ, MLIR_RL_POLICY_DEVICE='cuda'):
            self.helper('_validate_policy_device')(Device('cuda'), Model('cuda:0', 'cuda:0'))
            with self.assertRaisesRegex(RuntimeError, 'parameter'):
                self.helper('_validate_policy_device')(Device('cuda'), Model('cuda:0', 'cpu'))

    def test_explicit_cpu_policy_rejects_cuda_parameters(self):
        with patch.dict(os.environ, MLIR_RL_POLICY_DEVICE='cpu'):
            with self.assertRaisesRegex(RuntimeError, 'parameter'):
                self.helper('_validate_policy_device')(Device('cpu'), Model('cuda:0'))

    def test_metadata_reports_actual_device_and_gpu_name(self):
        with patch.dict(os.environ, MLIR_RL_POLICY_DEVICE='cuda', CUDA_VISIBLE_DEVICES='0'):
            metadata = self.helper('_training_device_metadata')(Device('cuda'), Model('cuda:0'))
        self.assertEqual(metadata['requested_policy_device'], 'cuda')
        self.assertEqual(metadata['policy_device'], 'cuda')
        self.assertEqual(metadata['parameter_devices'], ['cuda:0'])
        self.assertEqual(metadata['gpu_name'], 'fixture A100')
        with patch.dict(os.environ, MLIR_RL_POLICY_DEVICE='cpu'):
            metadata = self.helper('_training_device_metadata')(Device('cpu'), Model('cpu'))
        self.assertIsNone(metadata['gpu_name'])


if __name__ == '__main__':
    unittest.main()
