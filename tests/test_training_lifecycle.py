"""Exercise entry-point lifecycle helpers without importing native MLIR or launching training."""

import ast
from datetime import timedelta
from pathlib import Path
import os
import signal
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch


ENTRY_POINT = Path(__file__).resolve().parents[1] / 'scripts/train/train.py'


class TrainingLifecycleTests(unittest.TestCase):
    def setUp(self):
        tree = ast.parse(ENTRY_POINT.read_text())
        helpers = [node for node in tree.body
                   if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                   and node.name in {'_atomic_checkpoint', '_training_loop', '_TrainingStop',
                                     '_checkpoint_candidates', '_require_training_completion'}]
        self.messages = []
        self.ns = dict(os=os, signal=signal, tempfile=tempfile, torch=torch,
                       timedelta=timedelta, time=lambda: 0.0,
                       print_info=lambda message, **kwargs: self.messages.append(message))
        exec(compile(ast.Module(body=helpers, type_ignores=[]), str(ENTRY_POINT), 'exec'), self.ns)

    def helper(self, name):
        self.assertIn(name, self.ns, f'{name} lifecycle helper is not implemented')
        return self.ns[name]

    def run_loop(self, root, *, start=1, end=3, collect=None, update=None, stop=None):
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.Adam(model.parameters())
        calls = []
        self.ns['collect_trajectory'] = collect or (lambda data, policy, step: calls.append(step) or [])
        self.ns['ppo_update'] = update or (lambda *args: None)
        self.ns['value_update'] = lambda *args: self.fail('unexpected separate value update')
        cfg = SimpleNamespace(nb_iterations=end, reuse_experience='none', value_epochs=0)
        stop = stop or self.helper('_TrainingStop')()
        completed = self.helper('_training_loop')(
            cfg, model, optimizer, object(), start, SimpleNamespace(models_dir=root), stop)
        return completed, calls

    def test_configured_iterations_include_final_update(self):
        with tempfile.TemporaryDirectory() as root:
            completed, calls = self.run_loop(root)
            self.assertEqual(calls, [1, 2, 3])
            self.assertEqual(completed, 3)
            checkpoint = torch.load(Path(root) / 'model_3.pt', weights_only=False)
            self.assertEqual(checkpoint['step'], 3)
        self.assertTrue(any('Main Loop 1/3' in line for line in self.messages))
        self.assertTrue(any('Main Loop 3/3' in line for line in self.messages))

    def test_completion_requires_the_configured_final_checkpoint_step(self):
        check=self.helper('_require_training_completion')
        check(3,3)
        for completed in (2,4):
            with self.subTest(completed=completed), self.assertRaisesRegex(RuntimeError,'completed step'):
                check(completed,3)

    def test_entrypoint_rejects_incomplete_training_and_closes_workers(self):
        tree=ast.parse(ENTRY_POINT.read_text())
        tail=next(node for node in reversed(tree.body) if isinstance(node,ast.Try))
        closed=[]
        namespace=dict(self.ns, _training_loop=lambda *args:2,
            cfg=SimpleNamespace(nb_iterations=3),model=None,optimizer=None,
            train_data=None,start_step=1,fl=None,stop=None,
            _benchmark_dispatch=SimpleNamespace(close_benchmark_dispatch=lambda:closed.append(True)))
        with self.assertRaisesRegex(RuntimeError,'completed step'):
            exec(compile(ast.Module(body=[tail],type_ignores=[]),str(ENTRY_POINT),'exec'),namespace)
        self.assertEqual(closed,[True])

    def test_failed_final_collection_preserves_checkpoint_and_rejects_completion(self):
        def collect(data,model,step):
            if step==3:raise RuntimeError('lost benchmark worker')
            return []
        with tempfile.TemporaryDirectory() as root:
            completed,_=self.run_loop(root,collect=collect)
            self.assertEqual(completed,2)
            self.assertTrue((Path(root)/'model_2.pt').is_file())
            with self.assertRaisesRegex(RuntimeError,'completed step'):
                self.helper('_require_training_completion')(completed,3)

    def test_resume_eta_uses_only_completed_rounds_in_this_process(self):
        self.ns['time'] = iter(range(20)).__next__
        with tempfile.TemporaryDirectory() as root:
            completed, calls = self.run_loop(root, start=5, end=6)
        self.assertEqual(calls, [5, 6])
        self.assertEqual(completed, 6)
        self.assertTrue(any('remaining 0:00:02' in line for line in self.messages), self.messages)

    def test_stop_during_collection_saves_previous_completed_step(self):
        stop = self.helper('_TrainingStop')()

        def collect(data, model, step):
            stop(signal.SIGTERM, None)
            return []

        self.ns['ppo_update'] = lambda *args: self.fail('must discard untrained rollout')
        with tempfile.TemporaryDirectory() as root:
            completed, _ = self.run_loop(root, start=8, end=10, collect=collect,
                                         update=self.ns['ppo_update'], stop=stop)
            self.assertEqual(completed, 7)
            self.assertEqual(torch.load(Path(root) / 'model_7.pt', weights_only=False)['step'], 7)
            self.assertFalse((Path(root) / 'model_8.pt').exists())

    def test_stop_during_ppo_finishes_current_update_then_checkpoints(self):
        stop = self.helper('_TrainingStop')()
        updates = []

        def update(trajectory, model, optimizer):
            updates.append(1)
            stop(signal.SIGINT, None)

        with tempfile.TemporaryDirectory() as root:
            completed, calls = self.run_loop(root, update=update, stop=stop)
            self.assertEqual(completed, 1)
            self.assertEqual(calls, [1])
            self.assertEqual(updates, [1])
            self.assertEqual(torch.load(Path(root) / 'model_1.pt', weights_only=False)['step'], 1)

    def test_forced_interrupt_during_collection_keeps_previous_policy_checkpointable(self):
        def collect(*args):
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as root:
            completed, _ = self.run_loop(root, start=8, end=10, collect=collect)
            self.assertEqual(completed, 7)
            self.assertEqual(torch.load(Path(root) / 'model_7.pt', weights_only=False)['step'], 7)

    def test_forced_interrupt_during_update_never_saves_partial_policy(self):
        def update(*args):
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as root:
            old_checkpoint = Path(root) / 'model_7.pt'
            old_checkpoint.write_bytes(b'previous safe checkpoint')
            with self.assertRaises(KeyboardInterrupt):
                self.run_loop(root, start=8, end=10, update=update)
            self.assertEqual(list(Path(root).iterdir()), [old_checkpoint])
            self.assertEqual(old_checkpoint.read_bytes(), b'previous safe checkpoint')
        self.assertTrue(any('partial' in line.lower() for line in self.messages))

    def test_runtime_error_during_update_is_not_mislabeled_as_mlir_collection_failure(self):
        def update(*args):
            raise RuntimeError('optimizer failed after a partial update')

        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(RuntimeError, 'optimizer failed'):
                self.run_loop(root, update=update)
            self.assertEqual(list(Path(root).iterdir()), [])

    def test_second_signal_forces_interrupt(self):
        stop = self.helper('_TrainingStop')()
        self.assertFalse(stop.requested)
        stop(signal.SIGTERM, None)
        self.assertTrue(stop.requested)
        with self.assertRaises(KeyboardInterrupt):
            stop(signal.SIGINT, None)

    def test_atomic_checkpoint_contains_model_optimizer_and_completed_step(self):
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.Adam(model.parameters())
        model(torch.ones(1, 1)).sum().backward()
        optimizer.step()
        with tempfile.TemporaryDirectory() as root:
            checkpoint_path = self.helper('_atomic_checkpoint')(model, optimizer, root, 9)
            checkpoint = torch.load(checkpoint_path, weights_only=False)
            self.assertEqual(checkpoint['step'], 9)
            self.assertTrue(checkpoint['optimizer']['state'])
            torch.testing.assert_close(checkpoint['model']['weight'], model.weight)
            self.assertEqual([path.name for path in Path(root).iterdir()], ['model_9.pt'])

    def test_failed_atomic_write_preserves_existing_checkpoint(self):
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.Adam(model.parameters())
        with tempfile.TemporaryDirectory() as root:
            target = Path(root) / 'model_9.pt'
            target.write_bytes(b'existing checkpoint')
            with patch.object(torch, 'save', side_effect=OSError('disk full')):
                with self.assertRaisesRegex(OSError, 'disk full'):
                    self.helper('_atomic_checkpoint')(model, optimizer, root, 9)
            self.assertEqual(target.read_bytes(), b'existing checkpoint')
            self.assertEqual([path.name for path in Path(root).iterdir()], ['model_9.pt'])

    def test_checkpoint_discovery_ignores_temporary_and_unrecognized_files(self):
        with tempfile.TemporaryDirectory() as root:
            for name in ['model_50.pt', 'model_9.pt', 'model_100.pt.tmp',
                         'model_bad.pt', '.model_200.partial.tmp']:
                (Path(root) / name).touch()
            self.assertEqual(self.helper('_checkpoint_candidates')(root),
                             [(9, 'model_9.pt'), (50, 'model_50.pt')])


if __name__ == '__main__':
    unittest.main()
