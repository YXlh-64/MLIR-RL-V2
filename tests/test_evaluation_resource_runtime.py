"""Prepared source-contract regressions; not executed during implementation."""

import json
import os
from pathlib import Path
from contextlib import contextmanager
from dataclasses import dataclass
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.utils import benchmark_backends as backends
from scripts.utils import benchmark_runtime as runtime


class EvaluationResourceContracts(unittest.TestCase):
    def task(self, directory, mode='measure', threads=12, cpus=None):
        return dict(mode=mode, cpus=list(range(threads)) if cpus is None else cpus,
                    out=str(Path(directory) / mode),
                    config=dict(seed=42, run=str(directory), threads=threads))

    def test_measured_budget_must_equal_the_assigned_cpu_slot(self):
        with tempfile.TemporaryDirectory() as directory:
            task = self.task(directory, cpus=[0])
            with self.assertRaisesRegex(ValueError, 'budget|slot'):
                runtime.validate_worker_resources(task, 1)
            task['cpus'] = list(range(12))
            self.assertEqual(runtime.validate_worker_resources(task, 12), 12)
            task['cpus'][-1] = 0
            with self.assertRaisesRegex(ValueError, 'distinct'):
                runtime.validate_worker_resources(task, 12)

    def test_checkpoint_and_inference_can_use_a_serial_policy_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            for mode in ('checkpoint', 'schedule', 'prepare'):
                task = self.task(directory, mode=mode, cpus=[0])
                self.assertEqual(runtime.validate_worker_resources(task, 1), 1)

    def test_launch_rejects_resource_mismatch_before_creating_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            task = self.task(directory, cpus=[0])
            with patch.object(runtime.subprocess, 'Popen') as spawn:
                with self.assertRaises(ValueError):
                    runtime.launch(task, '/unused/python', 10, 1)
            spawn.assert_not_called()
            self.assertFalse(Path(task['out']).exists())

    def test_fresh_worker_environment_cannot_inherit_training_cache_or_eval_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            task = self.task(directory)
            inherited = dict(
                MLIR_RL_EXECUTION_CACHE_CONTEXT='old single-thread cache',
                MLIR_RL_EXECUTION_THREADS='1', EVAL='1', EVAL_DIR='/old/models',
                EVAL_FORCE='1', EVAL_CHECKPOINT='previous.pt',
                OMP_THREAD_LIMIT='1', KMP_AFFINITY='disabled',
            )
            with patch.dict(os.environ, inherited), \
                    patch.object(runtime.subprocess, 'Popen', side_effect=OSError('no child')) as spawn:
                saved = runtime.launch(task, '/unused/python', 10, 12)
            env = spawn.call_args.kwargs['env']
            for key in inherited:
                if key not in ('OMP_THREAD_LIMIT',):
                    self.assertNotIn(key, env)
            self.assertEqual(env['OMP_NUM_THREADS'], '12')
            self.assertEqual(env['OMP_THREAD_LIMIT'], '12')
            self.assertEqual(env['OMP_PLACES'], ','.join('{' + str(i) + '}' for i in range(12)))
            self.assertEqual(saved['status'], 'unavailable')

    def test_inference_config_ignores_external_timings_without_editing_original(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / 'original.json'
            source = dict(main_exec_data_file='/old/cache.json', dask_node_count=16,
                          results_dir='/old/results', transformer_d_model=64,
                          implementation='rl_autoschedular_v6')
            original.write_text(json.dumps(source))
            config = dict(policy_config_path=str(original), run=str(root))
            with patch.dict(os.environ, {}, clear=False):
                isolated = runtime.inference_policy_config(config, root / 'schedule')
            saved = json.loads(isolated.read_text())
            self.assertEqual(json.loads(original.read_text()), source)
            self.assertEqual(saved['main_exec_data_file'], '')
            self.assertEqual(saved['dask_node_count'], 0)
            self.assertEqual(saved['transformer_d_model'], 64)
            self.assertNotEqual(saved['results_dir'], source['results_dir'])


class LLVMInitializationContracts(unittest.TestCase):
    def test_restores_complete_slot_before_initializing_the_llvm_runtime(self):
        calls = []
        cpus = list(range(12))
        fake = SimpleNamespace(
            omp_set_dynamic=lambda value: calls.append(('dynamic', value)),
            omp_set_num_threads=lambda value: calls.append(('threads', value)),
            omp_get_num_places=lambda: 12,
            omp_get_place_num_procs=lambda _place: 1,
            omp_get_place_proc_ids=lambda place, ids: ids.__setitem__(0, place),
            omp_get_max_threads=lambda: 12,
        )
        with patch.dict(os.environ, MLIR_SHARED_LIBS='/fake/libomp.so',
                        OMP_NUM_THREADS='1', OMP_THREAD_LIMIT='1'), \
                patch.object(backends.os, 'sched_getaffinity', return_value={0}), \
                patch.object(backends.os, 'sched_setaffinity',
                             side_effect=lambda _pid, mask: calls.append(('affinity', mask))), \
                patch.object(backends.ctypes, 'CDLL',
                             side_effect=lambda _path: calls.append(('load', None)) or fake):
            result = backends.initialize_mlir_openmp(cpus, 12)
            self.assertEqual(os.environ['OMP_THREAD_LIMIT'], '12')
            self.assertEqual(os.environ['OMP_NUM_THREADS'], '12')
        self.assertEqual(calls[:2], [('affinity', cpus), ('load', None)])
        self.assertEqual(result['assigned_cpus'], cpus)
        self.assertEqual(result['places'], [[cpu] for cpu in cpus])
        self.assertEqual(result['max_threads'], 12)


class CheckpointInferenceContracts(unittest.TestCase):
    def test_strict_greedy_inference_processes_every_operation_without_execution_cache(self):
        """Exercise scheduling control flow with substituted policy/native boundaries."""
        @dataclass
        class Operation:
            producers: list
            operation_name: str = 'linalg.generic'

        class Context:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        class Action:
            ready = True
            parameters = None
            extras = {}

            def __init__(self, tag):
                self.operation_tag = tag

            def __str__(self):
                return 'NT()'

        calls = []
        in_inference = [False]

        @contextmanager
        def inference_mode():
            in_inference[0] = True
            try:
                yield
            finally:
                in_inference[0] = False

        class Model:
            def cpu(self):
                return self

            def eval(self):
                calls.append('eval')
                return self

            def load_state_dict(self, weights, strict):
                calls.append(('weights', weights, strict))

            def sample(self, observation, greedy):
                self_outer.assertTrue(in_inference[0])
                self_outer.assertTrue(greedy)
                calls.append(('sample', observation.operation_tag))
                return [SimpleNamespace(cpu=lambda: 0)], None, None

        class Env:
            def __init__(self):
                self.history = []

            def state(self, tag):
                return SimpleNamespace(operation_tag=tag, producer_tag=None,
                    producer_operand_idx=None, terminal=False,
                    transformation_history=self.history)

            def reset(self, _features, _index):
                return self.state('consumer')

            def step(self, state, action):
                self.history.insert(0, [action])
                state.terminal = True
                return state

            def get_next_op_state(self, state):
                return self.state('producer') if state.operation_tag == 'consumer' else None

        features = SimpleNamespace(code='module {}', operation_tags=['producer', 'consumer'],
            operations={'producer': Operation([]), 'consumer': Operation([('producer', 0)])})
        modules = dict(
            state=SimpleNamespace(extract_bench_features_from_code=lambda *_args: features),
            model=SimpleNamespace(HiearchyModel=Model),
            observation=SimpleNamespace(Observation=SimpleNamespace(from_state=lambda state: state)),
            env=SimpleNamespace(Env=Env),
            actions=SimpleNamespace(ActionSpace=SimpleNamespace(
                action_by_index=lambda _index, state: Action(state.operation_tag))),
        )
        torch = SimpleNamespace(
            set_num_threads=lambda count: calls.append(('threads', count)),
            get_num_threads=lambda: 1, manual_seed=lambda _seed: None,
            load=lambda *_args, **_kwargs: {'model': {'marker': 'checkpoint'}},
            inference_mode=inference_mode,
        )

        def apply_actions(state, _module, _out, _progress, applied):
            calls.append(('applied_histories', len(state.transformation_history)))
            for sequence in state.transformation_history:
                applied.extend(dict(status='applied', application_ns=1) for _ in sequence)

        self_outer = self
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'policy.json'
            source.write_text(json.dumps(dict(main_exec_data_file='/old/cache.json')))
            checkpoint = root / 'checkpoint.pt'
            checkpoint.write_bytes(b'substituted checkpoint reader')
            (root / 'prepared.mlir').write_text('module {}')
            output = root / 'schedule'
            progress = runtime.Progress(output)
            config = dict(run=str(root), policy_config_path=str(source), seed=42,
                          name='block', checkpoint=str(checkpoint), max_steps=10, cpus=[0])
            mlir_ir = SimpleNamespace(Context=Context,
                                      Module=SimpleNamespace(parse=lambda _code: 'module {}'))
            with patch.dict(sys.modules, {'torch': torch, 'mlir': SimpleNamespace(ir=mlir_ir),
                                         'mlir.ir': mlir_ir}), \
                    patch.object(runtime, 'agent_module', side_effect=lambda _config, name: modules[name]), \
                    patch.object(runtime, 'apply_actions', side_effect=apply_actions), \
                    patch.object(backends, 'ir_inventory', return_value={}), \
                    patch.dict(os.environ, {}, clear=False):
                runtime.schedule(config, output, progress)
            self.assertIn(('weights', {'marker': 'checkpoint'}, True), calls)
            self.assertEqual([call for call in calls if isinstance(call, tuple) and call[0] == 'sample'],
                             [('sample', 'consumer'), ('sample', 'producer')])
            self.assertIn(('applied_histories', 2), calls)
            self.assertEqual(progress.result['operation_histories'], 2)
            self.assertTrue(progress.result['all_operations_processed'])
            self.assertFalse(progress.result['timing_cache'])
            self.assertEqual(progress.result['status'], 'scheduled')


if __name__ == '__main__':
    unittest.main()
