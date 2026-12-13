"""Execution isolation regressions; tiny children never launch a training run."""

from concurrent.futures import ThreadPoolExecutor
import ast
from contextlib import contextmanager
import importlib.machinery
import importlib.util
import inspect
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class ExecutionProgressContracts(unittest.TestCase):
    def progress_type(self):
        path = ROOT / 'rl_autoschedular/rl_autoschedular_v6/execution.py'
        tree = ast.parse(path.read_text())
        nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                 and node.name in ('_persist_execution_result', '_ExecutionProgress')]
        namespace = dict(os=os, json=json, Path=Path, time=time, contextmanager=contextmanager)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
        self.assertIn('_ExecutionProgress', namespace)
        return namespace['_ExecutionProgress']

    def test_active_phase_is_durable_before_native_work_and_elapsed_time_is_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'result.json'
            result = {}
            progress = self.progress_type()(result, path)
            with progress.stage('lowering'):
                saved = json.loads(path.read_text())
                self.assertEqual(saved['execution_metadata']['active_phase'], 'lowering')
            metadata = json.loads(path.read_text())['execution_metadata']
            self.assertIsNone(metadata['active_phase'])
            self.assertIn('lowering', metadata['completed_phases'])
            self.assertGreaterEqual(metadata['phase_timings_ns']['lowering'], 0)

    def test_python_failure_retains_the_failed_phase(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'result.json'
            progress = self.progress_type()({}, path)
            with self.assertRaisesRegex(RuntimeError, 'lowering failed'):
                with progress.stage('jit'):
                    raise RuntimeError('lowering failed')
            metadata = json.loads(path.read_text())['execution_metadata']
            self.assertEqual(metadata['failed_phase'], 'jit')
            self.assertNotIn('jit', metadata['completed_phases'])


class ExecutionBootstrapContracts(unittest.TestCase):
    def worker_module(self):
        path = ROOT / 'rl_autoschedular/rl_autoschedular_v6/execution_worker.py'
        spec = importlib.util.spec_from_file_location('v6_bootstrap_contract_fixture', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_bootstrap_restores_full_slot_with_unbound_serial_imports(self):
        worker = self.worker_module()
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(worker.os, 'sched_getaffinity', side_effect=[{2}, {2, 4, 6}]), \
                patch.object(worker.os, 'sched_setaffinity') as bind, \
                patch.object(worker.resource, 'setrlimit'), \
                patch.object(worker, 'configure_native_output', return_value=True), \
                patch.dict(os.environ, {'OMP_PROC_BIND': 'close', 'OMP_PLACES': '{2}'}):
            result = {}
            worker.bootstrap_execution(dict(execution_cpus=[2, 4, 6], execution_threads=3),
                                       result, Path(tmp) / 'result.json')
            bind.assert_called_once_with(0, [2, 4, 6])
            self.assertEqual(os.environ['OMP_NUM_THREADS'], '1')
            self.assertEqual(os.environ['OMP_THREAD_LIMIT'], '3')
            self.assertEqual(os.environ['OMP_PROC_BIND'], 'false')
            self.assertNotIn('OMP_PLACES', os.environ)
            self.assertEqual(result['execution_metadata']['bootstrap_assigned_cpus'], [2, 4, 6])

    def test_bootstrap_rejects_a_slot_clipped_by_the_allocation_before_imports(self):
        worker = self.worker_module()
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(worker.os, 'sched_getaffinity', return_value={2}), \
                patch.object(worker.os, 'sched_setaffinity'), \
                patch.object(worker.resource, 'setrlimit'), \
                patch.object(worker, 'configure_native_output') as output:
            with self.assertRaisesRegex(RuntimeError, 'restore|slot'):
                worker.bootstrap_execution(dict(execution_cpus=[2, 4, 6], execution_threads=3),
                                           {}, Path(tmp) / 'result.json')
            output.assert_not_called()

    def test_bootstrap_supplies_repository_paths_without_parent_pythonpath(self):
        worker = self.worker_module()
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(worker.sys, 'path', ['unrelated']), \
                patch.object(worker.resource, 'setrlimit'), \
                patch.object(worker, 'configure_native_output', return_value=True):
            worker.bootstrap_execution({}, {}, Path(tmp) / 'result.json')
            self.assertEqual(worker.sys.path[:2], [str(ROOT), str(ROOT / 'rl_autoschedular')])

    def test_file_path_child_resolves_shared_utils_and_qualified_agent_utils(self):
        worker = self.worker_module()
        agent = ROOT / 'rl_autoschedular/rl_autoschedular_v6'
        finder = importlib.machinery.PathFinder
        # Python places the script directory first when launching the worker by path.
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(worker.sys, 'path', [str(agent), str(ROOT)]), \
                patch.dict(os.environ), \
                patch.object(worker.resource, 'setrlimit'), \
                patch.object(worker, 'configure_native_output', return_value=True):
            worker.bootstrap_execution({}, {}, Path(tmp) / 'result.json')
            shared_utils = finder.find_spec('utils', worker.sys.path)
            self.assertIsNotNone(shared_utils)
            implementation = finder.find_spec('utils.implementation',
                                              shared_utils.submodule_search_locations)
            self.assertIsNotNone(implementation, 'Agent-local utils shadows repository utilities')
            self.assertEqual(Path(implementation.origin), ROOT / 'utils/implementation.py')
            package = finder.find_spec('rl_autoschedular_v6', worker.sys.path)
            self.assertIsNotNone(package)
            agent_utils = finder.find_spec('rl_autoschedular_v6.utils',
                                           package.submodule_search_locations)
            self.assertIsNotNone(agent_utils)
            self.assertEqual(Path(agent_utils.origin), agent / 'utils/__init__.py')

    def test_native_import_occurs_only_after_bootstrap(self):
        worker = self.worker_module()
        seen = []
        def bootstrap(request, result, result_path):
            seen.append('bootstrap')
        def native_import(name):
            seen.append(name)
            class Native:
                @staticmethod
                def _exec_child_worker(code, result, pipeline, **kwargs):
                    result.update(success=True, delta=7)
            return Native
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, contents in [('input.mlir', 'module {}'), ('pipeline.txt', ''),
                                    ('request.json', '{}')]:
                (root / name).write_text(contents)
            with patch.object(worker, 'bootstrap_execution', side_effect=bootstrap), \
                    patch.object(worker.importlib, 'import_module', side_effect=native_import):
                worker.main(['--code-path', str(root / 'input.mlir'),
                    '--pipeline-path', str(root / 'pipeline.txt'), '--result-path', str(root / 'result.json'),
                    '--execution-request-path', str(root / 'request.json')])
        self.assertEqual(seen, ['bootstrap', 'rl_autoschedular_v6.execution'])


@unittest.skipUnless(os.environ.get('LLVM_BUILD_PATH'), 'MLIR environment not sourced')
class V6ExecutionIsolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rl_autoschedular_v6 import execution
        cls.execution = execution

    def run_child(self, source, timeout=3, extra_args=()):
        self.assertTrue(hasattr(self.execution, '_run_execution_process'),
                        'Execution needs a fresh-interpreter subprocess runner')
        with tempfile.TemporaryDirectory(prefix='v6_exec_test_') as tmp:
            result = Path(tmp) / 'result.json'
            command = [sys.executable, '-c', source, str(result), *map(str, extra_args)]
            return self.execution._run_execution_process(command, result, timeout)

    def test_concurrent_children_return_timings_without_multiprocessing(self):
        source = "import json,sys; json.dump({'success':True,'delta':17},open(sys.argv[1],'w'))"
        with patch('multiprocessing.Manager', side_effect=AssertionError('forked manager')), \
                patch('multiprocessing.Process', side_effect=AssertionError('forked process')):
            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(lambda _: self.run_child(source), range(24)))
        self.assertEqual(results, [(17, True, None)] * 24)

    def test_result_does_not_depend_on_stdout_or_import_messages(self):
        result = self.run_child("""
import json, sys
print('Using device: cpu')
print('diagnostic output', file=sys.stderr)
json.dump({'success': True, 'delta': 12.5}, open(sys.argv[1], 'w'))
""")
        self.assertEqual(result, (12.5, True, None))

    def test_nonzero_exit_reports_stderr_and_actual_exit_status(self):
        delta, success, error = self.run_child(
            "import sys; print('LLVM diagnostic',file=sys.stderr); sys.exit(7)")
        self.assertEqual((delta, success), (-1, False))
        self.assertIn('exit code 7', error)
        self.assertIn('LLVM diagnostic', error)
        self.assertIn('elapsed', error)
        self.assertNotIn('timed out', error)

    def test_abort_preserves_both_logs_active_phase_and_supervisor_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = root / 'result.json'
            source = '''
import json, os, resource, signal, sys
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
json.dump({'execution_metadata': {'active_phase': 'invoke_1'}}, open(sys.argv[1], 'w'))
print('native assertion on stdout', flush=True)
print('LLVM abort on stderr', file=sys.stderr, flush=True)
os.kill(os.getpid(), signal.SIGABRT)
'''
            timing = self.execution._run_execution_process(
                [sys.executable, '-c', source, str(result)], result, 3)
            self.assertFalse(timing[1])
            self.assertIn('native assertion on stdout', (root / 'stdout.log').read_text())
            self.assertIn('LLVM abort on stderr', (root / 'stderr.log').read_text())
            self.assertEqual(json.loads(result.read_text())['execution_metadata']['active_phase'], 'invoke_1')
            supervisor = json.loads((root / 'supervisor.json').read_text())
            self.assertEqual(supervisor['process_exitcode'], -signal.SIGABRT)
            self.assertEqual(supervisor['active_phase'], 'invoke_1')

    def test_signal_exit_is_a_crash_and_not_a_timeout(self):
        delta, success, error = self.run_child(
            'import os,signal; os.kill(os.getpid(),signal.SIGTERM)')
        self.assertEqual((delta, success), (-1, False))
        self.assertIn(f'exit code {-signal.SIGTERM}', error)
        self.assertNotIn('timed out', error)

    def test_timeout_is_bounded_and_kills_owned_descendants(self):
        with tempfile.TemporaryDirectory(prefix='v6_exec_descendant_') as tmp:
            pid_path = Path(tmp) / 'descendant.pid'
            started = time.monotonic()
            delta, success, error = self.run_child("""
import pathlib,subprocess,sys,time
child = subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'])
pathlib.Path(sys.argv[2]).write_text(str(child.pid))
time.sleep(30)
""", timeout=0.5, extra_args=(pid_path,))
            self.assertLess(time.monotonic() - started, 3)
            self.assertEqual((delta, success), (-1, False))
            self.assertIn('timed out', error)
            self.assertIn('0.5', error)
            self.assertIn('elapsed', error)
            self.assertTrue(pid_path.exists(), 'The child must actually start before timeout')
            pid = int(pid_path.read_text())
            stat = Path(f'/proc/{pid}/stat')
            # An orphan may remain as an init-owned zombie briefly; it must not run.
            def running():
                try:
                    return stat.read_text().split(') ', 1)[1].split()[0] not in ('Z', 'X', 'x')
                except (FileNotFoundError, ProcessLookupError):
                    return False
            deadline = time.monotonic() + 1
            while running() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertFalse(running())

    def test_invalid_timing_is_rejected(self):
        for delta in (0, -1, float('nan'), float('inf'), True, '12'):
            with self.subTest(delta=delta):
                result = self.run_child(
                    "import json,sys; json.dump({'success':True,'delta':json.loads(sys.argv[2])},open(sys.argv[1],'w'))",
                    extra_args=(json.dumps(delta),))
                self.assertEqual(result[:2], (-1, False))
                self.assertIn('positive finite', result[2])

    def test_worker_failure_retains_primary_error(self):
        result = self.run_child(
            "import json,sys; json.dump({'success':False,'error':'cannot lower operation'},open(sys.argv[1],'w'))")
        self.assertEqual(result[:2], (-1, False))
        self.assertIn('cannot lower operation', result[2])

    def test_missing_or_malformed_result_is_failure(self):
        for source in ('pass', "import sys; open(sys.argv[1],'w').write('{broken')"):
            with self.subTest(source=source):
                result = self.run_child(source)
                self.assertEqual(result[:2], (-1, False))
                self.assertIn('result', result[2])

    def test_direct_mode_is_explicit_and_validates_the_same_timing_contract(self):
        self.assertIn('in_process', inspect.signature(self.execution.Execution.__init__).parameters)
        instance = object.__new__(self.execution.Execution)
        self.execution.Execution.__init__(instance, '', None, in_process=True)
        for delta, expected_success in ((31, True), (0, False), (float('nan'), False)):
            def worker(code, result, pipeline, **kwargs):
                self.assertEqual(code, 'module {}')
                self.assertEqual(pipeline, self.execution._EXEC_PASS_PIPELINE)
                result.update(success=True, delta=delta)
            with self.subTest(delta=delta), patch.object(self.execution, '_exec_child_worker', worker), \
                    patch.object(self.execution, '_run_execution_process', side_effect=AssertionError('nested worker')):
                result = instance._Execution__execute_bufferized_code_wrapper('module {}', 1)
            self.assertEqual(result[1], expected_success)

    def test_default_mode_uses_a_fresh_interpreter_and_no_cli_fallback(self):
        self.assertTrue(hasattr(self.execution, '_run_execution_process'))
        instance = object.__new__(self.execution.Execution)
        self.execution.Execution.__init__(instance, '', None)
        calls = []
        def runner(command, result_path, timeout_s):
            calls.append(command)
            self.assertEqual(command[0], sys.executable)
            self.assertIn('-u', command)
            self.assertTrue(any(str(value).endswith('/execution_worker.py') for value in command))
            self.assertNotIn('-m', command)
            self.assertEqual(timeout_s, 2)
            code_path = Path(command[command.index('--code-path') + 1])
            self.assertEqual(code_path.read_text(), 'module {}')
            return -1, False, 'primary failure'
        with patch.object(self.execution, '_run_execution_process', runner):
            result = instance._Execution__execute_bufferized_code_wrapper('module {}', 2)
        self.assertEqual(result, (-1, False, 'primary failure'))
        self.assertEqual(len(calls), 1, 'A failed primary execution must not launch an incompatible fallback')


if __name__ == '__main__':
    unittest.main()
