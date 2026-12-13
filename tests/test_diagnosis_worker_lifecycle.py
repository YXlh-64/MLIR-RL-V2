"""Real subprocess regressions for the shared isolated benchmark launcher."""

import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'diagnosis_worker_lifecycle', ROOT / 'scripts/utils/benchmark_runtime.py')
diagnosis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnosis)


WORKER = '''
import json, os, pathlib, subprocess, sys, time
task = json.load(sys.stdin)
out = pathlib.Path(task['out'])
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(90)'],
                         stdin=subprocess.DEVNULL)
(out / 'descendant.pid').write_text(str(child.pid))
result = dict(status=task['worker_status'], last_stage='test_kernel',
              reason=task['worker_reason'])
(out / 'result.json').write_text(json.dumps(result))
if task.get('linger'):
    time.sleep(90)
sys.exit(task.get('exitcode', 0))
'''


def running(pid):
    try:
        # Zombies and tasks in Linux's transient dead (X) state cannot execute.
        # Reaping an orphan belongs to its new parent; the launcher reaps its
        # directly owned worker. /proc can expose Z -> X -> absent across reads.
        return Path(f'/proc/{pid}/stat').read_text().split(') ', 1)[1].split()[0] not in ('Z', 'X')
    except (FileNotFoundError, ProcessLookupError):
        return False


class DiagnosisWorkerLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.script = self.root / 'tiny_worker.py'
        self.script.write_text(WORKER)
        self.out = self.root / 'output'
        self.task = dict(out=str(self.out), cpus=[min(os.sched_getaffinity(0))],
                         config=dict(seed=42, run=str(self.root), worker_script=str(self.script)),
                         worker_status='measured', worker_reason='native timing completed')

    def tearDown(self):
        # The failing RED run must not leave its deliberately lingering child.
        path = self.out / 'descendant.pid'
        if path.exists():
            try:
                os.kill(int(path.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.temporary.cleanup()

    def assert_descendant_stopped(self):
        pid = int((self.out / 'descendant.pid').read_text())
        deadline = time.monotonic() + 2
        while running(pid) and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertFalse(running(pid), 'owned worker descendant is still executing')

    def test_dead_task_state_after_zombie_reaping_is_not_running(self):
        # Linux can expose Z -> X -> absent between consecutive /proc reads.
        with patch.object(Path, 'read_text', return_value='123 (python) X 1 123 123'):
            self.assertFalse(running(123))

    def test_task_disappearing_during_proc_read_is_not_running(self):
        with patch.object(Path, 'read_text', side_effect=ProcessLookupError('task reaped')):
            self.assertFalse(running(123))

    def test_successful_worker_cleans_up_descendant_after_normal_exit(self):
        result = diagnosis.launch(self.task, sys.executable, 5, 1)
        self.assert_descendant_stopped()
        self.assertEqual(result['status'], 'measured')
        self.assertEqual(result['process_exitcode'], 0)
        self.assertGreater(result['process_wall_ns'], 0)

    def test_crashed_worker_cleans_up_descendant_and_preserves_primary_error(self):
        self.task.update(exitcode=7, worker_status='error', worker_reason='JIT crashed in the kernel')
        result = diagnosis.launch(self.task, sys.executable, 5, 1)
        self.assert_descendant_stopped()
        self.assertEqual(result['status'], 'error')
        self.assertEqual(result['reason'], 'JIT crashed in the kernel')
        self.assertEqual(result['process_exitcode'], 7)

    def test_nonzero_exit_invalidates_success_while_retaining_worker_diagnostics(self):
        self.task.update(exitcode=7)
        result = diagnosis.launch(self.task, sys.executable, 5, 1)
        self.assertEqual(result['status'], 'error')
        self.assertEqual(result['worker_status'], 'measured')
        self.assertEqual(result['worker_reason'], 'native timing completed')
        self.assertEqual(result['process_exitcode'], 7)

    def test_timeout_kills_whole_group_and_records_actual_elapsed_time(self):
        self.task.update(linger=True, worker_status='running', worker_reason='inside native kernel')
        started = time.monotonic()
        result = diagnosis.launch(self.task, sys.executable, .3, 1)
        self.assertLess(time.monotonic() - started, 3)
        self.assert_descendant_stopped()
        self.assertEqual(result['status'], 'timeout')
        self.assertEqual(result['timeout_seconds'], .3)
        self.assertEqual(result['process_exitcode'], -signal.SIGKILL)
        self.assertGreaterEqual(result['process_wall_ns'] / 1e9, .3)
        self.assertEqual(result['worker_reason'], 'inside native kernel')

    def test_keyboard_interrupt_cleans_group_and_records_interrupted_result(self):
        self.task.update(linger=True, worker_status='running', worker_reason='inside native kernel')
        original = diagnosis.subprocess.Popen.communicate

        def interrupted_communication(process, *args, **kwargs):
            try:
                original(process, *args, **dict(kwargs, timeout=.3))
            except diagnosis.subprocess.TimeoutExpired:
                raise KeyboardInterrupt('test interrupt')

        with patch.object(diagnosis.subprocess.Popen, 'communicate', interrupted_communication):
            with self.assertRaises(KeyboardInterrupt):
                diagnosis.launch(self.task, sys.executable, 5, 1)
        self.assert_descendant_stopped()
        result = json.loads((self.out / 'result.json').read_text())
        self.assertEqual(result['status'], 'interrupted')
        self.assertEqual(result['process_exitcode'], -signal.SIGKILL)
        self.assertGreater(result['process_wall_ns'], 0)
        self.assertEqual(result['worker_reason'], 'inside native kernel')

    def test_launch_explicitly_closes_unrelated_file_descriptors(self):
        original = diagnosis.subprocess.Popen
        with patch.object(diagnosis.subprocess, 'Popen', wraps=original) as spawn:
            diagnosis.launch(self.task, sys.executable, 5, 1)
        self.assertTrue(spawn.call_args.kwargs.get('close_fds'))
        self.assertTrue(spawn.call_args.kwargs.get('start_new_session'))

    def test_unavailable_interpreter_records_wall_time_and_no_exitcode(self):
        result = diagnosis.launch(self.task, '/nonexistent/python', 5, 1)
        self.assertEqual(result['status'], 'unavailable')
        self.assertIsNone(result['process_exitcode'])
        self.assertGreater(result['process_wall_ns'], 0)

    def test_timeout_must_be_finite_and_positive_before_worker_launch(self):
        for timeout in [0, -1, math.inf, math.nan]:
            with self.subTest(timeout=timeout):
                with self.assertRaises(ValueError):
                    diagnosis.launch(self.task, sys.executable, timeout, 1)


if __name__ == '__main__':
    unittest.main()
