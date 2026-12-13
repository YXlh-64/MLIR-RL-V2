"""CPU-only Dask transport contracts; all cluster/process launchers are mocked."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_multithreaded_execution import resource_metadata


class FakeCluster:
    def __init__(self):
        self.closed = 0
        self.scaled = None

    def scale(self, *, jobs):
        self.scaled = jobs

    def close(self):
        self.closed += 1


class FakeClient:
    def __init__(self, worker_count=2):
        self.workers = {f'worker-{chr(ord("a") + index)}': {} for index in range(worker_count)}
        self.submissions = []
        self.batches = []
        self.closed = 0
        self.cancelled = []
        self.waits = []
        self.validations = []
        self.scheduler = SimpleNamespace(identity=self.identity)

    def identity(self, n_workers=-1):
        return {'n_workers': len(self.workers), 'workers': dict(self.workers)}

    def sync(self, function, *args, **kwargs):
        return function(*args, **kwargs)

    def wait_for_workers(self, count, timeout):
        self.waits.append((count, timeout))
        if len(self.workers) < count:
            raise TimeoutError('Not enough workers are available')

    def scheduler_info(self, n_workers=-1):
        return {'workers': self.workers}

    def run(self, function, *args, **kwargs):
        from scripts.train import dask_benchmarks
        config = args[0]
        cpus = config['dask_benchmark_cpus_per_worker']
        selected = kwargs.get('workers', self.workers)
        self.validations.append(list(selected))
        return {name: dict(address=name, hostname=f'cpu-{name}', slurm_job_id=f'job-{name}',
                          cpus=list(range(cpus)), cpu_slots=cpus // config['execution_threads'],
                          memory_budget_bytes=(config['dask_benchmark_memory_gib'] - 8) * 1024**3,
                          transport_source_sha256=dask_benchmarks.digest(dask_benchmarks.__file__))
                for name in selected}

    def submit(self, function, tasks, *args, **kwargs):
        self.submissions.append(kwargs)
        self.batches.append([row['index'] for row in tasks])
        results = [dict(index=row['index'], result=dict(status='measured', value=row['index']))
                   for row in reversed(tasks)]
        return SimpleNamespace(done=lambda: True, result=lambda: results)

    def cancel(self, futures, **kwargs):
        self.cancelled.extend(futures)

    def close(self):
        self.closed += 1


class DaskBenchmarkContracts(unittest.TestCase):
    def setUp(self):
        from scripts.train import dask_benchmarks
        from scripts.utils.benchmark_cache import build_cache_context
        self.module = dask_benchmarks
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.manifest = self.root / 'manifest.json'
        self.entries = [dict(id='a', estimated_memory_bytes=1024),
                        dict(id='b', estimated_memory_bytes=2048)]
        self.manifest.write_text(json.dumps(dict(entries=self.entries)))
        self.config = dict(implementation='rl_autoschedular_v6', execution_threads=12,
            seed=42, json_file='baseline.json', dask_benchmark_workers=2,
            dask_benchmark_cpus_per_worker=96, dask_benchmark_memory_gib=256)
        self.metadata = resource_metadata(12)
        self.context = build_cache_context(self.metadata, 12)
        self.cluster, self.client = FakeCluster(), FakeClient()
        self.addCleanup(patch.stopall)
        patch.object(dask_benchmarks, '_WORKER_STATE', {}).start()

    def tasks(self, count=4):
        return [dict(index=i, estimated_bytes=(1024 if i % 2 == 0 else 2048) + 512 * 1024**2,
            task=dict(out=str(self.root / str(i)), cpus=[],
            execution_threads=12, cache_context=self.context, sequence=[], cached_timings={},
            benchmark=dict(name='a' if i % 2 == 0 else 'b', input_specs=None),
            config=dict(implementation='rl_autoschedular_v6', execution_threads=12, seed=42)))
                for i in range(count)]

    def pool(self):
        return self.module.DaskBenchmarkPool(self.config, self.manifest, self.context, self.root / 'pool')

    def worker_patches(self, cpus=96, memory_gib=256):
        return (patch.object(self.module, 'validate_training_baseline', return_value=self.metadata),
                patch.object(self.module, 'allocated_cpus', return_value=list(range(cpus))),
                patch.object(self.module, 'memory_budget', return_value=(memory_gib - 8) * 1024**3),
                patch.object(self.module, 'cpu_model', return_value=self.metadata['cpu_model']),
                patch.dict(os.environ, SLURM_JOB_ID='worker-job', SLURM_CPUS_PER_TASK=str(cpus)))

    def small_worker_profile(self):
        self.config.update(dask_benchmark_workers=8, dask_benchmark_cpus_per_worker=24,
                           dask_benchmark_memory_gib=96)

    def test_twenty_four_core_worker_job_keeps_one_dask_control_thread(self):
        self.small_worker_profile()
        options = self.module.cluster_options(self.config, self.root)
        self.assertEqual((options['cores'], options['processes'], options['job_cpu']), (1, 1, 24))
        self.assertEqual((options['memory'], options['job_mem']), ('96GiB', '96G'))
        self.assertIn('--nodes=1', options['job_extra_directives'])
        self.assertIn('--hint=nomultithread', options['job_extra_directives'])

    def test_twenty_four_core_worker_admits_two_disjoint_twelve_core_executions(self):
        self.small_worker_profile()
        patches = self.worker_patches(cpus=24, memory_gib=96)
        with patches[0], patches[1], patches[2], patches[3], patches[4], \
                patch.object(self.module.runtime, 'launch', return_value={'status': 'measured'}) as launch:
            report = self.module.validate_node(self.config, str(self.manifest), self.context)
            results = self.module.run_node_batch(self.tasks(2), self.config, str(self.manifest), self.context)
        self.assertEqual(report['cpu_slots'], 2)
        self.assertEqual(report['memory_budget_bytes'], 88 * 1024**3)
        self.assertEqual([row['index'] for row in results], [0, 1])
        self.assertEqual(launch.call_count, 2)
        slots = [set(call.args[0]['cpus']) for call in launch.call_args_list]
        self.assertEqual([len(slot) for slot in slots], [12, 12])
        self.assertFalse(slots[0] & slots[1])
        self.assertEqual(slots[0] | slots[1], set(range(24)))
        for call in launch.call_args_list:
            self.assertEqual(call.args[3], 12)

    def test_eight_workers_preserve_sixty_four_results_and_pin_eight_batches(self):
        self.small_worker_profile()
        self.client = FakeClient(worker_count=8)
        with patch.object(self.module, 'create_cluster', return_value=self.cluster), \
                patch.object(self.module, 'create_client', return_value=self.client):
            pool = self.pool()
            reports = pool.start()
            results = pool.map(self.tasks(64))
            pool.close()
        self.assertEqual(self.cluster.scaled, 8)
        self.assertEqual(len(reports), 8)
        self.assertTrue(all(report['cpu_slots'] == 2 for report in reports))
        self.assertEqual([row['value'] for row in results], list(range(64)))
        self.assertEqual(self.client.batches, [list(range(index, 64, 8)) for index in range(8)])
        self.assertEqual(len(self.client.submissions), 8)
        self.assertEqual({submission['workers'][0] for submission in self.client.submissions},
                         set(self.client.workers))
        for submission in self.client.submissions:
            self.assertFalse(submission['allow_other_workers'])
            self.assertEqual(submission['resources'], {'benchmark_batch': 1})

    def test_worker_job_reserves_ninety_six_cpus_but_has_one_dask_control_thread(self):
        with patch.dict(os.environ, SLURM_JOB_ACCOUNT='default'):
            options = self.module.cluster_options(self.config, self.root)
        self.assertEqual((options['cores'], options['processes'], options['job_cpu']), (1, 1, 96))
        self.assertEqual((options['queue'], options['job_mem']), ('compute', '256G'))
        self.assertFalse(options['nanny'])
        self.assertEqual(options['account'], 'default')
        self.assertIn('--resources', options['worker_extra_args'])
        self.assertIn('benchmark_batch=1', options['worker_extra_args'])
        self.assertIn('--qos=medium', options['job_extra_directives'])
        self.assertTrue(any('CUDA_VISIBLE_DEVICES' in line for line in options['job_script_prologue']))

    def test_bound_job_wraps_the_worker_command_in_srun(self):
        class Job:
            def __init__(self, **kwargs):
                self._command_template = 'python -m distributed.cli.dask_worker scheduler'
        worker = self.module.bound_job_class(Job)()
        self.assertTrue(worker._command_template.startswith('srun --cpu-bind=cores '))

    def test_bound_job_forwards_the_positional_scheduler_address(self):
        class Job:
            def __init__(self, scheduler, *, name):
                self.scheduler, self.name = scheduler, name
                self._command_template = f'python worker.py {scheduler}'
        worker = self.module.bound_job_class(Job)('tcp://scheduler:8786', name='worker')
        self.assertEqual(worker.scheduler, 'tcp://scheduler:8786')
        self.assertEqual(worker.name, 'worker')
        self.assertTrue(worker._command_template.startswith('srun --cpu-bind=cores '))

    def test_installed_jobqueue_dummy_job_renders_without_scheduler_or_submission(self):
        try:
            from dask_jobqueue.core import JobQueueCluster
            from dask_jobqueue.slurm import SLURMJob
        except ImportError:
            self.skipTest('dask-jobqueue is not installed')
        config = dict(self.config, dask_benchmark_cpus_per_worker=24,
                      dask_benchmark_memory_gib=96)
        options = self.module.cluster_options(config, self.root)
        options.pop('scheduler_options')
        options.pop('log_directory')  # Rendering must not create real log directories.
        fixture = SimpleNamespace(job_cls=self.module.bound_job_class(SLURMJob),
                                  _job_kwargs=options)
        with patch('subprocess.Popen') as process, patch('subprocess.run') as run:
            job = JobQueueCluster._dummy_job.fget(fixture)
            script = job.job_script()
        process.assert_not_called()
        run.assert_not_called()
        self.assertIn('#SBATCH --cpus-per-task=24', script)
        self.assertIn('#SBATCH --mem=96G', script)
        self.assertIn('srun --cpu-bind=cores ', script)
        self.assertIn('--nthreads 1', script)
        self.assertIn('--no-nanny', script)

    def test_map_preserves_original_index_order_and_pins_one_batch_per_worker(self):
        with patch.object(self.module, 'create_cluster', return_value=self.cluster), \
                patch.object(self.module, 'create_client', return_value=self.client):
            pool = self.pool()
            self.assertEqual(len(pool.start()), 2)
            results = pool.map(list(reversed(self.tasks())))
            pool.close()
            pool.close()
        self.assertEqual([row['value'] for row in results], [0, 1, 2, 3])
        self.assertEqual(self.cluster.scaled, 2)
        self.assertEqual(self.cluster.closed, 1)
        self.assertEqual(self.client.closed, 1)
        self.assertEqual(len(self.client.submissions), 2)
        for submission in self.client.submissions:
            self.assertEqual(submission['resources'], {'benchmark_batch': 1})
            self.assertFalse(submission['allow_other_workers'])
            self.assertEqual(submission['retries'], 0)

    def test_failed_worker_validation_closes_only_this_owned_cluster(self):
        self.client.run = lambda *args, **kwargs: (_ for _ in ()).throw(ValueError('CPU model differs'))
        with patch.object(self.module, 'create_cluster', return_value=self.cluster), \
                patch.object(self.module, 'create_client', return_value=self.client):
            with self.assertRaisesRegex(ValueError, 'CPU model'):
                self.pool().start()
        self.assertEqual(self.cluster.closed, 1)
        self.assertEqual(self.client.closed, 1)

    def test_progress_uses_heartbeat_without_delaying_worker_loss_polling(self):
        clock, reports, sleeps = [0.0], [], []
        def sleep(duration):
            sleeps.append(duration)
            clock[0] += duration
        def submit(function, tasks, *args, **kwargs):
            return SimpleNamespace(done=lambda: clock[0] >= 12,
                result=lambda: [dict(index=row['index'], result=dict(value=row['index']))
                                for row in tasks])
        with patch.object(self.module, 'create_cluster', return_value=self.cluster), \
                patch.object(self.module, 'create_client', return_value=self.client):
            pool = self.pool()
            pool.start()
            self.client.submit = submit
            with patch.object(self.module.time, 'monotonic', side_effect=lambda: clock[0]), \
                    patch.object(self.module.time, 'sleep', side_effect=sleep):
                pool.map(self.tasks(), progress=lambda *args: reports.append((clock[0], args)))
            pool.close()
        self.assertEqual([when for when, _ in reports], [10.0, 12.0])
        self.assertEqual(reports[-1][1][0], 4)
        self.assertEqual(sleeps, [1] * 12)

    def test_worker_rejects_less_memory_than_configured_even_when_workloads_fit(self):
        patches = self.worker_patches()
        with patches[0], patches[1], patches[2], patches[3], patches[4], \
                patch.object(self.module, 'memory_budget', return_value=120 * 1024**3), \
                patch.object(self.module.runtime, 'launch') as launch:
            with self.assertRaisesRegex(ValueError, 'memory|RAM'):
                self.module.run_node_batch(self.tasks(1), self.config, str(self.manifest), self.context)
        launch.assert_not_called()

    def test_worker_rejects_output_path_in_protected_dataset_before_writing(self):
        patches = self.worker_patches()
        tasks = self.tasks(1)
        tasks[0]['task']['out'] = str(self.module.ROOT / 'data' / 'forbidden-dask-output')
        with patches[0], patches[1], patches[2], patches[3], patches[4], \
                patch.object(self.module, 'write_json') as write, \
                patch.object(self.module.runtime, 'launch') as launch:
            with self.assertRaisesRegex(ValueError, 'data/|dataset'):
                self.module.run_node_batch(tasks, self.config, str(self.manifest), self.context)
        write.assert_not_called()
        launch.assert_not_called()

    def test_remote_batch_uses_shared_cpu_and_memory_admission_before_native_launch(self):
        patches = self.worker_patches()
        with patches[0], patches[1], patches[2], patches[3], patches[4], \
                patch.object(self.module.runtime, 'launch', return_value={'status': 'measured'}) as launch:
            results = self.module.run_node_batch(self.tasks(2), self.config, str(self.manifest), self.context)
        self.assertEqual([row['index'] for row in results], [0, 1])
        self.assertEqual(launch.call_count, 2)
        for call in launch.call_args_list:
            task = call.args[0]
            self.assertEqual(len(task['cpus']), 12)
            self.assertEqual(len(set(task['cpus'])), 12)
            self.assertEqual(call.args[3], 12)
            request = json.loads((Path(task['out']) / 'request.json').read_text())
            saved = json.loads((Path(task['out']) / 'result.json').read_text())
            self.assertEqual(request['cpus'], task['cpus'])
            self.assertEqual(saved['assigned_cpus'], task['cpus'])
            self.assertEqual(saved['execution_worker']['slurm_job_id'], 'worker-job')

    def test_mismatching_worker_contract_never_launches_benchmarks(self):
        patches = self.worker_patches()
        changed = dict(self.context, cpu_model='wrong CPU')
        with patches[0], patches[1], patches[2], patches[3], patches[4], \
                patch.object(self.module.runtime, 'launch') as launch:
            with self.assertRaisesRegex(ValueError, 'context|contract'):
                self.module.run_node_batch(self.tasks(1), self.config, str(self.manifest), changed)
        launch.assert_not_called()

    def test_lost_pinned_worker_is_infrastructure_failure_not_policy_failure(self):
        with patch.object(self.module, 'create_cluster', return_value=self.cluster), \
                patch.object(self.module, 'create_client', return_value=self.client):
            pool = self.pool()
            pool.start()
            self.client.submit = lambda *args, **kwargs: SimpleNamespace(done=lambda: False)
            with patch.object(self.module.time, 'sleep',
                              side_effect=lambda _: self.client.workers.pop('worker-a')):
                with self.assertRaisesRegex(self.module.BenchmarkInfrastructureError, 'worker|Worker'):
                    pool.map(self.tasks())
        self.assertTrue(self.client.cancelled)
        self.assertEqual(self.cluster.closed, 1)

    def test_worker_lost_between_rollouts_is_rejected_before_dispatch(self):
        with patch.object(self.module, 'create_cluster', return_value=self.cluster), \
                patch.object(self.module, 'create_client', return_value=self.client):
            pool = self.pool()
            pool.start()
            self.client.workers.pop('worker-a')
            with self.assertRaisesRegex(self.module.BenchmarkInfrastructureError, 'disappeared'):
                pool.map(self.tasks())
        self.assertEqual(self.client.submissions, [])
        self.assertEqual(self.cluster.closed, 1)

    def test_start_ignores_count_only_scheduler_info_cache(self):
        # Dask's periodic refresh can overwrite the shared cache with no details.
        with patch.object(self.client, 'scheduler_info', return_value={
                'n_workers': 2, 'workers': {}}) as cached, \
                patch.object(self.module, 'create_cluster', return_value=self.cluster), \
                patch.object(self.module, 'create_client', return_value=self.client):
            pool = self.pool()
            try:
                reports = pool.start()
            except ValueError as error:
                self.fail(f'Healthy workers rejected because of count-only cache: {error}')
            self.assertEqual(len(reports), 2)
            cached.assert_not_called()
            pool.close()

    def test_poll_ignores_periodic_cache_refresh_while_pinned_work_is_running(self):
        clock = [0]
        def submit(function, tasks, *args, **kwargs):
            return SimpleNamespace(done=lambda: clock[0] >= 1,
                result=lambda: [dict(index=row['index'], result=dict(value=row['index']))
                                for row in tasks])
        with patch.object(self.module, 'create_cluster', return_value=self.cluster), \
                patch.object(self.module, 'create_client', return_value=self.client):
            pool = self.pool()
            pool.start()
            self.client.submit = submit
            with patch.object(self.client, 'scheduler_info', return_value={
                    'n_workers': 2, 'workers': {}}) as cached, \
                    patch.object(self.module.time, 'sleep', side_effect=lambda _: clock.__setitem__(0, 1)):
                try:
                    results = pool.map(self.tasks())
                except self.module.BenchmarkInfrastructureError as error:
                    self.fail(f'Healthy worker pool was closed by a cache refresh: {error}')
                self.assertEqual([row['value'] for row in results], [0, 1, 2, 3])
                cached.assert_not_called()
                self.assertEqual(self.cluster.closed, 0)
            pool.close()

    def test_underestimated_memory_cannot_bypass_remote_admission(self):
        patches = self.worker_patches()
        tasks = self.tasks(1)
        tasks[0]['estimated_bytes'] = 1
        with patches[0], patches[1], patches[2], patches[3], patches[4], \
                patch.object(self.module.runtime, 'launch') as launch:
            with self.assertRaisesRegex(ValueError, 'estimate|memory'):
                self.module.run_node_batch(tasks, self.config, str(self.manifest), self.context)
        launch.assert_not_called()

    def test_elastic_start_requests_four_but_waits_for_only_one_worker(self):
        self.config['dask_benchmark_workers'] = 4
        self.client = FakeClient(worker_count=1)
        with patch.object(self.module, 'create_cluster', return_value=self.cluster), \
                patch.object(self.module, 'create_client', return_value=self.client):
            pool = self.pool()
            try:
                reports = pool.start()
            except (TimeoutError, ValueError) as error:
                self.fail(f'An available validated worker must allow startup: {error}')
            self.assertEqual(len(reports), 1)
            self.assertEqual(self.cluster.scaled, 4)
            self.assertEqual(self.client.waits, [(1, 1800)])
            self.assertEqual([row['value'] for row in pool.map(self.tasks())], [0, 1, 2, 3])
            self.assertEqual(len(self.client.submissions), 1)
            pool.close()

    def test_start_uses_all_current_workers_without_waiting_for_target(self):
        self.config['dask_benchmark_workers'] = 4
        self.client = FakeClient(worker_count=3)
        with patch.object(self.module, 'create_cluster', return_value=self.cluster), \
                patch.object(self.module, 'create_client', return_value=self.client):
            pool = self.pool()
            try:
                self.assertEqual(len(pool.start()), 3)
            except (TimeoutError, ValueError) as error:
                self.fail(f'All currently available workers should be admitted: {error}')
            pool.close()

    def test_new_workers_are_validated_once_and_join_the_next_rollout(self):
        self.config['dask_benchmark_workers'] = 4
        self.client = FakeClient(worker_count=1)
        with patch.object(self.module, 'create_cluster', return_value=self.cluster), \
                patch.object(self.module, 'create_client', return_value=self.client):
            pool = self.pool()
            try:
                pool.start()
            except (TimeoutError, ValueError) as error:
                self.fail(f'Elastic startup is unavailable: {error}')
            self.client.workers.update({'worker-b': {}, 'worker-c': {}})
            result = pool.map(self.tasks(6))
            self.assertEqual([row['value'] for row in result], list(range(6)))
            self.assertEqual(self.client.validations, [['worker-a'], ['worker-b', 'worker-c']])
            self.assertEqual(len(pool.reports), 3)
            self.assertEqual(self.client.batches, [[0, 3], [1, 4], [2, 5]])
            pool.map(self.tasks(3))
            self.assertEqual(len(self.client.validations), 2)
            saved = json.loads((self.root/'pool/worker_reports.json').read_text())
            self.assertEqual(len(saved), 3)
            pool.close()

    def test_arrival_during_execution_does_not_change_the_active_batch(self):
        self.client = FakeClient(worker_count=1)
        clock = [0]
        original_submit = self.client.submit
        def submit(function, tasks, *args, **kwargs):
            ready = original_submit(function, tasks, *args, **kwargs)
            return SimpleNamespace(done=lambda: clock[0] >= 1, result=ready.result)
        def sleep(_):
            self.client.workers['worker-b'] = {}
            clock[0] = 1
        self.client.submit = submit
        with patch.object(self.module, 'create_cluster', return_value=self.cluster), \
                patch.object(self.module, 'create_client', return_value=self.client):
            pool = self.pool()
            try:
                pool.start()
            except (TimeoutError, ValueError) as error:
                self.fail(f'Elastic startup is unavailable: {error}')
            with patch.object(self.module.time, 'sleep', side_effect=sleep):
                self.assertEqual(len(pool.map(self.tasks())), 4)
            self.assertEqual(len(pool.reports), 1)
            self.assertEqual(self.client.batches, [[0, 1, 2, 3]])
            self.assertEqual(len(pool.map(self.tasks())), 4)
            self.assertEqual(len(pool.reports), 2)
            self.assertEqual(self.client.batches[1:], [[0, 2], [1, 3]])
            pool.close()

    def test_new_worker_validation_failure_closes_pool_before_dispatch(self):
        self.client = FakeClient(worker_count=1)
        with patch.object(self.module, 'create_cluster', return_value=self.cluster), \
                patch.object(self.module, 'create_client', return_value=self.client):
            pool = self.pool()
            try:
                pool.start()
            except (TimeoutError, ValueError) as error:
                self.fail(f'Elastic startup is unavailable: {error}')
            self.client.workers['worker-b'] = {}
            with patch.object(self.client, 'run', side_effect=ValueError('CPU model differs')):
                with self.assertRaisesRegex(self.module.BenchmarkInfrastructureError, 'CPU model'):
                    pool.map(self.tasks())
            self.assertEqual(self.client.submissions, [])
            self.assertEqual(self.cluster.closed, 1)

    def test_minimum_worker_count_is_positive_and_does_not_exceed_target(self):
        for minimum in (0, True, 1.5, 3):
            with self.subTest(minimum=minimum):
                self.config['dask_benchmark_min_workers'] = minimum
                with self.assertRaisesRegex(ValueError, 'min_workers|minimum'):
                    self.pool()

    def test_configured_minimum_still_times_out_and_cleans_up_without_enough_workers(self):
        self.config.update(dask_benchmark_workers=4, dask_benchmark_min_workers=2)
        self.client = FakeClient(worker_count=1)
        with patch.object(self.module, 'create_cluster', return_value=self.cluster), \
                patch.object(self.module, 'create_client', return_value=self.client):
            with self.assertRaises(TimeoutError):
                self.pool().start()
        self.assertEqual(self.client.waits, [(2, 1800)])
        self.assertEqual(self.cluster.closed, 1)


if __name__ == '__main__':
    unittest.main()
