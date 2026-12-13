"""Resource contracts without compiling MLIR or running benchmark payloads.

Prepared for manual execution; the multithreaded campaign's implementation pass
does not run this test module or any native workload.
"""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.baseline import measure_baselines as baselines
from scripts.data import prepare_benchmarks as preparation
from scripts.utils import benchmark_data as data
from scripts.utils import benchmark_resources as resources
from scripts.utils import benchmark_runtime as runtime


class PhysicalCoreResources(unittest.TestCase):
    def test_selects_one_allocated_sibling_per_core_in_numa_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            topology = {0: (0, 0, 1), 1: (0, 1, 0), 2: (1, 0, 1),
                        3: (1, 1, 0), 4: (0, 0, 1), 5: (0, 1, 0)}
            for cpu, (package, core, node) in topology.items():
                base = root / f'cpu{cpu}'
                (base / 'topology').mkdir(parents=True)
                (base / 'topology/physical_package_id').write_text(str(package))
                (base / 'topology/core_id').write_text(str(core))
                (base / f'node{node}').mkdir()
            with patch.object(resources, 'CPU_SYSFS', root), \
                    patch.object(resources, 'allocated_logical_cpus', return_value=list(topology)):
                self.assertEqual(resources.allocated_cpus(), [1, 3, 0, 2])

    def test_missing_core_topology_fails_instead_of_counting_smt_as_cores(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(resources, 'CPU_SYSFS', Path(directory)), \
                patch.object(resources, 'allocated_logical_cpus', return_value=[0]):
            with self.assertRaisesRegex(ValueError, 'topology'):
                resources.allocated_cpus()

    def test_twelve_core_slots_do_not_overlap_and_respect_memory_admission(self):
        active, peak = set(), [0]
        lock = threading.Lock()
        barrier = threading.Barrier(2)

        def work(item, slot):
            self.assertEqual(len(slot), 12)
            with lock:
                self.assertFalse(active.intersection(slot))
                active.update(slot)
                peak[0] = max(peak[0], len(active))
            barrier.wait(timeout=5)
            with lock:
                active.difference_update(slot)
            return item

        self.assertEqual(resources.parallel_map([1, 2], work, list(range(48)),
            threads=12, memory_bytes=2, estimate=lambda _: 1, workers=2), [1, 2])
        self.assertEqual(peak[0], 24)
        with self.assertRaises(ValueError):
            resources.parallel_map([1], work, list(range(11)), threads=12)

    def test_rejects_invalid_thread_counts_and_duplicate_cpu_slots(self):
        for value in (0, -1, True, 1.5, '1.5', None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                data.positive_execution_threads(value)
        self.assertEqual(data.positive_execution_threads('12'), 12)
        with self.assertRaisesRegex(ValueError, 'distinct'):
            resources.parallel_map([], lambda *_: None, [0, 0], threads=1)


class PreparationThreads(unittest.TestCase):
    def test_preserves_template_budget_for_both_categories_and_allows_override(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inventory, template = root / 'inventory.csv', root / 'template.json'
            inventory.write_text('inventory')
            source = root / 'block.mlir'
            source.write_text('test fixture; no native parsing')
            entries = [dict(id='single', source=str(source), sha256=data.digest(source),
                            category='single_operations'),
                       dict(id='block', source=str(source), sha256=data.digest(source),
                            category='multi_operation_blocks')]
            for name, configured, explicit, expected in (
                    ('template', 12, None, 12), ('override', 12, 6, 6),
                    ('legacy', None, None, 1)):
                config = {} if configured is None else dict(execution_threads=configured)
                data.write_json(template, config)
                with patch.object(data, 'inventory_entries', return_value=entries):
                    manifest = data.prepare_dataset(inventory, root / name, template,
                        execution_threads=explicit)
                prepared = json.loads((root / name / 'config.json').read_text())
                self.assertEqual(prepared['execution_threads'], expected)
                self.assertEqual(len(manifest['entries']), 2)

    def test_invalid_budget_is_rejected_before_preparation_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            template = root / 'template.json'
            data.write_json(template, dict(execution_threads=0))
            output = root / 'prepared'
            with self.assertRaisesRegex(ValueError, 'positive'):
                data.prepare_dataset(root / 'unused.csv', output, template)
            self.assertFalse(output.exists())

    def test_csv_preparation_passes_budget_to_training_and_held_out_blocks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selection, template, inventory = (root / name for name in (
                'selection.csv', 'template.json', 'inventory.csv'))
            selection.write_text('dataset,benchmark,split\n'
                                 'ops_and_blocks,single.mlir,train\n'
                                 'ops_and_blocks,block.mlir,eval\n')
            inventory.write_text('fixture')
            data.write_json(template, dict(execution_threads=12, nb_iterations=1200))
            entries = [dict(dataset='ops_and_blocks', benchmark=name + '.mlir', sha256=name,
                operation_count=count, operation_types='["linalg.generic"]',
                operation_type_counts='{"linalg.generic": 2}', category=category)
                for name, count, category in (
                    ('single', 1, 'single_operations'), ('block', 2, 'multi_operation_blocks'))]
            with patch.object(preparation, 'inventory_entries', return_value=entries), \
                    patch.object(preparation, 'prepare_dataset') as prepare_dataset:
                summary = preparation.prepare(selection, root / 'prepared', template,
                                              inventory=inventory)
            self.assertEqual(summary['execution_threads'], 12)
            self.assertEqual(prepare_dataset.call_count, 2)
            for call in prepare_dataset.call_args_list:
                self.assertEqual(call.kwargs['execution_threads'], 12)


class BaselineResources(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / 'block.mlir'
        self.source.write_text('test fixture; no native parsing')
        self.entry = dict(id='block', source=str(self.source), sha256=data.digest(self.source),
                          estimated_memory_bytes=1, dataset='fixture', benchmark='block.mlir')
        self.manifest = dict(inventory_sha256='inventory', entries=[self.entry])
        self.path = self.root / 'baseline.json'
        self.metadata = dict(measurement_protocol=data.TRAINING_PROTOCOL,
            resource_protocol='physical_cores_explicit_llvm_openmp_v1',
            cpu_model='fixture CPU', inventory_sha256='inventory', execution_threads=12,
            implementation='rl_autoschedular_v6', agent_sources={'execution.py': 'a'},
            execution_runtime_sources={'runtime.py': 'b'}, compiler={'libomp.so': 'c'},
            preprocess='standard')
        data.write_json(self.path, {'block': 100})
        for name, result in (
                ('cpu_model', 'fixture CPU'), ('source_fingerprint', {'execution.py': 'a'}),
                ('execution_runtime_fingerprint', {'runtime.py': 'b'}),
                ('compiler_fingerprint', {'libomp.so': 'c'})):
            patcher = patch.object(resources, name, return_value=result)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.environment = patch.dict(os.environ, DISABLE_IMG2COL='0')
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def write_metadata(self):
        data.write_json(str(self.path) + '.metadata.json', self.metadata)

    def test_accepts_matching_twelve_thread_baseline_and_rejects_mismatch(self):
        self.write_metadata()
        self.assertEqual(resources.validate_training_baseline(
            self.path, self.manifest, expected_threads=12)['execution_threads'], 12)
        with self.assertRaisesRegex(ValueError, 'thread'):
            resources.validate_training_baseline(self.path, self.manifest, expected_threads=1)

    def test_legacy_resource_contract_and_changed_runtime_sources_are_rejected(self):
        self.metadata.pop('resource_protocol')
        self.write_metadata()
        with self.assertRaisesRegex(ValueError, 'resource protocol'):
            resources.validate_training_baseline(self.path, self.manifest, expected_threads=12)
        self.metadata['resource_protocol'] = data.RESOURCE_PROTOCOL
        self.metadata['execution_runtime_sources'] = {'runtime.py': 'old'}
        self.write_metadata()
        with self.assertRaisesRegex(ValueError, 'runtime'):
            resources.validate_training_baseline(self.path, self.manifest, expected_threads=12)

    def run_baseline_driver(self, extra=(), memory_bytes=4 * 1024**3, config_overrides=None):
        manifest, config = self.root / 'manifest.json', self.root / 'config.json'
        data.write_json(manifest, self.manifest)
        policy = dict(implementation='rl_autoschedular_v6', execution_threads=12,
                      json_file=str(self.root / 'new/train.json'), seed=1)
        policy.update(config_overrides or {})
        data.write_json(config, policy)
        with patch.object(sys, 'argv', ['measure_baselines.py', '--manifest', str(manifest),
                                      '--config', str(config), *extra]), \
                patch.object(baselines, 'allocated_cpus', return_value=list(range(24))), \
                patch.object(baselines, 'memory_budget', return_value=memory_bytes), \
                patch.object(baselines, 'cpu_model', return_value='fixture CPU'), \
                patch.object(baselines, 'source_fingerprint', return_value={}), \
                patch.object(baselines, 'execution_runtime_fingerprint', return_value={}), \
                patch.object(baselines, 'compiler_fingerprint', return_value={}), \
                patch.object(baselines.runtime, 'load_environment'), \
                patch.dict(os.environ, CONDA_ENV='/fixture'), \
                patch.object(baselines.runtime, 'launch', return_value=dict(
                    status='measured', internal_ns=100)) as launch:
            result = baselines.main()
        return result, launch

    def test_baseline_driver_uses_configured_threads_for_launch_admission_and_metadata(self):
        result, launch = self.run_baseline_driver()
        self.assertEqual(result, 0)
        task, _, _, threads = launch.call_args.args
        self.assertEqual(threads, 12)
        self.assertEqual(len(task['cpus']), 12)
        self.assertEqual(task['config']['execution_threads'], 12)
        self.assertIsNone(task['config'].get('profiling'))
        metadata = json.loads((self.root / 'new/train.json.metadata.json').read_text())
        self.assertEqual(metadata['execution_threads'], 12)
        self.assertEqual(metadata['resource_protocol'], data.RESOURCE_PROTOCOL)

    def test_baseline_driver_forwards_resource_profile_to_isolated_worker(self):
        result, launch = self.run_baseline_driver(config_overrides={'profiling': 'compilation'})
        self.assertEqual(result, 0)
        task = launch.call_args.args[0]
        self.assertEqual(task['config'].get('profiling'), 'compilation')
        saved_policy = json.loads(Path(task['config']['policy_config_path']).read_text())
        self.assertEqual(saved_policy['profiling'], task['config']['profiling'])
        metadata = json.loads((self.root / 'new/train.json.metadata.json').read_text())
        self.assertEqual(metadata['profiling'], task['config']['profiling'])

    def test_baseline_driver_rejects_existing_results_without_resource_metadata(self):
        data.write_json(self.root / 'new/train.json', {'block': 1})
        with self.assertRaisesRegex(ValueError, 'metadata'):
            self.run_baseline_driver()

    def test_explicit_baseline_thread_override_updates_launch_and_metadata(self):
        result, launch = self.run_baseline_driver(['--threads', '6'])
        self.assertEqual(result, 0)
        self.assertEqual(launch.call_args.args[-1], 6)
        self.assertEqual(len(launch.call_args.args[0]['cpus']), 6)
        metadata = json.loads((self.root / 'new/train.json.metadata.json').read_text())
        self.assertEqual(metadata['execution_threads'], 6)

    def test_baseline_admission_includes_fresh_interpreter_overhead(self):
        result, launch = self.run_baseline_driver(memory_bytes=512 * 1024**2)
        self.assertEqual(result, 1)
        launch.assert_not_called()
        coverage = json.loads((self.root / 'new/coverage.json').read_text())
        self.assertEqual(coverage[0]['status'], 'resource_limit')
        self.assertEqual(coverage[0]['estimated_bytes'], 512 * 1024**2 + 1)

    def test_baseline_worker_passes_slot_to_final_jit_and_saves_placement(self):
        from utils import implementation
        out = self.root / 'worker'
        out.mkdir()
        seen = {}
        placement = {'assigned_cpus': list(range(12)), 'max_threads': 12}

        class Execution:
            def __init__(self, *args, **kwargs):
                seen.update(kwargs)
                self.last_execution_metadata = placement

            def execute_code(self, *args):
                return 100, True, False, None

        modules = {'execution': SimpleNamespace(Execution=Execution),
                   'benchmarks': SimpleNamespace(Benchmarks=lambda: [SimpleNamespace(
                       code='fixture', bench_name='block')])}
        fake_mlir = SimpleNamespace(Context=lambda: nullcontext(),
                                    Module=SimpleNamespace(parse=lambda _: None))
        task = dict(out=str(out), cpus=list(range(12)), config=dict(
            implementation='rl_autoschedular_v6', execution_threads=12,
            source=str(self.source), source_sha256=data.digest(self.source)))
        with patch.dict(sys.modules, {'torch': SimpleNamespace(set_num_threads=lambda _: None),
                                     'mlir': SimpleNamespace(ir=fake_mlir), 'mlir.ir': fake_mlir}), \
                patch.object(implementation, 'import_autoschedular_module',
                             side_effect=lambda name, _: modules[name]), \
                patch.object(os, 'sched_getaffinity', return_value=set(range(24))), \
                patch.object(os, 'sched_setaffinity'), \
                patch.object(baselines.resource, 'setrlimit'):
            for profiling in (None, 'compilation'):
                task['out'] = str(out / (profiling or 'ordinary'))
                task['config']['profiling'] = profiling
                baselines.worker(task)
                result = json.loads((Path(task['out']) / 'result.json').read_text())
                self.assertEqual(result['threads'], 12)
                self.assertEqual(result['jit_execution'], placement)
                if profiling == 'compilation':
                    self.assertEqual(set(result['phase_resources']),
                                     {'feature_extraction_ns', 'training_protocol_execution_ns'})
                else:
                    self.assertNotIn('phase_resources', result)
        self.assertEqual(seen['execution_threads'], 12)
        self.assertEqual(seen['execution_cpus'], list(range(12)))


class PhaseResourceAccounting(unittest.TestCase):
    def usage(self, user, system, peak):
        return SimpleNamespace(ru_utime=user, ru_stime=system, ru_maxrss=peak,
            ru_minflt=0, ru_majflt=0, ru_nvcsw=0, ru_nivcsw=0)

    def capture_phase(self, fail=False):
        with tempfile.TemporaryDirectory() as directory:
            progress = runtime.Progress(directory, resources=True)
            # Two seconds of wall time contain one CPU-second in this worker
            # and four CPU-seconds in children that the worker has reaped.
            usage = [self.usage(1, 2, 128), self.usage(10, 3, 1024),
                     self.usage(1.25, 2.75, 256), self.usage(13, 4, 4096)]
            clock = [progress.started + 10_000_000_000] * 3 + [progress.started + 12_000_000_000] * 2
            with patch.object(runtime.resource, 'getrusage', side_effect=usage), \
                    patch.object(runtime.time, 'perf_counter_ns', side_effect=clock):
                if fail:
                    with self.assertRaises(TimeoutError):
                        with progress.stage('native'):
                            raise TimeoutError('native execution deadline')
                else:
                    with progress.stage('native'):
                        pass
            return json.loads((Path(directory) / 'result.json').read_text())

    def test_phase_cpu_average_includes_reaped_children_and_labels_peak_rss(self):
        result = self.capture_phase()
        recorded = result['phase_resources']['native']
        self.assertEqual(recorded['user_cpu_ns'], 250_000_000)
        self.assertEqual(recorded['system_cpu_ns'], 750_000_000)
        self.assertEqual(recorded['child_cpu_ns'], 4_000_000_000)
        self.assertEqual(recorded['average_busy_cores'], 2.5)
        self.assertEqual(recorded['process_peak_rss_kib_after'], 256)
        self.assertEqual(recorded['reaped_children_peak_rss_kib_before'], 1024)
        self.assertEqual(recorded['reaped_children_peak_rss_kib_after'], 4096)
        self.assertIn('not aggregate', recorded['rss_scope'])
        self.assertIn('setup', recorded['cpu_scope'])

    def test_failed_phase_keeps_resource_evidence(self):
        result = self.capture_phase(fail=True)
        self.assertEqual(result['phase_status']['native'], 'failed')
        self.assertEqual(result['active_phases'], [])
        self.assertEqual(result['phase_resources']['native']['average_busy_cores'], 2.5)
        self.assertEqual(result['phase_resources']['native']['reaped_children_peak_rss_kib_after'], 4096)


if __name__ == '__main__':
    unittest.main()
