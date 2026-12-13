"""Shared isolated execution, scheduling, correctness and timing primitives.

Policies and native backends are imported only inside workers after setup.
"""
from __future__ import annotations

from contextlib import contextmanager
import csv
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import resource
import select
import shutil
import signal
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.utils.benchmark_data import digest, positive_execution_threads, write_json


def validate_worker_resources(task, threads=None):
    """Check a supplied physical-core slot without selecting another allocation.

    Preparation, policy inference and checkpoint compatibility may use a smaller
    serial budget. Actual compilation/measurement must match its recorded budget.
    Physical-core selection and disjoint admission remain in benchmark_resources.
    """
    cpus = task['cpus']
    budget = positive_execution_threads(len(cpus) if threads is None else threads)
    if any(isinstance(cpu, bool) or not isinstance(cpu, int) or cpu < 0 for cpu in cpus):
        raise ValueError('Worker CPU slot requires nonnegative integer CPU IDs')
    if len(set(cpus)) != len(cpus):
        raise ValueError('Worker CPU slot requires distinct CPU IDs')
    if len(cpus) != budget:
        raise ValueError('Worker CPU slot must match its launch thread budget')
    config = task['config']
    if task.get('mode') not in ('checkpoint', 'prepare', 'schedule'):
        requested = config.get('threads', config.get('execution_threads', budget))
        if isinstance(requested, list):
            if len(requested) != 1:
                raise ValueError('An execution worker requires one thread budget')
            requested = requested[0]
        if positive_execution_threads(requested) != budget:
            raise ValueError('Recorded benchmark thread budget differs from the assigned CPU slot')
    return budget


def inference_policy_config(config, out):
    """Isolate inference artifacts and ignore timing caches in the source config."""
    source = Path(config.get('policy_config_path') or Path(config['run']) / 'policy_config.json')
    policy = json.loads(source.read_text())
    policy.update(main_exec_data_file='', json_file='', eval_json_file='',
                  dask_node_count=0, results_dir=str(Path(out) / 'policy_logs'))
    target = Path(out) / 'inference_policy_config.json'
    write_json(target, policy)
    os.environ['CONFIG_FILE_PATH'] = str(target)
    return target


def agent_module(config, name):
    from scripts.utils.benchmark_backends import agent_module as resolve
    return resolve(config, name)


def load_environment():
    """Use Bash for .env's shell expansions, before any V5 configuration import."""
    if (ROOT / '.env').is_file():
        result = subprocess.run(['bash', '-c', 'set -ea; source "$1" >&2; env -0',
            'bash', str(ROOT / '.env')], cwd=ROOT, check=True, capture_output=True)
        for entry in result.stdout.split(b'\0'):
            if b'=' in entry:
                key, value = entry.split(b'=', 1)
                os.environ[os.fsdecode(key)] = os.fsdecode(value)
    # The parent may have been launched through an absolute Python executable.
    # Child processes start with the compiler/library paths already configured.
    paths = [str(ROOT), str(ROOT / 'rl_autoschedular')]
    if (ROOT / 'rl_autoschedular/archived').is_dir():
        paths.append(str(ROOT / 'rl_autoschedular/archived'))
    if os.environ.get('LLVM_BUILD_PATH'):
        paths.insert(0, os.environ['LLVM_BUILD_PATH'] + '/tools/mlir/python_packages/mlir_core')
    os.environ['PYTHONPATH'] = os.pathsep.join(paths + [os.environ.get('PYTHONPATH', '')])


class Progress:
    """Persist completed costs and the current stage, including before a crash.

    A timeout cannot be assigned to a compiler stage merely from a missing final
    result. The parent reads this same result.json to report the last live stage.
    """
    def __init__(self, out, resources=False):
        self.path = Path(out) / 'result.json'
        self.resources = resources
        self.started = time.perf_counter_ns()
        self.result = dict(status='running', last_stage='worker_startup', compilation={})
        self.flush()

    def flush(self):
        self.result['worker_elapsed_ns'] = time.perf_counter_ns() - self.started
        write_json(self.path, self.result)

    @contextmanager
    def stage(self, name):
        self.result['last_stage'] = name
        self.result['stage_started_ns'] = time.perf_counter_ns()
        self.result.setdefault('active_phases', []).append(name)
        self.flush()
        started = time.perf_counter_ns()
        before = resource.getrusage(resource.RUSAGE_SELF)
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        completed = False
        try:
            yield
            completed = True
        finally:
            self.result['compilation'][name] = time.perf_counter_ns() - started
            self.result.setdefault('phase_status', {})[name] = 'completed' if completed else 'failed'
            self.result['active_phases'].pop()
            if self.resources:
                after = resource.getrusage(resource.RUSAGE_SELF)
                child_after = resource.getrusage(resource.RUSAGE_CHILDREN)
                user_cpu_ns = round((after.ru_utime - before.ru_utime) * 1e9)
                system_cpu_ns = round((after.ru_stime - before.ru_stime) * 1e9)
                child_cpu_ns = round((child_after.ru_utime + child_after.ru_stime
                                      - children.ru_utime - children.ru_stime) * 1e9)
                wall_ns = self.result['compilation'][name]
                self.result.setdefault('phase_resources', {})[name] = dict(
                    user_cpu_ns=user_cpu_ns, system_cpu_ns=system_cpu_ns, child_cpu_ns=child_cpu_ns,
                    average_busy_cores=((user_cpu_ns + system_cpu_ns + child_cpu_ns) / wall_ns
                                        if wall_ns > 0 else None),
                    cpu_scope='Phase average for this process and reaped children; includes setup and compiler work',
                    process_peak_rss_kib_before=before.ru_maxrss, process_peak_rss_kib_after=after.ru_maxrss,
                    reaped_children_peak_rss_kib_before=children.ru_maxrss,
                    reaped_children_peak_rss_kib_after=child_after.ru_maxrss,
                    rss_scope='Cumulative high-water marks; child peak is largest individual child, not aggregate process-tree RSS',
                    minor_faults=after.ru_minflt - before.ru_minflt,
                    major_faults=after.ru_majflt - before.ru_majflt,
                    voluntary_context_switches=after.ru_nvcsw - before.ru_nvcsw,
                    involuntary_context_switches=after.ru_nivcsw - before.ru_nivcsw)
            self.flush()


def input_case(config, code, case):
    """Build one paired fixture; both methods consume these exact saved arrays."""
    import numpy as np
    from scripts.utils.benchmark_inputs import INPUT_PROTOCOL, analyze_inputs, make_inputs
    protocol = config.get('benchmark_input_protocol')
    if protocol:
        if protocol != INPUT_PROTOCOL:
            raise ValueError(f'Unsupported benchmark input protocol: {protocol}')
        recipe = analyze_inputs(code, config['name'])
        actual = [(tuple(s['shape']), np.dtype(s['dtype'])) for s in config['inputs']]
        expected = [(tuple(s['shape']), np.dtype(s['dtype'])) for s in recipe]
        if actual != expected:
            raise ValueError('Reference input signature differs from the original input fixture plan')
        return make_inputs(recipe, seed=config['seed'], case=case), recipe
    rng = np.random.default_rng(config['seed'] + case)
    arrays = []
    for spec in config['inputs']:
        dtype = np.dtype(spec['dtype'])
        if dtype.kind in 'iu':
            value = rng.integers(0, 2, spec['shape']).astype(dtype)
        elif dtype.kind == 'b':
            value = np.ones(spec['shape'], dtype=dtype)
        else:
            value = rng.normal(0, 0.1, spec['shape']).astype(dtype)
        arrays.append(value)
    return arrays, None


def prepare(config, out, progress):
    """Save shared nonzero inputs, exact reference graph and common MLIR input."""
    import numpy as np
    from scripts.utils.benchmark_backends import reference_plan, Unsupported
    ensure_timed_main_abi = agent_module(config, 'full_model').ensure_timed_main_abi

    out = Path(config['run'])
    path = Path(config['source'])
    if path.stat().st_size > config['max_source_mib'] * 1024**2:
        raise Unsupported(f'Source exceeds --max-source-mib ({path.stat().st_size / 1024**2:.1f} MiB)')
    with progress.stage('source_read_ns'):
        code = path.read_text()
    if '__elided__' in code:
        raise Unsupported('Missing/elided model weights; real weights are required for comparison')
    if config['row']['benchmark'] == 'resnext50_linalg.mlir':
        raise Unsupported('Full ResNeXt requires its missing external BatchNorm state/input fixtures')
    with progress.stage('abi_adaptation_ns'):
        code = ensure_timed_main_abi(code)
    # ABI adaptation is textual: original timed blocks retain SSA names/tags,
    # while eligible raw full-model entry points become @main before analysis.
    original_code = code
    with progress.stage('reference_translation_ns'):
        try:
            plan, constants = reference_plan(code)
            reference_error = None
            config['inputs'] = plan['inputs']
            write_json(out / 'reference_plan.json', plan)
            np.savez(out / 'constants.npz', **constants)
        except Unsupported as error:
            # An unsupported framework reference does not prohibit an honest
            # MLIR-only diagnostic. Such latency ratios remain unverified.
            reference_error = str(error)
            from mlir.ir import Context, Module
            from scripts.utils.benchmark_backends import tensor_type
            with Context():
                module = Module.parse(code)
                main = next(op for op in module.body.operations
                            if op.operation.name == 'func.func' and str(op.name.value) == 'main')
                config['inputs'] = [dict(name=f'a{i}', shape=tensor_type(a.type)[0],
                                        dtype=tensor_type(a.type)[1]) for i, a in enumerate(main.arguments)]
    input_bytes = sum(math.prod(a['shape']) * np.dtype(a['dtype']).itemsize for a in config['inputs'])
    if input_bytes > config['max_input_mib'] * 1024**2:
        raise Unsupported(f'Input buffers exceed --max-input-mib ({input_bytes / 1024**2:.1f} MiB)')
    cases = {}
    recipe = None
    with progress.stage('input_generation_ns'):
        for case in range(config['correctness_cases']):
            arrays, recipe = input_case(config, original_code, case)
            for spec, value in zip(config['inputs'], arrays):
                cases[f"case_{case}_{spec['name']}"] = value
        np.savez(out / 'inputs.npz', **cases)
        if recipe is not None:
            write_json(out / 'input_recipe.json', dict(protocol=config['benchmark_input_protocol'],
                seed=config['seed'], correctness_cases=config['correctness_cases'], inputs=recipe))
    # Standard V5 loader preprocessing is common to both MLIR methods. It is
    # deliberately recorded: comparing raw vs img2col schedules mixes factors.
    if config['preprocess'] == 'standard' and config['name'].startswith('conv_2d_'):
        extract_bench_features_from_code = agent_module(config, 'state').extract_bench_features_from_code
        transform_img2col = agent_module(config, 'transforms').transform_img2col
        from mlir.ir import Context, Module
        with progress.stage('common_preprocessing_ns'):
            features = extract_bench_features_from_code(config['name'], code, 1)
            with Context():
                module = Module.parse(features.code)
                for tag in features.operation_tags:
                    if 'conv_2d' in features.operations[tag].operation_name:
                        transform_img2col(module, tag)
                code = str(module)
    (out / 'prepared.mlir').write_text(code)
    config.update(reference_error=reference_error, input_bytes=input_bytes,
                  source_sha256=digest(path), inputs_sha256=digest(out / 'inputs.npz'),
                  prepared_sha256=digest(out / 'prepared.mlir'))
    write_json(out / 'manifest.json', config)
    progress.result.update(status='prepared', reference_error=reference_error)


def schedule(config, out, progress):
    """Infer once, then audit actual application separately from planned actions."""
    policy_path = inference_policy_config(config, out)
    import torch
    from mlir.ir import Context, Module
    extract_bench_features_from_code = agent_module(config, 'state').extract_bench_features_from_code
    HiearchyModel = agent_module(config, 'model').HiearchyModel
    Observation = agent_module(config, 'observation').Observation
    Env = agent_module(config, 'env').Env
    ActionSpace = agent_module(config, 'actions').ActionSpace
    from scripts.utils.benchmark_backends import ir_inventory

    torch.set_num_threads(1)
    torch.manual_seed(config['seed'])
    progress.result.update(policy_threads=torch.get_num_threads(), policy_greedy=True,
        policy_config_path=str(policy_path), policy_config_sha256=digest(policy_path),
        timing_cache=False, assigned_cpu_affinity=list(config.get('cpus', [])))
    with progress.stage('feature_extraction_ns'):
        features = extract_bench_features_from_code(config['name'],
            (Path(config['run']) / 'prepared.mlir').read_text(), 1)
    dependencies = {tag: asdict(op) for tag, op in features.operations.items()}
    write_json(out / 'dependencies.json', dependencies)
    write_json(out / 'dependency_graph.json', dict(
        nodes=[dict(tag=tag, operation=op.operation_name) for tag, op in features.operations.items()],
        edges=[dict(producer=producer, consumer=tag, operand_index=index)
               for tag, op in features.operations.items() for producer, index in op.producers],
        scope='Extracted operation graph before scheduling'))
    with progress.stage('checkpoint_loading_ns'):
        model = HiearchyModel().cpu().eval()
        checkpoint = torch.load(config['checkpoint'], map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['model'] if 'model' in checkpoint else checkpoint, strict=True)
    environment = Env()
    state = environment.reset([features], 0)
    decisions = []
    visited_operations = []
    inference_ns = 0
    inference_cpu_ns = 0
    with progress.stage('policy_rollout_ns'), torch.inference_mode():
        while True:
            if state.operation_tag not in visited_operations:
                visited_operations.append(state.operation_tag)
            cpu_start = time.process_time_ns()
            start = time.perf_counter_ns()
            indices, _, _ = model.sample(Observation.from_state(state), greedy=True)
            action = ActionSpace.action_by_index(indices[0].cpu(), state)
            decision_ns = time.perf_counter_ns() - start
            decision_cpu_ns = time.process_time_ns() - cpu_start
            inference_ns += decision_ns
            inference_cpu_ns += decision_cpu_ns
            progress.result['compilation']['policy_inference_ns'] = inference_ns
            progress.result['policy_inference_cpu_ns'] = inference_cpu_ns
            decisions.append(dict(operation=state.operation_tag, action=str(action), ready=action.ready,
                parameters=action.parameters, extras=dict(action.extras),
                producer_tag=state.producer_tag, producer_operand_idx=state.producer_operand_idx,
                inference_ns=decision_ns, inference_cpu_ns=decision_cpu_ns))
            write_json(out / 'schedule.json', decisions)
            state = environment.step(state, action)
            if len(decisions) > config['max_steps']:
                raise RuntimeError('Policy exceeded --max-steps')
            if state.terminal:
                following = environment.get_next_op_state(state)
                if following is None: break
                state = following
    applied = []
    with Context():
        with progress.stage('schedule_ir_parse_ns'):
            module = Module.parse(features.code)
        initial_ir = ir_inventory(module)
        write_json(out / 'schedule_ir_analysis.json', dict(before=initial_ir))
        with progress.stage('schedule_application_ns'):
            apply_actions(state, module, out, progress, applied)
        final_ir = ir_inventory(module)
        write_json(out / 'schedule_ir_analysis.json', dict(before=initial_ir, after=final_ir))
        (out / 'scheduled.mlir').write_text(str(module))
    progress.result.update(status='scheduled', schedule_status='partial' if any(
        a['status'] == 'fallback' for a in applied) else 'applied', decisions=len(decisions),
        input_operation_tags=list(features.operation_tags), visited_operation_tags=visited_operations,
        operation_histories=len(state.transformation_history), all_operations_processed=True,
        checkpoint_sha256=digest(config['checkpoint']),
        transformation_execution_ns=sum(a['application_ns'] for a in applied))


def apply_actions(state, module, out, progress, applied):
    """Audit each real action and confirm fused clones in the resulting IR."""
    from scripts.utils.benchmark_backends import ir_inventory
    # Retain only one set of IR snapshots per schedule, not a file per action.
    def tags():
        return ir_inventory(module)['tagged_operations']

    try:
        for sequence in reversed(state.transformation_history):
            for action in sequence:
                if not action.ready: continue
                entry = dict(operation=action.operation_tag, planned=str(action),
                    parameters=action.parameters, extras=dict(action.extras), status='applying')
                fusion = getattr(action, 'symbol', None) == 'TPF'
                if fusion:
                    before = tags()
                    entry['fusion'] = dict(producer=action.producer_tag, consumer=action.consumer_tag,
                        operand_index=action.producer_operand_idx, fused_tag=action.new_producer_tag,
                        before={tag: before.get(tag, []) for tag in
                                (action.producer_tag, action.consumer_tag, action.new_producer_tag)})
                applied.append(entry)
                write_json(out / 'applied_actions.json', applied)
                phase = f'action_{len(applied):05d}_ns'
                try:
                    with progress.stage(phase):
                        action.apply(module)
                    entry.update(actual=str(action), status='fallback' if action.extras.get('vectorized') is False else 'applied',
                                 extras=dict(action.extras))
                except Exception as error:
                    entry.update(status='failed', reason=str(error))
                    raise
                finally:
                    entry['application_ns'] = progress.result['compilation'][phase]
                    entry['phase'] = phase
                    if fusion:
                        after = tags()
                        audit = entry['fusion']
                        audit['after'] = {tag: after.get(tag, []) for tag in
                            (action.producer_tag, action.consumer_tag, action.new_producer_tag)}
                        created = after.get(action.new_producer_tag, [])
                        audit['outcome'] = ('confirmed_fused_clone' if entry['status'] == 'applied'
                            and created and not before.get(action.new_producer_tag) else 'unconfirmed')
                        audit['original_producer_remaining'] = bool(after.get(action.producer_tag))
                    write_json(out / 'applied_actions.json', applied)
    finally:
        write_json(out / 'fusion_report.json', [dict(action_index=i + 1, status=a['status'], **a['fusion'])
            for i, a in enumerate(applied) if 'fusion' in a])


def thread_ticks():
    """Per-thread CPU ticks supplement perf counters with observed parallel use."""
    result = {}
    for path in Path('/proc/self/task').glob('*/stat'):
        try:
            fields = path.read_text().rsplit(')', 1)[1].split()
            result[path.parent.name] = int(fields[11]) + int(fields[12])
        except (OSError, ValueError): pass
    return result


def thread_affinities():
    """Record actual Linux thread masks; a main-thread mask alone is misleading."""
    masks = {}
    for path in Path('/proc/self/task').iterdir():
        try:
            masks[path.name] = sorted(os.sched_getaffinity(int(path.name)))
        except ProcessLookupError: pass
    return masks


class PerfCounters:
    """Attach disabled perf events *after* compilation, then control the window.

    Counters include the repeated-call harness, restoration and disposal. They
    are not claimed to be kernel-only memory bandwidth or vector utilization.
    Missing events/permissions remain null, with raw diagnostics retained.
    """
    def __init__(self, out, enabled, events=None):
        self.out, self.process, self.fds, self.log, self.error = out, None, [], None, None
        if not enabled or not shutil.which('perf'):
            self.error = 'Disabled by --no-perf' if not enabled else 'perf executable unavailable'
            return
        try:
            read, write = os.pipe()
            ack_read, ack_write = os.pipe()
            self.fds = [read, write, ack_read, ack_write]
            self.write, self.read = write, ack_read
            self.log = (out / 'perf.log').open('w')
            self.process = subprocess.Popen(['perf', 'stat', '-p', str(os.getpid()), '--delay=-1',
                f'--control=fd:{read},{ack_write}', '-x', ';', '--no-big-num',
                '-e', ','.join(events) if events is not None else
                      'cycles,instructions,cache-references,cache-misses,branches,branch-misses',
                '-o', str(out / 'perf.csv')], pass_fds=(read, ack_write), stdout=self.log, stderr=self.log)
            self.control('enable')
        except Exception as error:
            self.error = str(error)

    def control(self, message):
        if self.process.poll() is not None: raise RuntimeError('perf exited; see perf.log')
        os.write(self.write, (message + '\n').encode())
        ready, _, _ = select.select([self.read], [], [], 5)
        if not ready or b'ack' not in os.read(self.read, 128):
            raise RuntimeError('No perf control acknowledgement; see perf.log')

    def finish(self, calls):
        if self.process:
            try:
                if not self.error: self.control('disable')
            except Exception as error: self.error = str(error)
            if self.process.poll() is None: self.process.send_signal(signal.SIGINT)
            try: self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        for fd in self.fds: os.close(fd)
        if self.log: self.log.close()
        counters = {}
        path = self.out / 'perf.csv'
        if path.exists():
            for row in csv.reader(path.read_text().splitlines(), delimiter=';'):
                if len(row) < 3 or row[0].startswith('#'): continue
                try: value = float(row[0].strip())
                except ValueError: value = None
                if self.error or (value is not None and not math.isfinite(value)): value = None
                counters[row[2].strip()] = dict(value=value, per_call=value / calls if value is not None else None,
                                               unit=row[1].strip(), raw=row)
        available = sum(v['value'] is not None for v in counters.values())
        return dict(status='available' if available and available == len(counters) else (
                    'partial' if available else 'unavailable'), reason=self.error or (
                    None if available else 'No readable events; inspect perf.log/perf.csv'), counters=counters,
                    calls=calls, scope='Post-warmup repeated loop; includes harness/reset/disposal')


def stats(values):
    return dict(samples_ns=values, median_ns=statistics.median(values), min_ns=min(values),
        max_ns=max(values), mean_ns=statistics.mean(values),
        stdev_ns=statistics.stdev(values) if len(values) > 1 else 0)


def measure(config, method, out, progress, *, runner_type=None):
    """Separate correctness, latency, hardware profiling and artifact collection."""
    import numpy as np
    from scripts.utils.benchmark_backends import FrameworkRunner, MLIRRunner, Unsupported
    if method.startswith(('torch_', 'tensorflow_')) and config.get('reference_error'):
        raise Unsupported(config['reference_error'])
    with np.load(Path(config['run']) / 'inputs.npz', allow_pickle=False) as archive:
        cases = [[archive[f"case_{case}_{a['name']}"].copy() for a in config['inputs']]
                 for case in range(config['correctness_cases'])]
    if runner_type is None:
        runner_type = MLIRRunner if method.startswith('mlir_') else FrameworkRunner
    runner = runner_type(config, method, out, progress)
    runner.reset(cases[0])
    with progress.stage('first_invoke_ns'):
        value = runner.call()
    runner.release(value)
    del value
    outputs = {}
    for case, arrays in enumerate(cases):
        runner.reset(arrays)
        value = runner.call()
        outputs.update({f'case_{case}_out_{i}': a for i, a in enumerate(runner.snapshot())})
        runner.release(value)
        del value
    np.savez(out / 'outputs.npz', **outputs)
    progress.result['last_stage'] = 'warmup'
    progress.flush()
    for _ in range(config['warmup']):
        runner.reset(cases[0])
        value = runner.call()
        runner.release(value)
        del value
    samples, internal = [], []
    progress.result['last_stage'] = 'execution_latency'
    progress.flush()
    for _ in range(config['repeats']):
        runner.reset(cases[0])
        start = time.perf_counter_ns()
        value = runner.call()
        samples.append(time.perf_counter_ns() - start)
        if method.startswith('mlir_'): internal.append(int(runner.outputs.delta))
        runner.release(value)
        del value
    # Persist latency before optional profiling/artifact work, so a subsequent
    # timeout does not erase an already collected (still unvalidated) sample.
    progress.result.update(latency=stats(samples), internal_latency=stats(internal) if internal else None,
                           call_counts=dict(first_invocation=1, correctness=len(cases),
                                            warmup=config['warmup'], measured=len(samples)),
                           last_stage='hardware_profile')
    progress.flush()
    perf = PerfCounters(out, config['perf'], events=config.get('perf_events'))
    ticks = thread_ticks()
    usage = resource.getrusage(resource.RUSAGE_SELF)
    start = time.perf_counter_ns()
    calls = 0
    # Both minima must be satisfied. A slow call is allowed to finish; the
    # one-second minimum is not a deadline, and this window never feeds latency.
    while calls < config['profile_repeats'] or (time.perf_counter_ns() - start) / 1e9 < config['profile_seconds']:
        runner.reset(cases[0])
        value = runner.call()
        runner.release(value)
        del value
        calls += 1
    wall = time.perf_counter_ns() - start
    after = resource.getrusage(resource.RUSAGE_SELF)
    after_ticks = thread_ticks()
    cpu_seconds = after.ru_utime + after.ru_stime - usage.ru_utime - usage.ru_stime
    progress.result['call_counts']['profile'] = calls
    progress.result.update(hardware=perf.finish(calls), parallel_execution=dict(
        profile_wall_ns=wall, profile_calls=calls, minimum_calls=config['profile_repeats'],
        minimum_wall_ns=round(config['profile_seconds'] * 1e9),
        cpu_seconds=cpu_seconds, average_busy_cores=cpu_seconds / (wall / 1e9),
        allocated_utilization_percent=100 * cpu_seconds / (wall / 1e9) / config['threads'],
        per_thread_cpu_seconds={tid: (v - ticks.get(tid, 0)) / os.sysconf('SC_CLK_TCK') for tid, v in after_ticks.items()}))
    progress.result['last_stage'] = 'code_artifacts'
    progress.flush()
    progress.result.update(code_artifacts=runner.artifacts(), status='measured',
        cpu_affinity=sorted(os.sched_getaffinity(0)), threads=config['threads'],
        latency_scope='Synchronous host call; excludes input reset, output copies and disposal')


def worker(task, *, compile_benchmark=None, measure_benchmark=None):
    """Private subprocess entry: all native crashes/timeouts stay within a worker."""
    out = Path(task['out'])
    progress = Progress(out, resources=task['config'].get('profiling') == 'compilation')
    config = task['config']
    try:
        budget = validate_worker_resources(task)
        config['cpus'] = list(task['cpus'])
        progress.result.update(assigned_cpu_affinity=config['cpus'],
            worker_thread_budget=budget, inherited_cpu_affinity=sorted(os.sched_getaffinity(0)))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if not set(task['cpus']).issubset(os.sched_getaffinity(0)):
            raise ValueError('Worker CPUs must be within the inherited allocation')
        os.sched_setaffinity(0, task['cpus'])
        progress.flush()
        if task['mode'] == 'prepare': prepare(config, out, progress)
        elif task['mode'] == 'schedule': schedule(config, out, progress)
        elif task['mode'] == 'compile':
            if compile_benchmark is None:
                raise ValueError('Compile profiling requires an experiment compile callback')
            compile_benchmark(config, task['method'], out, progress)
        elif task['mode'] == 'openmp_control': openmp_control(config, out, progress)
        else: (measure_benchmark or measure)(config, task['method'], out, progress)
    except Exception as error:
        from scripts.utils.benchmark_backends import Unsupported
        progress.result.update(status='unsupported' if isinstance(error, Unsupported) else (
            'unavailable' if isinstance(error, ModuleNotFoundError) else 'error'),
            reason=f'{type(error).__name__}: {error}')
        traceback.print_exc()
    finally:
        progress.result['thread_cpu_affinity'] = thread_affinities()
        progress.flush()


def native_failure_progress(out):
    """Recover durable native progress when a worker could not return Python state."""
    candidates = sorted((Path(out) / 'jit').glob('execution_*/result.json'))
    if not candidates:
        return {}
    path = candidates[-1]
    try:
        metadata = json.loads(path.read_text()).get('execution_metadata', {})
        if not isinstance(metadata, dict):
            raise ValueError('Native progress metadata is not an object')
    except (OSError, ValueError) as error:
        return dict(diagnostics_path=str(path), diagnostic_error=str(error))
    return dict(metadata, diagnostics_path=str(path))


def launch(task, python, timeout, threads):
    """Bound a fresh worker and clean up its owned process group on every exit."""
    timeout = float(timeout)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Worker timeout must be finite and positive')
    threads = validate_worker_resources(task, threads)
    out = Path(task['out'])
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'result.json', dict(status='running', last_stage='process_startup', compilation={}))
    env = dict(os.environ)
    for key in list(env):
        if key in ('MLIR_RL_EXECUTION_CACHE_CONTEXT', 'MLIR_RL_EXECUTION_THREADS', 'EVAL') \
                or key.startswith('EVAL_'):
            env.pop(key, None)
    # These vendor overrides take precedence over OMP_PLACES. Use the same
    # explicit, allocation-limited places for every backend instead.
    for key in ('KMP_AFFINITY', 'KMP_HW_SUBSET', 'GOMP_CPU_AFFINITY'):
        env.pop(key, None)
    env.update({k: str(threads) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                                         'NUMEXPR_NUM_THREADS', 'TF_NUM_INTRAOP_THREADS')})
    env.update(OMP_DYNAMIC='FALSE', MKL_DYNAMIC='FALSE', OMP_PROC_BIND='close', OMP_THREAD_LIMIT=str(threads),
        OMP_PLACES=','.join('{' + str(cpu) + '}' for cpu in task['cpus']),
        TF_NUM_INTEROP_THREADS='1', CUDA_VISIBLE_DEVICES='', DASK_NODES='0', DASK_TRAINING_ONLY='1',
        TORCHINDUCTOR_CACHE_DIR=str(out / 'inductor_cache'), TORCHINDUCTOR_COMPILE_THREADS='1',
        PYTHONHASHSEED=str(task['config']['seed']),
        AUTOSCHEDULER_IMPL=task['config'].get('implementation', 'rl_autoschedular_v5'),
        CONFIG_FILE_PATH=str(task['config'].get('policy_config_path') or
                             Path(task['config']['run']) / 'policy_config.json'))
    env['PATH'] = str(Path(python).parent) + os.pathsep + env.get('PATH', '')
    compiler = Path(python).parent / 'x86_64-conda-linux-gnu-g++'
    if compiler.is_file(): env.setdefault('CXX', str(compiler))
    started = time.perf_counter_ns()
    interrupted = None
    timed_out = False
    cleanup_error = None
    with (out / 'worker.log').open('w') as log:
        try:
            process = subprocess.Popen([str(python), str(task['config'].get('worker_script') or Path(__file__).resolve()), '_worker'],
                stdin=subprocess.PIPE, stdout=log, stderr=log, text=True, env=env, cwd=ROOT,
                start_new_session=True, close_fds=True)
        except OSError as error:
            saved = dict(status='unavailable', last_stage='process_startup', reason=str(error),
                         process_exitcode=None, process_wall_ns=time.perf_counter_ns() - started)
            write_json(out / 'result.json', saved)
            return saved
        try:
            process.communicate(json.dumps(task), timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        except KeyboardInterrupt as error:
            interrupted = error
        finally:
            # A normally exited/crashed worker can leave a compiler or native
            # child alive. Its isolated group remains ours even after the leader
            # exits; kill it before releasing its CPU/RAM admission slot.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError as error:
                cleanup_error = f'Cannot terminate owned worker group: {error}'
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                cleanup_error = 'Worker did not exit within 5s after group termination'
            finally:
                if process.stdin is not None:
                    process.stdin.close()
    path = out / 'result.json'
    try:
        saved = json.loads(path.read_text()) if path.exists() else {}
    except (OSError, ValueError) as error:
        saved = dict(status='error', reason=f'Cannot read worker result: {error}')
    if timed_out or interrupted is not None:
        saved['worker_status'] = saved.get('status')
        saved['worker_reason'] = saved.get('reason')
        saved.update(status='interrupted' if interrupted is not None else 'timeout',
                     reason='Worker interrupted by user' if interrupted is not None
                            else f'Worker wall-time cap: {timeout}s', timeout_seconds=timeout)
    elif saved.get('status') in (None, 'running') or (process.returncode and
            saved.get('status') not in ('error', 'unsupported', 'unavailable', 'timeout', 'interrupted')):
        saved['worker_status'] = saved.get('status')
        saved['worker_reason'] = saved.get('reason')
        saved.update(status='error', reason=f'Worker exited {process.returncode}; inspect worker.log')
    if cleanup_error is not None:
        saved['cleanup_error'] = cleanup_error
        if saved.get('status') not in ('error', 'unsupported', 'unavailable', 'timeout', 'interrupted'):
            saved.update(status='error', reason=cleanup_error)
    saved['process_exitcode'] = process.returncode
    saved['process_wall_ns'] = time.perf_counter_ns() - started
    if saved.get('status') in ('error', 'timeout', 'interrupted'):
        native = native_failure_progress(out)
        if native:
            saved['jit_execution'] = native
            phase = native.get('active_phase') or native.get('failed_phase') or native.get('last_phase')
            if phase:
                saved['reason'] = f"{saved.get('reason') or 'Native execution failed'}; last native phase: {phase}"
    write_json(path, saved)
    if interrupted is not None:
        raise interrupted
    return saved


# Shared by the standard execution check and historical experiment commands.
# Independent arithmetic lanes have matching serial/parallel checksums.
OPENMP_CONTROL_SOURCE = r'''
#define _GNU_SOURCE
#include <omp.h>
#include <sched.h>
#include <stdint.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#ifndef CONTROL_LANES
#define CONTROL_LANES 8
#endif
typedef struct {
    int thread, team, tid, cpu, affinity_count, affinity_cpu;
    double cpu_seconds;
    uint64_t checksum;
} Record;
static double cpu_time(void) {
    struct timespec t;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
int control_lane_count(void) { return CONTROL_LANES; }
void run_control(int threads, uint64_t iterations, Record *records) {
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int lane = 0; lane < CONTROL_LANES; ++lane) {
        Record *r = &records[lane];
        double start = cpu_time();
        uint64_t x = lane + 1;
        for (uint64_t i = 0; i < iterations; ++i) {
            x ^= x >> 13;
            x *= UINT64_C(2862933555777941757);
            x ^= x << 7;
        }
        r->checksum = x;
        r->cpu_seconds = cpu_time() - start;
        r->thread = omp_get_thread_num();
        r->team = omp_get_num_threads();
        r->tid = syscall(SYS_gettid);
        r->cpu = sched_getcpu();
        cpu_set_t mask;
        CPU_ZERO(&mask);
        sched_getaffinity(0, sizeof(mask), &mask);
        r->affinity_count = CPU_COUNT(&mask);
        r->affinity_cpu = -1;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
            if (CPU_ISSET(cpu, &mask)) { r->affinity_cpu = cpu; break; }
    }
}
'''


def compile_openmp_control(output, threads=8):
    """Build the shared LLVM OpenMP control without loading a policy or dataset."""
    threads = positive_execution_threads(threads)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    build = Path(os.environ['LLVM_BUILD_PATH'])
    source, library = output / 'control.c', output / 'control.so'
    source.write_text(OPENMP_CONTROL_SOURCE)
    toolchain = []
    gcc = Path(os.environ.get('CONDA_ENV', sys.prefix)) / 'bin/x86_64-conda-linux-gnu-gcc'
    if gcc.is_file():
        # HPC nodes may have no system GCC installation for Clang to find.
        crt = subprocess.check_output([str(gcc), '-print-file-name=crtbeginS.o'], text=True).strip()
        sysroot = subprocess.check_output([str(gcc), '-print-sysroot'], text=True).strip()
        toolchain = ['--gcc-install-dir=' + str(Path(crt).resolve().parent), '--sysroot=' + sysroot]
    # The build-tree omp.h is generated from this LLVM checkout.
    command = [str(build / 'bin/clang'), *toolchain, '-O2', '-fPIC', '-shared', '-fopenmp',
        f'-DCONTROL_LANES={threads}', '-I' + str(build / 'projects/openmp/runtime/src'),
        '-L' + str(build / 'lib'), '-Wl,-rpath,' + str(build / 'lib'), str(source), '-o', str(library)]
    with (output / 'compiler.log').open('w') as log:
        subprocess.run(command, stdout=log, stderr=log, check=True, timeout=60)
    return dict(lane_count=threads, compiler_command=command,
                source_sha256=digest(source), library_sha256=digest(library))


def openmp_control(config, out, progress):
    """Exercise the Torch -> LLVM initialization order used by MLIR workers."""
    import ctypes
    import torch
    from scripts.utils.benchmark_backends import initialize_mlir_openmp
    from scripts.utils.benchmark_data import positive_execution_threads
    requested = config.get('execution_threads', config.get('threads', 8))
    # The original Experiment 01 control used threads=[8]. A control always
    # exercises one budget, even when called through that older configuration.
    if isinstance(requested, list):
        if len(requested) != 1:
            raise ValueError('OpenMP control requires one thread budget')
        requested = requested[0]
    threads = positive_execution_threads(requested)
    cpus = config['cpus']
    if len(cpus) != threads or len(set(cpus)) != threads:
        raise ValueError('OpenMP control requires one assigned physical core per thread')
    torch.set_num_threads(1)  # Policy/compilation CPU budget stays separate.
    progress.result['openmp_placement'] = initialize_mlir_openmp(cpus, threads)

    class Record(ctypes.Structure):
        _fields_ = [(key, ctypes.c_int) for key in
            ('thread', 'team', 'tid', 'cpu', 'affinity_count', 'affinity_cpu')]
        _fields_ += [('cpu_seconds', ctypes.c_double), ('checksum', ctypes.c_uint64)]

    native = ctypes.CDLL(str(out / 'control.so'))
    native.control_lane_count.argtypes = []
    native.control_lane_count.restype = ctypes.c_int
    if native.control_lane_count() != threads:
        raise ValueError('Compiled OpenMP control lane count differs from the requested budget')
    native.run_control.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(Record)]
    native.run_control.restype = None

    def run(team_size, iterations):
        records = (Record * threads)()
        start = time.perf_counter()
        native.run_control(team_size, iterations, records)
        wall = time.perf_counter() - start
        rows = [{key: getattr(row, key) for key, _ in Record._fields_} for row in records]
        return dict(wall_seconds=wall, average_busy_cores=sum(r['cpu_seconds'] for r in rows) / wall,
            lanes=rows)

    run(threads, 10000)  # Initialize the team outside the measurement.
    calibration = run(1, 1000000)
    # Aim for about half a CPU-second per lane, bounded even on unusual hosts.
    lane_seconds = sum(r['cpu_seconds'] for r in calibration['lanes']) / threads
    iterations = max(1000000, min(2000000000, round(1000000 * .5 / max(lane_seconds, 1e-9))))
    serial, parallel = run(1, iterations), run(threads, iterations)
    speedup = serial['wall_seconds'] / parallel['wall_seconds']
    minimum_busy_cores = .75 * threads
    minimum_speedup = min(2., .6 * threads) if threads > 1 else 0.
    checks = dict(
        requested_team_size={r['thread'] for r in parallel['lanes']} == set(range(threads))
            and all(r['team'] == threads for r in parallel['lanes']),
        distinct_allocated_cpus={r['cpu'] for r in parallel['lanes']} == set(cpus),
        exact_thread_binding=all(0 <= r['thread'] < threads and r['affinity_count'] == 1 and
            r['affinity_cpu'] == cpus[r['thread']] for r in parallel['lanes']),
        every_thread_did_work=all(r['cpu_seconds'] >= .05 for r in parallel['lanes']),
        same_outputs=[r['checksum'] for r in serial['lanes']] == [r['checksum'] for r in parallel['lanes']],
        concurrent_cpu_use=parallel['average_busy_cores'] >= minimum_busy_cores,
        useful_work_speedup=speedup >= minimum_speedup)
    progress.result.update(status='verified' if all(checks.values()) else 'error', checks=checks,
        execution_threads=threads, iterations_per_lane=iterations,
        serial=serial, parallel=parallel, speedup=speedup,
        qualifiers=dict(minimum_busy_cores=minimum_busy_cores, minimum_speedup=minimum_speedup,
                        scope='Independent arithmetic lanes; not a policy or MLIR workload speedup'),
        reason=None if all(checks.values()) else 'OpenMP control failed; inspect checks and thread records')


def compare(left, right, config):
    """Compare *all* saved cases/outputs; nonfinite values and dtype drift fail."""
    import numpy as np
    if not left.exists() or not right.exists(): return dict(passed=False, reason='Missing output archive')
    errors = []
    with np.load(left, allow_pickle=False) as a, np.load(right, allow_pickle=False) as b:
        if sorted(a.files) != sorted(b.files): return dict(passed=False, reason='Output count/key mismatch')
        for key in a.files:
            x, y = a[key], b[key]
            if x.shape != y.shape or x.dtype != y.dtype:
                return dict(passed=False, reason=f'Shape/dtype mismatch: {key}')
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                return dict(passed=False, reason=f'Nonfinite output: {key}')
            passed = np.array_equal(x, y) if x.dtype.kind in 'iub' else np.allclose(x, y, rtol=config['rtol'], atol=config['atol'])
            if not passed: return dict(passed=False, reason=f'Numerical mismatch: {key}')
            errors.append(float(np.max(np.abs(x.astype('float64') - y.astype('float64')))) if x.size else 0)
    return dict(passed=True, max_abs_error=max(errors, default=0))


if __name__ == '__main__':
    if sys.argv[1:] != ['_worker']:
        raise SystemExit('Private runtime worker; use the benchmark entry points')
    worker(json.load(sys.stdin))
