#!/usr/bin/env python3
"""Evaluate checkpoints on a prepared benchmark manifest using checked paired timings."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.utils.benchmark_data import (COMPARISON_PROTOCOL, RESOURCE_PROTOCOL,
    digest, write_json, source_fingerprint, compiler_fingerprint,
    execution_runtime_fingerprint, positive_execution_threads)
from scripts.utils.benchmark_resources import (allocated_cpus, cpu_model, memory_budget,
    parallel_map, evaluation_resources)
from scripts.utils.benchmark_metrics import comparison_summary
from scripts.utils import benchmark_runtime as runtime
from scripts.utils.benchmark_schedules import write_evaluation_schedules
from scripts.utils.benchmark_cache import CONTEXT_ENV, THREADS_ENV
from scripts.utils.benchmark_inputs import INPUT_PROTOCOL

DEFAULT_EVALUATION_THREADS = 12
IMPLEMENTATIONS = ('rl_autoschedular_v5', 'rl_autoschedular_v6')


def worker_count(value):
    return None if value == 'auto' else positive_execution_threads(value)


def positive_finite(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('Must be finite and positive')
    return number


def working_set_estimate(entry, correctness_cases, minimum_memory_gib=None):
    """Keep block admission unchanged; include declared whole-program workspace."""
    inputs = entry['input_bytes'] * (correctness_cases + 5) + 512 * 1024**2
    program = entry.get('estimated_memory_bytes', 0) if entry.get('category') == 'full_models' else 0
    floor = math.ceil(minimum_memory_gib * 1024**3) if minimum_memory_gib is not None else 0
    return max(inputs, program, floor)


def provenance_path(result_path):
    return result_path.with_name(result_path.stem + '.provenance.json')


def stage_request(task):
    """Fixture values/preprocessing depend on the protocol, not the CPU slot."""
    request = dict(task, config=dict(task['config']))
    if task['mode'] == 'prepare':
        request.pop('cpus', None)
        request['config'].pop('cpus', None)
    return request


def validate_record(result_path, campaign_id, request=None):
    """Check the measurement inputs and every saved output before cache reuse."""
    proof_path = provenance_path(result_path)
    if not proof_path.is_file():
        raise ValueError(f'Existing artifact lacks provenance: {result_path}; choose a new --output')
    proof = json.loads(proof_path.read_text())
    if proof.get('schema_version') != 1 or proof.get('campaign_sha256') != campaign_id \
            or request is not None and proof.get('request') != request:
        raise ValueError(f'Existing artifact settings/provenance differ: {result_path}')
    files = proof.get('artifact_sha256')
    if not isinstance(files, dict) or str(result_path.resolve()) not in files:
        raise ValueError(f'Incomplete artifact provenance: {proof_path}')
    for filename, expected in files.items():
        path = Path(filename)
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f'Saved artifact changed or disappeared: {path}; choose a new --output')
    return set(files)


def record_artifacts(result_path, campaign_id, request, dependencies=()):
    proof_path = provenance_path(result_path)
    paths = {path.resolve() for path in result_path.parent.rglob('*')
             if path.is_file() and path != proof_path}
    paths.update(Path(path).resolve() for path in dependencies if Path(path).is_file())
    write_json(proof_path, dict(schema_version=1, campaign_sha256=campaign_id, request=request,
        artifact_sha256={str(path): digest(path) for path in sorted(paths)}))


def validate_existing_artifacts(output, campaign_id):
    """Reject corrupt/incomplete native artifacts before rewriting any config."""
    tracked = set()
    for proof in output.rglob('*.provenance.json'):
        result = proof.with_name(proof.name.replace('.provenance.json', '.json'))
        tracked.update(validate_record(result, campaign_id))
    for path in output.rglob('*'):
        if not path.is_file():
            continue
        if path.name in ('result.json', 'evaluation.json'):
            if not provenance_path(path).is_file():
                raise ValueError(f'Existing artifact lacks provenance: {path}; choose a new --output')
        if (path.suffix in ('.npz', '.mlir') or path.name in
                ('schedule.json', 'applied_actions.json', 'reference_plan.json')) \
                and str(path.resolve()) not in tracked:
            raise ValueError(f'Unknown native artifact lacks provenance: {path}; choose a new --output')


def matching_mlir_resources(result, cpus, threads):
    placement = result.get('openmp_placement') or {}
    return (result.get('threads') == threads
        and result.get('assigned_cpu_affinity') == cpus
        and placement.get('assigned_cpus') == cpus
        and placement.get('places') == [[cpu] for cpu in cpus]
        and placement.get('max_threads') == threads)


def aggregate_trials(trials, expected):
    valid = [r for r in trials if r.get('status') == 'valid']
    complete = len(valid) == expected and len(trials) == expected
    return dict(status='valid' if complete else 'failed_trials', valid_trials=len(valid),
        attempted_trials=len(trials), speedup=statistics.median(r['speedup'] for r in valid) if complete else None,
        baseline_ns=statistics.median(r['baseline_ns'] for r in valid) if complete else None,
        candidate_ns=statistics.median(r['candidate_ns'] for r in valid) if complete else None,
        trials=trials)


def worker(task):
    if task['mode'] != 'checkpoint':
        return runtime.worker(task)
    out = Path(task['out'])
    try:
        runtime.validate_worker_resources(task)
        if not set(task['cpus']).issubset(os.sched_getaffinity(0)):
            raise ValueError('Checkpoint compatibility CPUs must be within the inherited allocation')
        os.sched_setaffinity(0, task['cpus'])
        import torch
        torch.set_num_threads(1)
        model = runtime.agent_module(task['config'], 'model').HiearchyModel().cpu().eval()
        weights = torch.load(task['config']['checkpoint'], map_location='cpu', weights_only=True)
        model.load_state_dict(weights['model'] if 'model' in weights else weights, strict=True)
        result = dict(status='compatible')
    except Exception as error:
        result = dict(status='incompatible', reason=f'{type(error).__name__}: {error}')
    write_json(out / 'result.json', result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--checkpoint', type=Path)
    selection.add_argument('--checkpoint-manifest', type=Path,
                           help='JSON list of {label, checkpoint, config, implementation}')
    parser.add_argument('--config', type=Path, help='Required with --checkpoint')
    parser.add_argument('--label')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=positive_execution_threads, default=DEFAULT_EVALUATION_THREADS,
                        help='Physical cores/OpenMP threads per benchmark (default: 12, independent of training config)')
    parser.add_argument('--executor-implementation', default='auto', choices=['auto', *IMPLEMENTATIONS],
                        help='Compiler pipeline for both paired MLIR methods; auto follows each policy version')
    parser.add_argument('--workers', type=worker_count, default=1,
                        help='Concurrent benchmarks: positive count or auto; default 1 isolates final timings')
    parser.add_argument('--memory-gib', type=float)
    parser.add_argument('--max-source-mib', type=positive_finite, default=128,
                        help='Maximum source size per program (default: 128 MiB)')
    parser.add_argument('--minimum-memory-gib', type=positive_finite,
                        help='Minimum admission estimate per program; useful for whole-model compilation')
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--correctness-cases', type=int, default=3)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--timeout', type=int, default=600)
    parser.add_argument('--rtol', type=float, default=1e-4)
    parser.add_argument('--atol', type=float, default=1e-5)
    parser.add_argument('--framework-reference', action='store_true',
                        help='Also require the experiment PyTorch reference to agree')
    parser.add_argument('--retry-failed', action='store_true')
    parser.add_argument('--schedule-only', action='store_true',
                        help='Infer and audit schedules; do not execute paired benchmark timings')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if min(args.threads, args.repeats, args.trials, args.correctness_cases, args.timeout) < 1 or args.warmup < 0:
        parser.error('Counts must be positive; warmup may be zero')
    if args.workers is not None and args.workers < 1 or any(
            not math.isfinite(value) or value < 0 for value in (args.rtol, args.atol)):
        parser.error('Workers must be positive and tolerances nonnegative')
    if args.checkpoint:
        if not args.config:
            parser.error('--config is required with --checkpoint')
        policies = [dict(label=args.label or args.checkpoint.stem,
                         checkpoint=str(args.checkpoint), config=str(args.config))]
    else:
        policies = json.loads(args.checkpoint_manifest.read_text())
    labels = [p['label'] for p in policies]
    if not policies or len(set(labels)) != len(labels):
        parser.error('Checkpoint labels must be nonempty and unique')
    for policy in policies:
        if not policy['label'].replace('_', '').replace('-', '').isalnum():
            parser.error('Checkpoint labels may contain letters, numbers, underscores and hyphens')
        policy['checkpoint'] = str(Path(policy['checkpoint']).resolve())
        policy['config'] = str(Path(policy['config']).resolve())
        cfg = json.loads(Path(policy['config']).read_text())
        policy['implementation'] = policy.get('implementation') or cfg['implementation']
        if policy['implementation'] not in IMPLEMENTATIONS:
            parser.error('Checkpoint evaluation supports the standalone V5 and V6 implementations')
        if cfg.get('implementation') != policy['implementation']:
            parser.error('Checkpoint implementation differs from its matching policy config')
        policy['executor_implementation'] = (policy['implementation'] if args.executor_implementation == 'auto'
                                             else args.executor_implementation)
        if not Path(policy['checkpoint']).is_file():
            raise ValueError(f"Checkpoint does not exist: {policy['checkpoint']}")
    manifest = json.loads(args.manifest.read_text())
    if not manifest['entries'] and not args.dry_run:
        parser.error('The benchmark manifest contains no rows')
    identities = [entry['id'] for entry in manifest['entries']]
    if len(set(identities)) != len(identities) or any(
            not name or name in ('.', '..') or Path(name).name != name for name in identities):
        raise ValueError('Manifest identities must be unique filenames')
    # This must precede every cached-row return, output write and native import.
    for entry in manifest['entries']:
        if digest(entry['source']) != entry['sha256']:
            raise ValueError(f"Source changed: {entry['source']}")
    cpus = allocated_cpus()
    budget = memory_budget(args.memory_gib)
    if args.threads > len(cpus):
        parser.error('--threads exceeds this allocation')
    resources = evaluation_resources(manifest['entries'], args.correctness_cases, budget)
    estimates = {entry['id']: working_set_estimate(entry, args.correctness_cases,
                 args.minimum_memory_gib) for entry in manifest['entries']}
    resources.update(above_memory_budget=[name for name, size in estimates.items() if size > budget],
                     largest_estimated_working_set_bytes=max(estimates.values(), default=0))
    print(f"Input fixtures estimate: {resources['estimated_input_fixture_bytes'] / 1024**4:.2f} TiB; "
          f"{len(resources['above_memory_budget'])} rows exceed the {budget / 1024**3:.1f} GiB RAM admission budget", flush=True)
    if args.dry_run:
        print(f"{len(manifest['entries'])} rows x {len(policies)} checkpoints; no training or benchmark execution")
        print(f'MLIR executor: {args.executor_implementation}; {args.threads} physical cores per benchmark')
        for p in policies:
            print(p['label'], p['implementation'], p['checkpoint'])
        return 0
    runtime.load_environment()
    for key in (CONTEXT_ENV, THREADS_ENV):
        os.environ.pop(key, None)
    python = str(Path(os.environ['CONDA_ENV']) / 'bin/python')
    output = args.output.resolve()
    if output.is_relative_to((ROOT / 'data').resolve()):
        raise ValueError('Evaluation output must be outside data/')
    executor_sources = {implementation: source_fingerprint(implementation)
                        for implementation in sorted({p['executor_implementation'] for p in policies})}
    protocol = dict(schema_version=2, measurement_protocol=COMPARISON_PROTOCOL,
        input_protocol=INPUT_PROTOCOL,
        mode='schedule_only' if args.schedule_only else 'paired_evaluation',
        resource_protocol=RESOURCE_PROTOCOL, execution_threads=args.threads,
        execution_runtime_sources=execution_runtime_fingerprint(), evaluator_sha256=digest(__file__),
        timing_basis=None if args.schedule_only else 'host_latency_ns',
        inventory_sha256=manifest['inventory_sha256'], manifest_sha256=digest(args.manifest),
        cpu_model=cpu_model(), allocated_cpus=cpus, threads=args.threads, workers=args.workers,
        memory_budget_bytes=budget,
        max_source_mib=args.max_source_mib, minimum_memory_gib=args.minimum_memory_gib,
        seed=args.seed, warmup=args.warmup, repeats=args.repeats, trials=args.trials,
        correctness_cases=args.correctness_cases, rtol=args.rtol, atol=args.atol,
        reference_level='framework_and_original_mlir' if args.framework_reference else 'original_mlir_equivalence',
        executor_implementation=args.executor_implementation, preprocess='standard',
        executor_sources=executor_sources, compiler=compiler_fingerprint(),
        runner_sha256=digest(ROOT / 'scripts/utils/benchmark_runtime.py'),
        backend_sha256=digest(ROOT / 'scripts/utils/benchmark_backends.py'),
        resource_estimates=resources,
        checkpoints=[dict(p, sha256=digest(p['checkpoint']),
                          config_sha256=digest(p['config']),
                          agent_sources=source_fingerprint(p['implementation'])) for p in policies])
    campaign = output / 'campaign.json'
    if not campaign.exists() and output.exists() and any(output.iterdir()):
        raise ValueError('Existing evaluation output lacks campaign provenance; choose a new --output')
    if campaign.exists() and json.loads(campaign.read_text()) != protocol:
        raise ValueError('Comparison settings/hardware/checkpoints changed; choose another --output')
    campaign_id = hashlib.sha256(json.dumps(protocol, sort_keys=True,
                                           separators=(',', ':')).encode()).hexdigest()
    if campaign.exists():
        validate_existing_artifacts(output, campaign_id)
    write_json(campaign, protocol)
    all_rows, compatibility = [], {}
    write_evaluation_schedules(output, manifest['entries'], policies, all_rows)

    def launch(mode, spec, dest, slot, method=None):
        path = dest / 'result.json'
        task = dict(mode=mode, config=dict(spec, worker_script=str(Path(__file__).resolve())),
                    out=str(dest), cpus=slot)
        if method:
            task['method'] = method
        request = stage_request(task)
        if path.exists():
            validate_record(path, campaign_id, request)
            previous = json.loads(path.read_text())
            if previous.get('status') in ('prepared', 'scheduled', 'measured', 'compatible') or not args.retry_failed:
                return previous
        elif dest.exists() and any(dest.iterdir()):
            raise ValueError(f'Incomplete artifact lacks provenance: {dest}; choose a new --output')
        result = runtime.launch(task, python, args.timeout, len(slot))
        run = Path(spec['run'])
        dependencies = [path for path in run.iterdir() if path.is_file()] if run.exists() else []
        dependencies.append(Path(spec['policy_config_path']))
        if spec.get('ir_path'):
            dependencies.append(Path(spec['ir_path']))
        record_artifacts(path, campaign_id, request, dependencies)
        return result

    for policy in policies:
        policy_root = output / 'checkpoints' / policy['label']
        cfg = json.loads(Path(policy['config']).read_text())
        cfg.update(implementation=policy['implementation'], dask_node_count=0,
                   results_dir=str(policy_root / 'policy_logs'), execution_threads=args.threads,
                   main_exec_data_file='', json_file='', eval_json_file='')
        policy_path = policy_root / 'policy_config.json'
        write_json(policy_path, cfg)
        fixture_key = policy['implementation'] + '_' + digest(policy['config'])[:16]
        fixture_root = output / 'fixtures' / fixture_key
        fixture_config = fixture_root / 'policy_config.json'
        write_json(fixture_config, dict(cfg, results_dir=str(fixture_root / 'policy_logs')))
        base_spec = dict(implementation=policy['implementation'],
            executor_implementation=policy['executor_implementation'],
            checkpoint=policy['checkpoint'], policy_config_path=str(policy_path), seed=args.seed,
            benchmark_input_protocol=INPUT_PROTOCOL,
            threads=args.threads, execution_threads=args.threads,
            correctness_cases=args.correctness_cases, warmup=args.warmup,
            repeats=args.repeats, rtol=args.rtol, atol=args.atol, preprocess='standard',
            max_source_mib=args.max_source_mib, max_input_mib=budget / 1024**2, max_steps=100000,
            perf=False, profile_seconds=0, profile_repeats=0, run=str(policy_root))
        compatible = launch('checkpoint', base_spec, policy_root / 'compatibility', cpus[:1])
        compatibility[policy['label']] = compatible
        print(policy['label'], compatible['status'], compatible.get('reason', ''), flush=True)

        def evaluate(entry, slot):
            case = policy_root / entry['id']
            saved = case / 'evaluation.json'
            request = dict(checkpoint=policy['label'], entry=entry, threads=args.threads,
                           mode=protocol['mode'])
            if digest(entry['source']) != entry['sha256']:
                raise ValueError(f"Source changed: {entry['source']}")
            if saved.exists():
                validate_record(saved, campaign_id, request)
                result = json.loads(saved.read_text())
                if result.get('status') in ('valid', 'scheduled') or not args.retry_failed:
                    return result
            row = dict(benchmark=entry['id'], original_benchmark=entry['benchmark'], dataset=entry['dataset'],
                       category=entry.get('category', 'unknown'), source_sha256=entry['sha256'],
                       operation_types=entry['operation_types'], checkpoint=policy['label'],
                       implementation=policy['implementation'], executor_implementation=policy['executor_implementation'],
                       measurement_protocol=COMPARISON_PROTOCOL, resource_protocol=RESOURCE_PROTOCOL,
                       campaign_sha256=campaign_id, mode=protocol['mode'], timing_basis=protocol['timing_basis'],
                       threads=args.threads, execution_threads=args.threads,
                       assigned_physical_cpus=slot, cpu_model=protocol['cpu_model'], speedup=None)
            if compatible.get('status') != 'compatible':
                result = dict(row, status='incompatible', reason=compatible.get('reason'))
                write_json(saved, result)
                record_artifacts(saved, campaign_id, request)
                return result
            fixtures = fixture_root / entry['id']
            spec = dict(base_spec, row=entry, name=Path(entry['benchmark']).stem,
                        source=entry['source'], run=str(fixtures), cpus=slot)
            prepare_spec = dict(spec, policy_config_path=str(fixture_config))
            prepare_spec.pop('checkpoint')  # Fixtures depend on config/preprocessing, not policy weights.
            prepared = launch('prepare', prepare_spec, fixtures / 'preparation', slot)
            if prepared.get('status') != 'prepared':
                result = dict(row, status='preparation_failed', reason=prepared.get('reason'))
            else:
                prepared_spec = json.loads((fixtures / 'manifest.json').read_text())
                if digest(fixtures / 'inputs.npz') != prepared_spec['inputs_sha256']:
                    raise ValueError('Saved input fixtures changed')
                if digest(fixtures / 'prepared.mlir') != prepared_spec['prepared_sha256'] \
                        or prepared_spec['source_sha256'] != entry['sha256']:
                    raise ValueError('Saved prepared MLIR source changed')
                spec.update(inputs=prepared_spec['inputs'], reference_error=prepared_spec.get('reference_error'))
                schedule = launch('schedule', spec, case / 'schedule', slot)
                if schedule.get('status') != 'scheduled':
                    result = dict(row, status='scheduling_failed', reason=schedule.get('reason'))
                elif schedule.get('schedule_status') != 'applied':
                    result = dict(row, status='partial_schedule', reason='Some selected transformations fell back')
                elif args.schedule_only:
                    result = dict(row, status='scheduled', fixture_sha256=prepared_spec['inputs_sha256'],
                                  schedule_artifacts=str(case / 'schedule'))
                else:
                    trials = []
                    for trial in range(args.trials):
                        paths = {m: case / f'trial_{trial + 1}' / m for m in ('mlir_baseline', 'mlir_rl', 'torch_eager')}
                        methods = ['mlir_baseline', 'mlir_rl'] + (['torch_eager'] if args.framework_reference else [])
                        random.Random(f'{args.seed}:{entry["id"]}:{trial}').shuffle(methods)
                        measured = {}
                        for method in methods:
                            measured[method] = launch('measure', dict(spec,
                                ir_path=str(case / 'schedule/scheduled.mlir') if method == 'mlir_rl' else str(fixtures / 'prepared.mlir')),
                                paths[method], slot, method)
                        if any(m.get('status') != 'measured' for m in measured.values()):
                            trials.append(dict(status='measurement_failed', results=measured))
                            continue
                        if not all(matching_mlir_resources(measured[method], slot, args.threads)
                                   for method in ('mlir_baseline', 'mlir_rl')):
                            trials.append(dict(status='resource_mismatch', results=measured))
                            continue
                        check = runtime.compare(paths['mlir_baseline'] / 'outputs.npz', paths['mlir_rl'] / 'outputs.npz', spec)
                        if args.framework_reference:
                            check['passed'] &= runtime.compare(paths['mlir_baseline'] / 'outputs.npz', paths['torch_eager'] / 'outputs.npz', spec)['passed']
                        baseline = measured['mlir_baseline']['latency']['median_ns']
                        candidate = measured['mlir_rl']['latency']['median_ns']
                        if any(not isinstance(value, (int, float)) or isinstance(value, bool)
                               or not math.isfinite(value) or value <= 0 for value in (baseline, candidate)):
                            trials.append(dict(status='invalid_timing', results=measured))
                            continue
                        trials.append(dict(status='valid' if check['passed'] else 'incorrect',
                            baseline_ns=baseline, candidate_ns=candidate,
                            speedup=baseline / candidate if check['passed'] else None, output_check=check,
                            baseline_internal_ns=measured['mlir_baseline']['internal_latency']['median_ns'],
                            candidate_internal_ns=measured['mlir_rl']['internal_latency']['median_ns'],
                            assigned_physical_cpus=slot,
                            baseline_openmp_placement=measured['mlir_baseline']['openmp_placement'],
                            candidate_openmp_placement=measured['mlir_rl']['openmp_placement']))
                    result = dict(row, fixture_sha256=prepared_spec['inputs_sha256'],
                                  reference_level=protocol['reference_level'], **aggregate_trials(trials, args.trials))
            write_json(saved, result)
            dependencies = [path for path in fixtures.iterdir() if path.is_file()] if fixtures.exists() else []
            record_artifacts(saved, campaign_id, request, dependencies)
            print(policy['label'], entry['id'], result['status'], flush=True)
            return result

        try:
            results = parallel_map(manifest['entries'], evaluate, cpus, threads=args.threads,
                memory_bytes=budget, workers=args.workers,
                estimate=lambda e: estimates[e['id']])
        finally:
            write_evaluation_schedules(output, manifest['entries'], policies, all_rows)
        for entry, result in zip(manifest['entries'], results):
            if 'checkpoint' not in result:
                result.update(checkpoint=policy['label'], benchmark=entry['id'], speedup=None,
                    category=entry.get('category', 'unknown'), dataset=entry['dataset'],
                    threads=args.threads, execution_threads=args.threads,
                    resource_protocol=RESOURCE_PROTOCOL, measurement_protocol=COMPARISON_PROTOCOL)
        all_rows.extend(results)
        write_evaluation_schedules(output, manifest['entries'], policies, all_rows)
        write_json(output / 'evaluations.json', all_rows)
        write_json(output / 'checkpoint_compatibility.json', compatibility)
    summary = (dict(scheduled=sum(row['status'] == 'scheduled' for row in all_rows),
                    failed=sum(row['status'] != 'scheduled' for row in all_rows), speedup=None)
               if args.schedule_only else comparison_summary(all_rows))
    summary['measurement_protocol'] = COMPARISON_PROTOCOL
    summary['mode'] = protocol['mode']
    summary['evaluation_scope'] = manifest['evaluation_scope']
    write_json(output / 'summary.json', summary)
    columns = ['checkpoint', 'benchmark', 'dataset', 'category', 'operation_types', 'status', 'speedup',
               'baseline_ns', 'candidate_ns', 'valid_trials', 'attempted_trials',
               'reference_level', 'fixture_sha256', 'measurement_protocol', 'timing_basis', 'threads', 'cpu_model',
               'resource_protocol', 'executor_implementation', 'mode']
    with (output / 'comparison.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(all_rows)
    print(output / 'comparison.csv')
    expected_status = 'scheduled' if args.schedule_only else 'valid'
    return 0 if all(r['status'] == expected_status for r in all_rows) else 1


if __name__ == '__main__':
    if sys.argv[1:] == ['_worker']:
        worker(json.load(sys.stdin))
    else:
        sys.exit(main())
