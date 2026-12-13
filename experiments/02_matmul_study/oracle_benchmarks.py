"""Paired, checked BLIS/OpenBLAS measurements of the frozen held-out campaign."""
from __future__ import annotations

import argparse
import csv
import ctypes
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import socket
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.utils import benchmark_runtime as runtime
from scripts.utils.benchmark_data import compiler_fingerprint, digest, positive_execution_threads, source_fingerprint, write_json
from scripts.utils.benchmark_resources import allocated_cpus, cpu_model

EXPERIMENT = Path(__file__).resolve().parent
METHODS = ('mlir_rl', 'blis', 'openblas')
LABELS = dict(mlir_rl='rl', blis='blis', openblas='openblas')


def matmul_spec(code):
    """Use the existing MLIR/SSA translator, accepting exactly A@B+C."""
    from scripts.utils.benchmark_backends import reference_plan
    from mlir.ir import Context, Module
    plan, constants = reference_plan(code)
    ops = [n for n in plan['nodes'] if n['op'] not in ('timer', 'arith.subi')]
    if constants or len(ops) != 1 or ops[0]['op'] != 'linalg.matmul':
        raise ValueError('Expected one standalone linalg.matmul')
    op = ops[0]
    if op['args'] != ['a0', 'a1', 'a2'] or plan['outputs'] != [op['id']]:
        raise ValueError('Expected direct A, B, C arguments and the MatMul output')
    inputs = plan['inputs']
    if len(inputs) != 3 or any(len(a['shape']) != 2 for a in inputs):
        raise ValueError('Expected three rank-two matrix arguments')
    dtype = inputs[0]['dtype']
    if dtype not in ('float32', 'float64') or any(a['dtype'] != dtype for a in inputs):
        raise ValueError('Only matching f32/f64 inputs and accumulation are supported')
    (m, k), (kb, n), c = [a['shape'] for a in inputs]
    if k != kb or c != [m, n] or min(m, n, k) <= 0:
        raise ValueError('Inconsistent MatMul dimensions')
    # Check the actual named operation, including any explicit indexing maps.
    with Context():
        module = Module.parse(code)
        main = next(f for f in module.body.operations if f.operation.name == 'func.func'
                    and len(f.regions[0].blocks))
        matmul = next(o for o in main.regions[0].blocks[0].operations
                      if o.operation.name == 'linalg.matmul')
        maps = [str(a) for a in matmul.attributes['linalg.memoized_indexing_maps']]
        expected = ['affine_map<(d0, d1, d2) -> (d0, d2)>',
                    'affine_map<(d0, d1, d2) -> (d2, d1)>',
                    'affine_map<(d0, d1, d2) -> (d0, d1)>']
        if maps != expected:
            raise ValueError('Unsupported MatMul indexing maps')
        body = list(matmul.regions[0].blocks[0].operations)
        if [o.operation.name for o in body] != ['arith.mulf', 'arith.addf', 'linalg.yield']:
            raise ValueError('Nonstandard MatMul accumulation region')
        a, b, accumulator = matmul.regions[0].blocks[0].arguments
        if (set(body[0].operands) != {a, b} or
                set(body[1].operands) != {body[0].results[0], accumulator} or
                list(body[2].operands) != [body[1].results[0]]):
            raise ValueError('MatMul region does not implement A*B+C')
    return dict(M=m, N=n, K=k, dtype=dtype, layout='row_major',
                strides_elements=[[k, 1], [n, 1], [n, 1]],
                alpha=1, beta=1, transpose_a=False, transpose_b=False,
                semantics='C_out = A @ B + C_in', inputs=inputs)


def aggregate(trials, expected, methods=METHODS):
    valid = [t for t in trials if t.get('status') == 'valid' and all(
        isinstance(v, (float, int)) and math.isfinite(v) and v > 0
        for v in [t.get('baseline_ns')] + [t.get('latencies_ns', {}).get(m) for m in methods])]
    complete = len(valid) == expected == len(trials)
    result = dict(status='valid' if complete else 'failed_trials',
                  valid_trials=len(valid), attempted_trials=len(trials))
    for method in methods:
        label = LABELS[method]
        result[f'{label}_speedup'] = statistics.median(
            t['baseline_ns'] / t['latencies_ns'][method] for t in valid) if complete else None
        result[f'{label}_ns'] = statistics.median(
            t['latencies_ns'][method] for t in valid) if complete else None
    result['baseline_ns'] = statistics.median(t['baseline_ns'] for t in valid) if complete else None
    if {'mlir_rl', 'blis'}.issubset(methods):
        for label, numerator, denominator in [('blis_over_rl', 'mlir_rl', 'blis'),
                                               ('rl_over_blis', 'blis', 'mlir_rl')]:
            result[f'{label}_speedup'] = statistics.median(
                t['latencies_ns'][numerator] / t['latencies_ns'][denominator]
                for t in valid) if complete else None
    return result


def measurement_slot(threads):
    threads = positive_execution_threads(threads)
    cpus = allocated_cpus()
    if len(cpus) < threads:
        raise ValueError(f'Oracle requires {threads} allocated physical cores; only {len(cpus)} available')
    return cpus[:threads]


class LibraryRunner:
    """CBLAS LP64 call with the same reset/correctness/host timer as MLIRRunner."""
    def __init__(self, config, method, out, progress):
        import numpy as np
        self.np, self.spec, self.out = np, config['matmul'], Path(out)
        self.method = method
        self.library = ctypes.CDLL(config['libraries'][method], mode=ctypes.RTLD_LOCAL)
        lib = self.library
        if method == 'blis':
            lib.bli_thread_set_num_threads.argtypes = [ctypes.c_int64]
            lib.bli_thread_set_num_threads(config['threads'])
            lib.bli_thread_get_num_threads.restype = ctypes.c_int64
            self.info = dict(threads=lib.bli_thread_get_num_threads())
            probe = ctypes.CDLL(config['blis_metadata'], mode=ctypes.RTLD_LOCAL)
            probe.oracle_blis_metadata.argtypes = [ctypes.c_int]
            probe.oracle_blis_metadata.restype = ctypes.c_char_p
            self.info.update(json.loads(probe.oracle_blis_metadata(self.spec['dtype'] == 'float64')))
            if self.info['blas_integer_bytes'] != 4:
                raise ValueError('CBLAS runner requires LP64 BLIS')
            self.info['context_scope'] = 'Configured native GEMM kernel/block sizes; not a per-call kernel trace. Small/sup dispatch may choose other kernels.'
        else:
            lib.openblas_set_num_threads.argtypes = [ctypes.c_int]
            lib.openblas_set_num_threads(config['threads'])
            lib.openblas_get_num_threads.restype = ctypes.c_int
            self.info = dict(threads=lib.openblas_get_num_threads())
            for key in ('config', 'corename'):
                function = getattr(lib, f'openblas_get_{key}')
                function.restype = ctypes.c_char_p
                self.info[key] = function().decode()
            if 'USE64BITINT' in self.info['config']:
                raise ValueError('CBLAS runner requires LP64 OpenBLAS')
        if self.info['threads'] != config['threads']:
            raise ValueError('Library thread count differs from evaluation')
        self.info.update(path=config['libraries'][method], sha256=digest(config['libraries'][method]))
        write_json(self.out / 'library.json', self.info)
        scalar = ctypes.c_double if self.spec['dtype'] == 'float64' else ctypes.c_float
        self.gemm = getattr(lib, 'cblas_dgemm' if scalar == ctypes.c_double else 'cblas_sgemm')
        self.gemm.restype = None
        self.gemm.argtypes = [ctypes.c_int] * 6 + [scalar, ctypes.c_void_p, ctypes.c_int,
                            ctypes.c_void_p, ctypes.c_int, scalar, ctypes.c_void_p, ctypes.c_int]

    def reset(self, arrays):
        if not hasattr(self, 'inputs'):
            self.inputs = [self.np.array(a, copy=True, order='C') for a in arrays]
            m, n, k = (self.spec[key] for key in ('M', 'N', 'K'))
            a, b, c = [ctypes.c_void_p(a.ctypes.data) for a in self.inputs]
            self.args = (101, 111, 111, m, n, k, 1, a, k, b, n, 1, c, n)
        else:
            for target, source in zip(self.inputs, arrays):
                self.np.copyto(target, source)

    def call(self):
        self.gemm(*self.args)

    def snapshot(self):
        return [self.inputs[2].copy()]

    def release(self, value):
        pass

    def artifacts(self):
        return dict(library=self.info, matmul=self.spec)


def measure(config, method, out, progress):
    runtime.measure(config, method, out, progress,
                    runner_type=LibraryRunner if method in ('blis', 'openblas') else None)
    if method in ('blis', 'openblas'):
        # Unoptimized einsum uses NumPy's scalar contraction, not a BLAS GEMM.
        # Check outside all timing windows, in higher precision than the inputs.
        import numpy as np
        with np.load(Path(config['run']) / 'inputs.npz') as inputs, np.load(Path(out) / 'outputs.npz') as outputs:
            errors, passed = [], True
            for case in range(config['correctness_cases']):
                dtype = np.float64 if config['matmul']['dtype'] == 'float32' else np.longdouble
                a, b, c = [inputs[f'case_{case}_a{i}'].astype(dtype) for i in range(3)]
                reference = np.einsum('ik,kj->ij', a, b, optimize=False) + c
                result = outputs[f'case_{case}_out_0']
                passed &= bool(np.isfinite(result).all() and np.allclose(
                    result, reference, rtol=config['rtol'], atol=config['atol']))
                errors.append(float(np.max(np.abs(result - reference))))
        progress.result['independent_reference'] = dict(passed=passed, max_abs_error=max(errors),
            method='NumPy einsum optimize=False; f64 accumulation for f32, longdouble for f64',
            accumulator_mantissa_bits=np.finfo(dtype).nmant + 1)


def preflight(evaluation, manifest):
    campaign = json.loads((evaluation / 'campaign.json').read_text())
    positive_execution_threads(campaign['threads'])
    if campaign['workers'] != 1:
        raise ValueError('This experiment expects a saved single-worker evaluation')
    schedule_only = campaign.get('mode') == 'schedule_only'
    if campaign['timing_basis'] != (None if schedule_only else 'host_latency_ns'):
        raise ValueError('Unsupported saved timing basis')
    if digest(manifest) != campaign['manifest_sha256']:
        raise ValueError('Held-out manifest differs from the completed evaluation')
    entries = json.loads(manifest.read_text())['entries']
    saved = json.loads((evaluation / 'evaluations.json').read_text())
    policy = campaign['checkpoints'][0]
    if len(campaign['checkpoints']) != 1 or len({r['benchmark'] for r in saved}) != len(entries):
        raise ValueError('Expected exactly one complete saved policy evaluation')
    fixture_root = evaluation / 'fixtures'
    if campaign.get('schema_version', 1) >= 2:
        from scripts.eval.evaluate_benchmarks import validate_existing_artifacts
        campaign_id = hashlib.sha256(json.dumps(campaign, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        validate_existing_artifacts(evaluation, campaign_id)
        if digest(policy['config']) != policy['config_sha256']:
            raise ValueError('Evaluated policy configuration changed')
        fixture_root /= policy['implementation'] + '_' + policy['config_sha256'][:16]
    records = {r['benchmark']: r for r in saved}
    cases = []
    for entry in entries:
        record = records[entry['id']]
        if record['status'] != ('scheduled' if schedule_only else 'valid') or entry['split'] != 'eval':
            raise ValueError(f"Not a valid held-out evaluation: {entry['id']}")
        fixture = fixture_root / entry['id']
        config = json.loads((fixture / 'manifest.json').read_text())
        if any(config[k] != campaign[k] for k in
               ('threads', 'seed', 'warmup', 'repeats', 'correctness_cases', 'rtol', 'atol')):
            raise ValueError('Fixture protocol differs from the completed evaluation')
        schedule = evaluation / 'checkpoints' / policy['label'] / entry['id'] / 'schedule'
        if digest(entry['source']) != entry['sha256'] or config['source_sha256'] != entry['sha256']:
            raise ValueError(f"Source changed: {entry['id']}")
        for filename, key in [('inputs.npz', 'inputs_sha256'), ('prepared.mlir', 'prepared_sha256')]:
            if digest(fixture / filename) != config[key]:
                raise ValueError(f"Saved fixture changed: {entry['id']}/{filename}")
        if config['inputs_sha256'] != record['fixture_sha256']:
            raise ValueError('Fixture differs from evaluated RL inputs')
        if json.loads((schedule / 'result.json').read_text()).get('schedule_status') != 'applied':
            raise ValueError('Saved RL schedule was not fully applied')
        semantics = matmul_spec(Path(entry['source']).read_text())
        if semantics != matmul_spec((fixture / 'prepared.mlir').read_text()):
            raise ValueError('Prepared and original MLIR semantics differ')
        if semantics['inputs'] != config['inputs'] or any(int(entry[k]) != semantics[k] for k in ('M', 'N', 'K')):
            raise ValueError('MLIR shapes differ from prepared inventory')
        cases.append(dict(entry=entry, config=config, matmul=semantics,
                          baseline=str(fixture / 'prepared.mlir'),
                          scheduled=str(schedule / 'scheduled.mlir'),
                          scheduled_sha256=digest(schedule / 'scheduled.mlir'),
                          prior_rl_status=record['status'],
                          prior_rl_speedup=record.get('speedup') if not schedule_only else None))
    if digest(policy['checkpoint']) != policy['sha256']:
        raise ValueError('Evaluated checkpoint changed')
    return campaign, cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, default=EXPERIMENT / 'results/evaluation/model_1000/evaluation')
    parser.add_argument('--manifest', type=Path, default=EXPERIMENT / 'results/eval/manifest.json')
    parser.add_argument('--output', type=Path, default=EXPERIMENT / 'results/oracles/model_1000')
    parser.add_argument('--blis', type=Path, default=EXPERIMENT / 'deps/blis/lib/libblis.so')
    parser.add_argument('--openblas', type=Path, default=Path(sys.prefix) / 'lib/libopenblas.so.0')
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS,
                        help='Methods to measure; unselected libraries are not required')
    parser.add_argument('--timeout', type=float, default=600, help='Wall-time limit per native measurement worker in seconds')
    parser.add_argument('--preflight', action='store_true', help='Validate all MLIR inputs and saved evaluation; no compilation or measurements')
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    if len(set(args.methods)) != len(args.methods):
        parser.error('--methods must not contain duplicates')
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('--timeout must be finite and positive')
    methods = tuple(args.methods)
    runtime.load_environment()
    campaign, cases = preflight(args.evaluation.resolve(), args.manifest.resolve())
    print(f"Validated {len(cases)} exact held-out benchmarks; f32/f64, A@B+C, row-major", flush=True)
    if args.preflight:
        return 0
    if cpu_model() != campaign['cpu_model']:
        raise ValueError(f"CPU differs from evaluation: {cpu_model()} vs {campaign['cpu_model']}")
    if compiler_fingerprint() != campaign['compiler']:
        raise ValueError('Compiler differs from the saved policy evaluation')
    policy = campaign['checkpoints'][0]
    executor = policy.get('executor_implementation', campaign['executor_implementation'])
    if executor == 'auto':
        executor = policy['implementation']
    expected_sources = campaign['executor_sources']
    if executor in expected_sources:
        expected_sources = expected_sources[executor]
    if source_fingerprint(executor) != expected_sources:
        raise ValueError('MLIR executor sources differ from the saved policy evaluation')
    libraries = {m: str(p.resolve(strict=True)) for m, p in [('blis', args.blis), ('openblas', args.openblas)]
                 if m in methods}
    probe = EXPERIMENT / 'deps/blis/lib/blis_metadata.so'
    slot = measurement_slot(campaign['threads'])
    protocol = dict(measurement_protocol=campaign['measurement_protocol'], timing_basis='host_latency_ns',
        cpu_model=cpu_model(), hostname=socket.gethostname(), threads=campaign['threads'], workers=1,
        methods=list(methods), timeout_seconds=args.timeout,
        executor_implementation=executor, executor_sources=expected_sources,
        seed=campaign['seed'], warmup=campaign['warmup'], repeats=campaign['repeats'],
        trials=campaign['trials'], correctness_cases=campaign['correctness_cases'],
        rtol=campaign['rtol'], atol=campaign['atol'], compiler=campaign['compiler'],
        evaluation=str(args.evaluation.resolve()), evaluation_campaign_sha256=digest(args.evaluation / 'campaign.json'),
        source_evaluation_mode=campaign.get('mode', 'paired_evaluation'),
        source_evaluation_timing_basis=campaign['timing_basis'],
        manifest_sha256=digest(args.manifest), libraries={m:dict(path=p, sha256=digest(p)) for m,p in libraries.items()},
        blis_metadata_sha256=digest(probe) if 'blis' in methods else None, script_sha256=digest(__file__),
        runtime_sha256=digest(runtime.__file__),
        backend_sha256=digest(ROOT / 'scripts/utils/benchmark_backends.py'),
        cases=[dict(id=c['entry']['id'], source_sha256=c['entry']['sha256'],
                    scheduled_sha256=c['scheduled_sha256'], inputs_sha256=c['config']['inputs_sha256'],
                    prior_rl_status=c['prior_rl_status']) for c in cases],
        speedup_aggregation='median of per-trial ratios; common paired baseline for all selected methods',
        correctness='Original MLIR equivalence on saved nonzero fixtures, plus higher-precision scalar NumPy reference for each library; not bitwise identity',
        latency_scope='Existing host timer around synchronous MLIR ExecutionEngine.invoke / CBLAS ctypes call; reset/copies/compilation excluded')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / '.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = output / 'campaign.json'
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError('Output belongs to another protocol/environment; choose a new --output directory')
    write_json(path, protocol)
    write_json(output / f"allocation_{os.getenv('SLURM_JOB_ID', 'local')}_{os.getenv('SLURM_STEP_ID', 'batch')}.json",
        dict(hostname=socket.gethostname(), job_id=os.getenv('SLURM_JOB_ID'),
             step_id=os.getenv('SLURM_STEP_ID'), allocated_cpus=sorted(os.sched_getaffinity(0)),
             measurement_cpus=slot, requested_cpus=os.getenv('SLURM_CPUS_PER_TASK'),
             requested_memory=os.getenv('SLURM_MEM_PER_NODE')))
    schedule_report = args.evaluation / 'SCHEDULE.md'
    if schedule_report.exists():
        (output / 'SCHEDULE.md').write_text(schedule_report.read_text())
    results = []
    for case in cases:
        entry = case['entry']
        directory = output / 'benchmarks' / entry['id']
        saved = directory / 'evaluation.json'
        if saved.exists() and (json.loads(saved.read_text())['status'] == 'valid' or not args.retry_failed):
            results.append(json.loads(saved.read_text()))
            continue
        config = dict(case['config'], cpus=slot, threads=campaign['threads'], libraries=libraries,
            blis_metadata=str(probe), matmul=case['matmul'],
            worker_script=str(Path(__file__).resolve()), perf=False, profile_seconds=0, profile_repeats=0)
        trials = []
        for trial in range(campaign['trials']):
            order = ['mlir_baseline', *methods]
            random.Random(f"{campaign['seed']}:{entry['id']}:{trial}:oracle").shuffle(order)
            paths = {m: directory / f'trial_{trial+1}' / m for m in order}
            measured = {}
            for method in order:
                spec = dict(config, ir_path=case['scheduled'] if method == 'mlir_rl' else case['baseline'])
                measured[method] = runtime.launch(dict(mode='measure', method=method,
                    config=spec, out=str(paths[method]), cpus=slot), sys.executable, args.timeout, campaign['threads'])
            checks = {m: runtime.compare(paths['mlir_baseline'] / 'outputs.npz', paths[m] / 'outputs.npz', config)
                      for m in methods} if all(r['status'] == 'measured' for r in measured.values()) else {}
            reference_checks = {m: measured[m].get('independent_reference', dict(passed=False))
                                for m in libraries}
            valid = len(checks) == len(methods) and all(c['passed'] for c in [*checks.values(), *reference_checks.values()])
            trials.append(dict(status='valid' if valid else 'failed_or_incorrect', order=order,
                baseline_ns=measured['mlir_baseline'].get('latency', {}).get('median_ns'),
                latencies_ns={m:measured[m].get('latency', {}).get('median_ns') for m in methods},
                output_checks=checks, independent_reference=reference_checks,
                worker_status={m:r['status'] for m,r in measured.items()}))
        result = dict(benchmark=entry['benchmark'], dataset=entry['dataset'], id=entry['id'],
                      **{k:v for k,v in case['matmul'].items() if k != 'inputs'},
                      fixture_sha256=config['inputs_sha256'], prior_rl_speedup=case['prior_rl_speedup'],
                      prior_rl_status=case['prior_rl_status'],
                      **aggregate(trials, campaign['trials'], methods), trials=trials)
        write_json(saved, result)
        results.append(result)
        write_results(output, results, len(cases), methods)
        print(entry['benchmark'], result['status'], {LABELS[m]:result[f'{LABELS[m]}_speedup'] for m in methods}, flush=True)
    write_results(output, results, len(cases), methods)
    lock.close()
    return 0 if all(r['status'] == 'valid' for r in results) else 1


def write_results(output, results, expected, methods=METHODS):
    labels = [LABELS[m] for m in methods]
    fields = ['benchmark', 'dataset', 'M', 'N', 'K', *[f'{m}_speedup' for m in labels],
              'status', 'dtype', 'layout', 'baseline_ns', *[f'{m}_ns' for m in labels],
              'valid_trials', 'attempted_trials', 'fixture_sha256', 'prior_rl_speedup', 'prior_rl_status']
    if {'rl', 'blis'}.issubset(labels):
        fields.extend(['blis_over_rl_speedup', 'rl_over_blis_speedup'])
    with (output / 'oracle_speedups.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)
    valid = [r for r in results if r['status'] == 'valid']
    summary = dict(expected_benchmarks=expected, processed_benchmarks=len(results),
        common_valid_benchmarks=len(valid), complete=len(results) == expected and len(valid) == expected,
        geometric_speedups={m:math.exp(statistics.mean(math.log(r[f'{m}_speedup']) for r in valid))
                           if valid else None for m in labels},
        coverage='Same common-valid set for all selected methods; CSV row multiplicity preserved')
    if {'rl', 'blis'}.issubset(labels):
        for direction in ('blis_over_rl', 'rl_over_blis'):
            summary[f'geometric_{direction}_speedup'] = math.exp(statistics.mean(
                math.log(r[f'{direction}_speedup']) for r in valid)) if valid else None
    write_json(output / 'summary.json', summary)
    names = dict(rl='MLIR RL', blis='BLIS', openblas='OpenBLAS')
    lines = [f'Common numerically valid benchmarks: {len(valid)}/{expected}; processed: {len(results)}/{expected}.', '']
    for method, value in summary['geometric_speedups'].items():
        lines.append(f"- {names[method]} over unoptimized MLIR: {value:.6f}x" if value is not None
                     else f'- {names[method]} over unoptimized MLIR: unavailable')
    for key, label in [('geometric_blis_over_rl_speedup', 'BLIS over MLIR RL'),
                       ('geometric_rl_over_blis_speedup', 'MLIR RL over BLIS')]:
        if key in summary:
            value = summary[key]
            lines.append(f'- {label}: {value:.6f}x' if value is not None else f'- {label}: unavailable')
    (output / 'geometric_speedups.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    if sys.argv[1:] == ['_worker']:
        runtime.worker(json.load(sys.stdin), measure_benchmark=measure)
    else:
        raise SystemExit(main())
