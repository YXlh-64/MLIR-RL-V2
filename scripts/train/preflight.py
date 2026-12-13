"""Validate canonical V6 execution evidence before importing an agent.

The shell launcher invokes this entry point inside its bound Slurm step. Legacy
explicit configurations retain their existing launch behavior unless they opt
into require_execution_sanity.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.utils.benchmark_data import (RESOURCE_PROTOCOL, compiler_fingerprint,
    digest, execution_runtime_fingerprint, positive_execution_threads, source_fingerprint)
from scripts.utils.benchmark_resources import allocated_cpus, cpu_model, validate_training_baseline

SANITY_SOURCES = ('scripts/utils/check_execution.py',
                  'scripts/utils/benchmark_runtime.py')


def _path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def validate_start(config_path, implementation, sanity_output, *, canonical=False, resume=None):
    config_path = _path(config_path)
    config = json.loads(config_path.read_text())
    required = canonical or config.get('require_execution_sanity', False)
    if not required:
        return config
    if implementation != 'rl_autoschedular_v6' or config.get('implementation') != implementation:
        raise ValueError('Canonical execution preflight requires the matching V6 configuration')
    if os.getenv('FORCE_NEW'):
        raise ValueError('FORCE_NEW cannot overwrite canonical V6 outputs; use --resume or a fresh RUN_ROOT')
    threads = positive_execution_threads(config.get('execution_threads'))
    try:
        positive_execution_threads(config.get('nb_iterations'))
    except ValueError as error:
        raise ValueError('nb_iterations must be a positive integer') from error
    if config.get('main_exec_data_file'):
        raise ValueError('Canonical V6 training requires a fresh isolated timing cache')
    backend = config.get('execution_backend', 'local')
    if backend not in ('local', 'dask'):
        raise ValueError('execution_backend must be local or dask')
    remote = backend == 'dask'
    if remote:
        try:
            target_workers = positive_execution_threads(config.get('dask_benchmark_workers', 2))
        except ValueError as error:
            raise ValueError('dask_benchmark_workers must be a positive integer; select local explicitly for local execution') from error
        try:
            minimum_workers = positive_execution_threads(config.get('dask_benchmark_min_workers', 1))
        except ValueError as error:
            raise ValueError('dask_benchmark_min_workers must be a positive integer') from error
        if minimum_workers > target_workers:
            raise ValueError('dask_benchmark_min_workers must not exceed dask_benchmark_workers')
    else:
        cpus = allocated_cpus()
        if len(cpus) < threads:
            raise ValueError(f'{threads} physical cores per benchmark requested; only {len(cpus)} available')
    manifest_path = _path(config.get('benchmark_manifest') or config['single_operations_manifest'])
    manifest = json.loads(manifest_path.read_text())
    metadata = validate_training_baseline(config['json_file'], manifest, expected_threads=threads,
        expected_input_protocol=config.get('benchmark_input_protocol'), expected_input_seed=config.get('seed'),
        expected_manifest_sha256=digest(manifest_path), check_cpu_model=not remote)
    # The GPU driver schedules policies. Remote workers validate the baseline CPU
    # model on their own allocations before they admit any compiler benchmark.
    benchmark_cpu = metadata.get('cpu_model') if remote else cpu_model()
    if not isinstance(benchmark_cpu, str) or not benchmark_cpu:
        raise ValueError('Baseline metadata lacks the benchmark worker CPU model')
    expected = dict(status='verified', execution_threads=threads,
        cpu_model=benchmark_cpu, resource_protocol=RESOURCE_PROTOCOL,
        execution_runtime_sources=execution_runtime_fingerprint(),
        agent_sources=source_fingerprint(implementation), compiler=compiler_fingerprint(),
        configuration_sha256=digest(config_path), manifest_sha256=digest(manifest_path),
        sanity_sources={name: digest(ROOT / name) for name in SANITY_SOURCES})
    result_path = _path(sanity_output) / 'result.json'
    if not result_path.is_file():
        raise RuntimeError(f'Matching sanity evidence is missing: {result_path}; run the shared execution check first')
    sanity = json.loads(result_path.read_text())
    for key, value in expected.items():
        if sanity.get(key) != value:
            raise RuntimeError(f'Sanity is failed or stale ({key}); rerun the shared execution check before training')
    if not resume:
        result_dir = _path(config['results_dir'])
        models = result_dir / 'models'
        progress = result_dir / 'train_results.json'
        if any(models.glob('*.pt')) or progress.is_file() and progress.stat().st_size > 2:
            raise ValueError('Existing training results/checkpoints found; use --resume or a fresh RUN_ROOT')
    return config


def run_training(*, gpu=False):
    """Replace preflight so training receives Slurm signals without a supervisor."""
    # This request is consumed only by the training entry point. Benchmark
    # workers still hide CUDA and never execute that entry point.
    os.environ['MLIR_RL_POLICY_DEVICE'] = 'cuda' if gpu else 'cpu'
    if gpu:
        subprocess.run([sys.executable, '-c',
            'import torch; assert torch.cuda.is_available(), "--gpu requires an allocated visible CUDA GPU"'],
            check=True)
    else:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.execv(sys.executable, [sys.executable, str(ROOT / 'scripts/train/train.py')])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--implementation', required=True)
    parser.add_argument('--sanity-output', type=Path, required=True)
    parser.add_argument('--canonical', action='store_true')
    device = parser.add_mutually_exclusive_group()
    device.add_argument('--gpu', dest='policy_device', action='store_const', const='cuda')
    device.add_argument('--cpu', dest='policy_device', action='store_const', const='cpu')
    args = parser.parse_args(argv)
    os.environ['CONFIG_FILE_PATH'] = str(_path(args.config))
    os.environ['AUTOSCHEDULER_IMPL'] = args.implementation
    validate_start(args.config, args.implementation, args.sanity_output,
        canonical=args.canonical, resume=os.getenv('RESUME_FROM'))
    requested = args.policy_device or ('cuda' if args.implementation == 'rl_autoschedular_v6' else 'cpu')
    return run_training(gpu=requested == 'cuda')


if __name__ == '__main__':
    sys.exit(main())
