"""Inventory selection, immutable staging, fingerprints and JSON artifacts.

Importing this module does not load a policy or initialize native bindings.
"""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
from utils.implementation import implementation_directory
from scripts.utils.benchmark_inputs import INPUT_PROTOCOL

ROOT = Path(__file__).resolve().parents[2]
TRAINING_PROTOCOL = 'v5_zero_inputs_two_internal_samples_v1'
CONSTRAINED_TRAINING_PROTOCOL = 'v6_constrained_inputs_two_internal_samples_v2'
COMPARISON_PROTOCOL = 'diagnosis_seeded_reset_warmup_v1'
RESOURCE_PROTOCOL = 'physical_cores_explicit_llvm_openmp_v1'


def training_measurement_protocol(config):
    protocol = config.get('benchmark_input_protocol')
    if protocol is None:
        return TRAINING_PROTOCOL
    if protocol != INPUT_PROTOCOL:
        raise ValueError(f'Unsupported benchmark_input_protocol: {protocol!r}')
    return CONSTRAINED_TRAINING_PROTOCOL


def execution_limits(config):
    """Inner native deadline and larger whole-worker deadline; legacy limits remain valid."""
    inner = positive_execution_threads(config.get('execution_timeout_seconds', 300))
    raw_outer = config.get('benchmark_timeout_seconds', max(600, inner + 300))
    if isinstance(raw_outer, bool):
        raise ValueError('benchmark_timeout_seconds must be finite and positive')
    outer = float(raw_outer)
    if not math.isfinite(outer) or outer <= 0:
        raise ValueError('benchmark_timeout_seconds must be finite and positive')
    if 'execution_timeout_seconds' in config and outer <= inner:
        raise ValueError('benchmark_timeout_seconds must exceed execution_timeout_seconds')
    return inner, outer


def positive_execution_threads(value):
    """Accept an explicit positive integer; do not truncate fractional budgets."""
    if isinstance(value, bool) or not isinstance(value, (int, str)) \
            or not re.fullmatch(r'[1-9][0-9]*', str(value)):
        raise ValueError('execution_threads must be a positive integer')
    return int(value)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + '\n')
    temporary.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def source_fingerprint(implementation):
    folder = implementation_directory(implementation)
    return {str(p.relative_to(folder)): digest(p) for p in sorted(folder.rglob('*.py'))}


def execution_runtime_fingerprint():
    """Include Python code that sets placement, executes or reuses timings."""
    names = ('scripts/utils/benchmark_data.py', 'scripts/utils/benchmark_resources.py',
             'scripts/utils/benchmark_runtime.py', 'scripts/utils/benchmark_backends.py',
             'scripts/utils/benchmark_cache.py', 'scripts/train/benchmark_executor.py',
             'scripts/baseline/measure_baselines.py', 'scripts/utils/benchmark_inputs.py',
             'scripts/train/dask_benchmarks.py')
    return {name: digest(ROOT / name) for name in names}


def compiler_fingerprint():
    """Record native tools and libraries without importing an agent/config singleton."""
    files = {}
    build = os.getenv('LLVM_BUILD_PATH')
    if build:
        for name in ('bin/mlir-opt', 'lib/libmlir_c_runner_utils.so', 'lib/libmlir_runner_utils.so'):
            path = Path(build) / name
            if path.is_file():
                files[str(path.resolve())] = digest(path)
    for value in os.getenv('MLIR_SHARED_LIBS', '').split(','):
        if value and Path(value).is_file():
            files[str(Path(value).resolve())] = digest(value)
    for key in ('AST_DUMPER_BIN_PATH', 'PRE_VEC_BIN_PATH', 'VECTORIZER_BIN_PATH'):
        value = os.getenv(key)
        if value and Path(value).is_file():
            files[str(Path(value).resolve())] = digest(value)
    return files


def inventory_entries(inventory, repo=ROOT, *, categories=None, identities=None, operation=None):
    entries, seen = [], set()
    with Path(inventory).open(newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if categories is not None and row['category'] not in categories:
            continue
        if identities is not None and (row['dataset'], row['benchmark']) not in identities:
            continue
        if row['category'] not in ('single_operations', 'multi_operation_blocks'):
            raise ValueError(f"Unsupported inventory category: {row['category']}")
        if operation and operation not in json.loads(row['operation_types']):
            continue
        name, dataset = row['benchmark'], row['dataset']
        if Path(name).name != name or dataset not in ('mlir_rl_v1_paper', 'ops_and_blocks'):
            raise ValueError(f'Invalid inventory path: {dataset}/{name}')
        if row['category'] == 'single_operations' and int(row['operation_count']) != 1:
            raise ValueError(f'Single-operation row has another operation count: {name}')
        source = (Path(repo) / 'data' / dataset / name).resolve(strict=True)
        # Keep the original prefix: V5 uses it for convolution preprocessing.
        identity = f'{Path(name).stem}__{dataset}'
        if identity in seen:
            raise ValueError(f'Duplicate inventory identity: {identity}')
        seen.add(identity)
        code = source.read_text()
        signature = re.search(r'func\.func\s+@main\((.*?)\)\s*->', code, re.S)
        types = re.findall(r'tensor<((?:\d+x)+)(f\d+|i\d+)>', signature[1] if signature else '')
        size = sum(math.prod(int(x) for x in dims.split('x') if x) * max(1, int(dtype[1:]) // 8)
                   for dims, dtype in types)
        entries.append(dict(id=identity, **row, source=str(source), sha256=digest(source),
                            input_bytes=size, estimated_memory_bytes=3 * size + 256 * 1024**2))
    if not entries:
        raise ValueError('Inventory selection contains no supported benchmarks')
    return entries


def prepare_dataset(inventory, output, template, repo=ROOT, iterations=None, *,
                    categories=None, operation=None,
                    evaluation_scope='in_sample; same operation inventory as training',
                    config_overrides=None, execution_threads=None):
    output = Path(output).resolve()
    if output.is_relative_to((Path(repo) / 'data').resolve()):
        raise ValueError('Preparation output must be outside data/')
    config = json.loads(Path(template).read_text())
    overrides = config_overrides or {}
    threads = positive_execution_threads(execution_threads if execution_threads is not None
        else overrides.get('execution_threads', config.get('execution_threads', 1)))
    entries = inventory_entries(inventory, repo, categories=categories, operation=operation)
    manifest = dict(schema_version=1, inventory=str(Path(inventory).resolve()),
                    inventory_sha256=digest(inventory), inventory_rows=len(entries),
                    unique_contents=len({e['sha256'] for e in entries}),
                    sampling='all_inventory_rows; duplicate multiplicity preserved',
                    evaluation_scope=evaluation_scope, entries=entries)
    path = output / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError('Existing manifest differs; choose a new output directory')
    staged = output / 'benchmarks'
    config.pop('single_operations_manifest', None)
    config.update(benchmarks_folder_path=str(staged),
                  dask_node_count=0, main_exec_data_file='',
                  results_dir=str(output / 'agent'), json_file=str(output / 'baselines/train.json'),
                  eval_json_file=str(output / 'baselines/train.json'),
                  benchmark_manifest=str(path))
    if iterations is not None:
        config['nb_iterations'] = iterations
    config.update(overrides)
    config['execution_threads'] = threads
    cfg_path = output / 'config.json'
    if cfg_path.exists() and json.loads(cfg_path.read_text()) != config:
        raise ValueError('Existing configuration differs; choose a new output directory')
    staged.mkdir(parents=True, exist_ok=True)
    for e in entries:
        link = staged / (e['id'] + '.mlir')
        if link.is_symlink():
            if link.resolve() != Path(e['source']):
                raise ValueError(f'Staged symlink differs: {link}')
        elif link.exists():
            raise ValueError(f'Refusing to replace an existing file: {link}')
        else:
            link.symlink_to(e['source'])
    write_json(path, manifest)
    write_json(cfg_path, config)
    return manifest
