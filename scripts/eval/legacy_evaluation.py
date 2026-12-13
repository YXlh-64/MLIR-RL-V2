"""Translate legacy checkpoint selectors into the shared checked evaluation.

Historical baseline JSONs supply membership only. Fresh paired measurements,
schedule inference, correctness checks and native isolation belong exclusively
to evaluate_benchmarks; this adapter never imports an agent or timing cache.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from uuid import uuid4

from scripts.utils.benchmark_data import digest, inventory_entries, positive_execution_threads, write_json
from scripts.eval.evaluate_benchmarks import DEFAULT_EVALUATION_THREADS, IMPLEMENTATIONS, worker_count

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INVENTORY = ROOT / 'experiments/01_performance_diagnosis/benchmark_inventory.csv'


def _path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def _true(value):
    return str(value).strip().lower() in ('1', 'true', 'yes')


def select_checkpoints(config, checkpoint=None, *, environment=None):
    """Preserve EVAL_DIR/range/stride/last selectors without touching checkpoints."""
    env = os.environ if environment is None else environment
    models = _path(env.get('EVAL_DIR') or str(_path(config['results_dir']) / 'models'))
    checkpoint = checkpoint if checkpoint is not None else env.get('EVAL_CHECKPOINT')
    if checkpoint is not None:
        selected = (models / f'model_{int(checkpoint)}.pt' if re.fullmatch(r'\d+', str(checkpoint))
                    else _path(checkpoint))
        if not selected.is_file():
            raise ValueError(f'Checkpoint not found: {selected}')
        return [selected]
    start, end, stride = (int(env.get(name, default)) for name, default in
        [('EVAL_START', '0'), ('EVAL_END', '999999'), ('EVAL_STRIDE', '100')])
    if start < 0 or end < start or stride < 1:
        raise ValueError('Invalid EVAL_START/EVAL_END/EVAL_STRIDE checkpoint selection')
    available = sorted((int(match[1]), path) for path in models.glob('model_*.pt')
        if (match := re.fullmatch(r'model_(\d+)\.pt', path.name)) and path.is_file())
    selected = [path for step, path in available if start <= step <= end and step % stride == 0]
    if available and start <= available[-1][0] <= end and available[-1][1] not in selected:
        selected.append(available[-1][1])
    selected.sort(key=lambda path: int(re.fullmatch(r'model_(\d+)\.pt', path.name)[1]))
    if _true(env.get('EVAL_LAST_ONLY', '')):
        selected = selected[-1:]
    if not selected:
        raise ValueError(f'No checkpoints match the legacy selectors in {models}')
    return selected


def _membership(keys, catalog, config):
    selected = []
    folder = _path(config['benchmarks_folder_path']) if config.get('benchmarks_folder_path') else None
    for key in keys:
        if not isinstance(key, str) or not key:
            raise ValueError('Legacy membership keys must be nonempty benchmark names')
        matches = [entry for entry in catalog if key in (
            entry['id'], entry['benchmark'], Path(entry['benchmark']).stem,
            entry['dataset'] + '/' + entry['benchmark'],
            entry['dataset'] + '/' + Path(entry['benchmark']).stem)]
        source = folder / (key if key.endswith('.mlir') else key + '.mlir') if folder else None
        if source is not None and source.is_file():
            matches = [entry for entry in matches if _path(entry['source']) == source.resolve()]
        if len(matches) != 1:
            raise ValueError(f'Unknown, unsupported or ambiguous legacy benchmark {key!r}; '
                             'provide an explicit canonical --manifest')
        if matches[0]['id'] in {entry['id'] for entry in selected}:
            raise ValueError(f'Duplicate legacy membership: {key}')
        selected.append(matches[0])
    if not selected:
        raise ValueError('Evaluation membership is empty')
    return selected


def build_evaluation_manifest(config, *, manifest=None, inventory=DEFAULT_INVENTORY):
    """Resolve every requested row against the existing canonical inventory."""
    inventory = _path(inventory)
    catalog = inventory_entries(inventory, categories=('single_operations', 'multi_operation_blocks'))
    by_id = {entry['id']: entry for entry in catalog}
    selected_path = _path(manifest) if manifest is not None else None
    baseline_path = _path(config.get('eval_json_file') or config['json_file']) if (
        config.get('eval_json_file') or config.get('json_file')) else None
    if selected_path is None:
        for key in ('eval_manifest', 'evaluation_manifest', 'eval_benchmark_manifest'):
            if config.get(key):
                selected_path = _path(config[key])
                break
        if selected_path is None and baseline_path is not None:
            candidate = baseline_path.parent.parent / 'manifest.json'
            if candidate.is_file():
                selected_path = candidate
        if selected_path is None and (baseline_path is None or not baseline_path.is_file()):
            for key in ('benchmark_manifest', 'single_operations_manifest'):
                if config.get(key):
                    candidate = _path(config[key])
                    if candidate.is_file() and str(json.loads(candidate.read_text()).get(
                            'evaluation_scope', '')).startswith('held_out'):
                        selected_path = candidate
                        break
    if selected_path is not None:
        supplied = json.loads(selected_path.read_text())
        requested = supplied.get('entries')
        if not isinstance(requested, list) or not requested:
            raise ValueError('Evaluation manifest must contain nonempty entries')
        entries, seen = [], set()
        for row in requested:
            if not isinstance(row, dict):
                raise ValueError('Evaluation manifest entries must be JSON objects')
            entry = by_id.get(row.get('id'))
            if entry is None or entry['id'] in seen:
                raise ValueError(f"Unknown/unsupported or duplicate manifest entry: {row.get('id')}")
            if ('source' in row and _path(row['source']) != _path(entry['source'])) or (
                    'sha256' in row and row['sha256'] != entry['sha256']):
                raise ValueError(f"Manifest source changed or is unsupported: {row.get('id')}")
            entries.append(entry)
            seen.add(entry['id'])
        # An explicit --manifest is sufficient even when old timing files are absent.
        if manifest is None and baseline_path is not None and baseline_path.is_file():
            values = json.loads(baseline_path.read_text())
            if not isinstance(values, dict) or {e['id'] for e in _membership(values, catalog, config)} != seen:
                raise ValueError('Prepared held-out manifest differs from legacy evaluation membership')
        provenance = dict(source_manifest=str(selected_path), source_manifest_sha256=digest(selected_path))
        scope = supplied.get('evaluation_scope', 'explicit evaluation membership')
    else:
        if baseline_path is None or not baseline_path.is_file():
            raise ValueError('No evaluation membership found; provide --manifest (old timing values are unnecessary)')
        values = json.loads(baseline_path.read_text())
        if not isinstance(values, dict):
            raise ValueError('Legacy evaluation JSON must map benchmark names to historical values')
        entries = _membership(values, catalog, config)
        provenance = dict(legacy_membership_json=str(baseline_path),
                          legacy_membership_sha256=digest(baseline_path), historical_timings_reused=False)
        scope = 'legacy evaluation membership; held-out status is not inferred'
    return dict(schema_version=1, inventory=str(inventory), inventory_sha256=digest(inventory),
        inventory_rows=len(entries), entries=entries, evaluation_scope=scope,
        sampling='all_requested_rows; no unsupported rows silently dropped', **provenance)


def _policies(args, parser):
    config_path = _path(args.config or os.getenv('CONFIG_FILE_PATH')) if (
        args.config or os.getenv('CONFIG_FILE_PATH')) else None
    if args.checkpoint_manifest:
        rows = json.loads(_path(args.checkpoint_manifest).read_text())
        if not isinstance(rows, list) or not rows:
            raise ValueError('Checkpoint manifest must contain policies')
    else:
        if config_path is None:
            parser.error('Pass CONFIG or set CONFIG_FILE_PATH')
        config = json.loads(config_path.read_text())
        env = dict(os.environ)
        for name in ('start', 'end', 'stride'):
            if getattr(args, name) is not None:
                env['EVAL_' + name.upper()] = str(getattr(args, name))
        if args.last:
            env['EVAL_LAST_ONLY'] = '1'
        checkpoints = select_checkpoints(config, args.checkpoint, environment=env)
        if args.label and len(checkpoints) != 1:
            raise ValueError('--label requires one selected checkpoint')
        rows = [dict(label=args.label or (os.getenv('EVAL_LABEL') if len(checkpoints) == 1 else None)
                     or checkpoint.stem, checkpoint=str(checkpoint), config=str(config_path))
                for checkpoint in checkpoints]
    policies, labels = [], set()
    for row in rows:
        if not isinstance(row, dict) or not {'label', 'config', 'checkpoint'}.issubset(row):
            raise ValueError('Each checkpoint manifest row needs label, config and checkpoint')
        label = row['label']
        if not isinstance(label, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', label) or label in labels:
            raise ValueError('Checkpoint labels must be unique letters/numbers/underscores/hyphens')
        labels.add(label)
        path = _path(row['config'])
        config = json.loads(path.read_text())
        implementation = args.implementation or row.get('implementation') or os.getenv(
            'AUTOSCHEDULER_IMPL') or config.get('implementation')
        if implementation not in IMPLEMENTATIONS:
            raise ValueError('Checked legacy evaluation supports explicitly configured V5 and V6 policies')
        checkpoint = _path(row['checkpoint'])
        if not checkpoint.is_file():
            raise ValueError(f'Checkpoint not found: {checkpoint}')
        policies.append(dict(label=label, checkpoint=checkpoint, original_config=path,
                             config=config, implementation=implementation))
    return policies


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', nargs='?')
    parser.add_argument('implementation', nargs='?')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--checkpoint', help='Checkpoint path or legacy model iteration')
    selection.add_argument('--checkpoint-manifest', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--inventory', type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument('--output', type=Path, help='Fresh separate root; inputs/ and evaluation/ are created here')
    parser.add_argument('--label')
    parser.add_argument('--threads', type=positive_execution_threads, default=DEFAULT_EVALUATION_THREADS)
    parser.add_argument('--start', type=int)
    parser.add_argument('--end', type=int)
    parser.add_argument('--stride', type=int)
    parser.add_argument('--last', action='store_true')
    parser.add_argument('--workers', type=worker_count, default=argparse.SUPPRESS)
    for name, kind in [('memory-gib', float), ('warmup', int), ('repeats', int),
                       ('trials', int), ('correctness-cases', int), ('seed', int), ('timeout', int),
                       ('rtol', float), ('atol', float)]:
        parser.add_argument('--' + name, type=kind)
    parser.add_argument('--executor-implementation', choices=['auto', *IMPLEMENTATIONS])
    for name in ('framework-reference', 'retry-failed', 'schedule-only', 'dry-run'):
        parser.add_argument('--' + name, action='store_true')
    args = parser.parse_args(argv)
    if _true(os.getenv('EVAL_FORCE', '')):
        raise ValueError('EVAL_FORCE is unsupported: preserve previous artifacts and select a fresh --output')
    policies = _policies(args, parser)
    manifest = build_evaluation_manifest(policies[0]['config'], manifest=args.manifest, inventory=args.inventory)
    if args.manifest is None:
        membership = {(entry['id'], entry['sha256']) for entry in manifest['entries']}
        for policy in policies[1:]:
            other = build_evaluation_manifest(policy['config'], inventory=args.inventory)
            if {(entry['id'], entry['sha256']) for entry in other['entries']} != membership:
                raise ValueError('Checkpoint configs select different evaluation membership; provide --manifest')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = _path(args.output or ROOT / 'results/checked_evaluations' / f'{stamp}_{uuid4().hex[:8]}')
    protected = [ROOT / 'data', ROOT / 'checkpoints']
    protected.extend(_path(policy['config']['results_dir']) for policy in policies)
    protected.extend(policy['checkpoint'].parent for policy in policies if policy['checkpoint'].parent != ROOT)
    if any(output == folder.resolve() or output.is_relative_to(folder.resolve()) for folder in protected):
        raise ValueError('Evaluation output is inside original/protected results, checkpoint or dataset storage')
    if output.exists():
        raise ValueError(f'Evaluation output exists: {output}; choose a fresh separate --output')
    if args.dry_run:
        print(json.dumps(dict(output=str(output), threads=args.threads,
            benchmarks=len(manifest['entries']), checkpoints=[str(p['checkpoint']) for p in policies],
            historical_timings_reused=False), indent=2))
        return 0
    output.mkdir(parents=True)
    inputs = output / 'inputs'
    manifest_path = inputs / 'manifest.json'
    write_json(manifest_path, manifest)
    membership_path = inputs / 'membership_only.json'
    write_json(membership_path, {entry['id']: 1 for entry in manifest['entries']})
    rows = []
    for policy in policies:
        path = inputs / 'policies' / policy['label'] / 'config.json'
        config = dict(policy['config'], implementation=policy['implementation'],
            results_dir=str(path.parent / 'policy_logs'), dask_node_count=0,
            main_exec_data_file='', json_file=str(membership_path), eval_json_file=str(membership_path),
            benchmark_manifest=str(manifest_path), execution_threads=args.threads)
        config.pop('single_operations_manifest', None)
        write_json(path, config)
        rows.append(dict(label=policy['label'], checkpoint=str(policy['checkpoint']),
                         config=str(path), implementation=policy['implementation']))
    checkpoint_path = inputs / 'checkpoints.json'
    write_json(checkpoint_path, rows)
    write_json(inputs / 'provenance.json', dict(historical_timings_reused=False,
        original_configs={str(p['original_config']): digest(p['original_config']) for p in policies},
        checkpoint_sha256={str(p['checkpoint']): digest(p['checkpoint']) for p in policies}))
    shared = ['--manifest', str(manifest_path), '--checkpoint-manifest', str(checkpoint_path),
              '--output', str(output / 'evaluation'), '--threads', str(args.threads)]
    if args.executor_implementation:
        shared.extend(['--executor-implementation', args.executor_implementation])
    for name in ('workers', 'memory_gib', 'warmup', 'repeats', 'trials', 'correctness_cases',
                 'seed', 'timeout', 'rtol', 'atol'):
        if hasattr(args, name) and (getattr(args, name) is not None or name == 'workers'):
            value = 'auto' if name == 'workers' and args.workers is None else str(getattr(args, name))
            shared.extend(['--' + name.replace('_', '-'), value])
    for name in ('framework_reference', 'retry_failed', 'schedule_only'):
        if getattr(args, name):
            shared.append('--' + name.replace('_', '-'))
    from scripts.eval.evaluate_benchmarks import main as evaluate
    return evaluate(shared)
